"""AHE proposer with v9 inherited workspace, paired feedback and parent-relative edits."""
from __future__ import annotations

import contextlib
import copy
import importlib.util
import io
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
import tempfile
from pathlib import Path

sys.dont_write_bytecode = True
X = Path(__file__).resolve().parent
HE = X.parents[1]
if str(X) not in sys.path:
    sys.path.insert(0, str(X))
import ahe_debug as AD  # noqa: E402
import units as UN  # noqa: E402

PY = HE / ".venv/bin/python"
RUNNER = None          # tests / dry: callable(spec: dict) -> {"ok", "result", "error"}; None = the child process
BASELINE_DIR = {"appworld": ("main-ahe-aw", "aw"), "tau3": ("main-ahe3", "t3"), "swe": ("main-ahe-swe", "swe")}
SECRET_KEY = re.compile(r"api_key|token|secret|password|authorization", re.I)

SECTION = """

## Causal plugin inputs and the unit rule (this run)
This harness carries a causal plugin: the middleware `{plugin}` with its rule table `v6_plugin.json`. The plugin owns
both files; they are pinned and checked, so edits to them (and to `v6_meta.json`) are discarded.
- `runs/iteration_{n:03d}/input/analysis/causal_graph.md`: index of the debugger analysis as a layered causal graph:
  upper classes (one mechanism in several tasks and several kinds of steps), mid classes (several tasks, one kind of
  step). Each class has its definition, its plugin rule, its test status and its member tasks with the detail file
  to read.
- `runs/iteration_{n:03d}/input/change_evaluation.json`: paired effects of removing a group from the full candidate.
  Read group membership, n, task pass delta (full minus removal), debugger judgements and guidance.
  Do not assign a joint effect to an individual edit or reject a causal class from a failed intervention.
- `{ws}/` contains the full inherited workspace. Refine or undo inherited file edits directly.
  All historical performance figures use the designated full rollout only (k=1). Debugger diagnoses
  include control trajectories. Use the paired report to distinguish removal effects from regressions.
1. Every change is a self-contained unit: one entry of change_manifest.json, committed on its own
   (`git commit -m "chg-N: ..."`), applicable to `{ws}/` as it is now without any of your other changes. Changes
   that touch the same lines of a file are tested together as one unit.
2. Every manifest entry has "target_class": a class id from causal_graph.md (e.g. "G3") or "none".
3. Prompt edits: each change's text in its own delimited block of the file, e.g. in systemprompt.md
   `<!-- chg-N begin -->` ... `<!-- chg-N end -->`, so one block can be switched off without touching the others.
4. A new plugin rule for a class instead of a workspace edit: an entry with "kind": "situ", "target_class": "<class
   id>", "rule_text": "<one or two sentences the plugin shows the agent at that class's steps>", "files": [].
5. No task-specific content in the harness (task ids or names, numbers, ids, values of one task): such units are
   discarded.
6. For both code and rules, list "depends_on" using inherited IDs (E012, SR005) or same-round
   manifest IDs (chg-1). Combine inseparable changes in a single unit. Inspect downstream failures when a
   rule was followed without success, revise timing when ignored, and narrow scope when harmful.
7. Local estimates are feedback only. To withdraw an inherited plugin rule, list its current ID in the
   optional top-level "retire_rules" array in change_manifest.json. For a revision, put "replaces":
   "<inherited rule ID>" on the new situ entry instead. Only accepted replacements supersede old rules.
   Do not leave any active change dependent on a withdrawn rule.
"""


def enabled(c) -> bool:
    return bool((c.get("ahe_proposer") or {}).get("enabled"))


def root_of(c) -> Path:
    return Path(c["out"]) / "ahe_exp"


def priv_of(c) -> Path:
    return Path(c["out"]) / "ahe_exp_private"


def bench_of(c) -> str:
    return c.get("bench", "tau3")


# ------------------------------------------------------------------ the baseline's evolve agent settings
def baseline_block(cj: dict) -> dict:
    """{"evolve_agent", "evolve_agent_runtime_note", "_base"} exactly as main-ahe-*/mahe.config_dict builds them."""
    d, key = BASELINE_DIR[cj["bench"]]
    if cj["bench"] == "appworld":
        os.environ["AW_SPLIT"] = str(cj.get("aw_split", "std"))
    name = f"mahe_{key}_v9"
    if name in sys.modules:
        M = sys.modules[name]
    else:
        sys.path.insert(0, str(HE / "experiments" / d))
        spec = importlib.util.spec_from_file_location(name, HE / "experiments" / d / "mahe.py")
        M = importlib.util.module_from_spec(spec)
        sys.modules[name] = M
        with contextlib.redirect_stdout(io.StringIO()):
            spec.loader.exec_module(M)
    with contextlib.redirect_stdout(io.StringIO()):
        dd = M.config_dict(key, 1, [], tasks=[], seed_value=0)
    return {"evolve_agent": copy.deepcopy(dd["evolve_agent"]), "evolve_agent_runtime_note": dd["evolve_agent_runtime_note"],
            "_base": dd["_base"]}


def hexify(s: str) -> str:
    return "".join(f"\\x{ord(ch):02x}" for ch in s)


def guard_patterns(root: Path) -> list:
    """IsolationGuard extra_path_patterns: adb_guard's root confinement (absolute paths outside root except python
    site-packages, home, "..", ~/.adb, pardir / OLDPWD / expanduser / cd -) + the baselines' content names."""
    import adb_guard as AG
    pats = AG.patterns(str(root))
    r = re.escape(str(Path(root).resolve()))
    pats[0] = AG.START + "(?!" + r + AG.STOP + r"""|[^"'\s]*/site-packages/)/(?=[A-Za-z0-9_.~$-])"""
    names = ("oracle", "planted", "ground_truth", "truth.json", "split.json", "heldout_tasks", "diagnostic_tasks",
             "automationbench/", "harness-evolve/benchmarks", "tau2-bench/", "tau3-runs", "banking_knowledge/",
             "scripts/appworld", "APPWORLD_ROOT", "appworld-common", "redact.py", "Harness-Evolve", "experiments/")
    return pats + [hexify("known") + "[-_ ]?" + hexify("effect"), "|".join(hexify(x) for x in names)]


def ahe_config(cj: dict) -> dict:
    """The merged AHE config the child runs with (secrets resolved in memory only)."""
    A = AD.import_ahe()
    bb = baseline_block(cj)
    with contextlib.redirect_stdout(io.StringIO()):
        cfg = A.load_config(bb["_base"])
    ea = bb["evolve_agent"]
    for m in ea["middlewares"]:
        if m["import"].endswith(":IsolationGuardMiddleware"):
            m["params"] = {"blocked_log": str(Path(cj["priv"]) / "isolation_guard_blocked.jsonl"),
                           "extra_path_patterns": guard_patterns(Path(cj["root"]))}
    ad, k, _s = AD.adb_settings({"bench": cj["bench"], "aw_split": cj.get("aw_split", "std"), "out": cj["out"]})
    over = {"evolve_agent": ea, "evolve_agent_runtime_note": bb["evolve_agent_runtime_note"], "agent_debugger": ad,
            "explore_agent": {"enabled": False}, "best_of_n": {"enabled": False}, "harbor": {"k": k},
            "max_iterations": int(cj.get("rounds", 6))}
    return A.deep_merge(copy.deepcopy(cfg), over)


def strip_secrets(o):
    if isinstance(o, dict):
        return {k: ("<removed>" if SECRET_KEY.search(str(k)) else strip_secrets(v)) for k, v in o.items()}
    if isinstance(o, list):
        return [strip_secrets(v) for v in o]
    return o


# ------------------------------------------------------------------ the AHE experiment dir of the run
def _git_init(ws: Path) -> None:
    ws.mkdir(parents=True, exist_ok=True)
    if not (ws / ".git").exists():
        UN.git(ws, "init", "-q")
    UN.git(ws, "config", "user.name", "v9-loop")
    UN.git(ws, "config", "user.email", "v9-loop@localhost")


def set_workspace(root: Path, i: int, cur_ws: Path) -> str:
    """workspace/ := the current harness (plain copy), committed and tagged base_rXX. Returns the base sha."""
    ws = root / "workspace"
    _git_init(ws)
    for p in ws.iterdir():
        if p.name != ".git":
            shutil.rmtree(p) if p.is_dir() and not p.is_symlink() else p.unlink()
    for p in Path(cur_ws).iterdir():
        if p.name in (".git", "__pycache__"):
            continue
        shutil.copytree(p, ws / p.name, symlinks=True) if p.is_dir() else shutil.copy2(p, ws / p.name)
    UN.git(ws, "add", "-A")
    UN.git(ws, "commit", "-q", "--allow-empty", "-m", f"round {i} base: delivered harness ({Path(cur_ws).name})")
    UN.git(ws, "tag", "-f", f"base_r{i:02d}")
    return UN.git(ws, "rev-parse", "HEAD").strip()


def full_stats(records, score):
    """AHE k=1 schema from the very same graded rows used to select snapshots."""
    from interventions import graded
    outcomes = {}
    for r in records:
        if r["role"] != "full" or not graded(r):
            continue
        if r["task"] in outcomes:
            raise ValueError("multiple full runs for a task")
        outcomes[r["task"]] = "pass" if r["passed"] else "fail"
    n = len(outcomes)
    passed = sum(v == "pass" for v in outcomes.values())
    if not n or n != score["n"] or passed/n != score["rate"]:
        raise ValueError("proposer score disagrees with full candidate")
    return dict(k=1, task_results=outcomes, pass_rate=passed/n, n_pass=passed, n_total=n,
                n_fail=n-passed, n_exception=0, exception_types={}, timeout_tasks=set())


def full_job(src_job, bm, records):
    """Keep the debugger's all-arm view intact. Publish the full trace subset atomically."""
    from interventions import graded
    selected = {}
    for r in records:
        if r["role"] != "full" or not graded(r):
            continue
        name = AD.copy_name(r)
        candidate = src_job / name
        if not candidate.exists():  # debugger can skip a trial with no trace
            continue
        if (candidate / ".copied").read_text() != str(r["run_id"]):
            raise ValueError("debugger trial identity mismatch")
        selected[name] = candidate
    bm.mkdir(parents=True, exist_ok=True)
    existing = sorted(bm.glob("20*"))
    if existing:
        job = existing[0]
        if len(existing) != 1 or {d.name for d in job.iterdir() if d.is_dir()} != set(selected):
            raise ValueError("proposer trial inventory changed on resume")
        for name, src in selected.items():
            if (job / name / ".copied").read_text() != (src / ".copied").read_text():
                raise ValueError("proposer trial identity changed on resume")
        return job
    job = bm / time.strftime("%Y-%m-%d__%H-%M-%S")
    with tempfile.TemporaryDirectory(dir=bm) as tmp:
        staged = Path(tmp) / "full"
        staged.mkdir()
        for name, src in selected.items():
            shutil.copytree(src, staged / name)
        staged.rename(job)
    return job


def build_view(c, i: int, recs_round: list, state: dict, stmts: dict, reg: dict, cur_ws: Path) -> dict:
    """Lay out iteration N = i + 1 and build the query. Returns the spec for the runner."""
    import plugin_inputs as PI
    import benches as BX
    A = AD.import_ahe()
    root, pv = root_of(c), priv_of(c)
    N = i + 1
    it = root / "runs" / f"iteration_{N:03d}"
    root.mkdir(parents=True, exist_ok=True)
    pv.mkdir(parents=True, exist_ok=True)
    if it.exists():   # a rerun of this round (relay restart): AHE's own resume rollback of the metadata
        with contextlib.redirect_stdout(io.StringIO()):
            A.rollback_experiment_metadata(root, N)
        shutil.rmtree(it / "evolve", ignore_errors=True)
    cj = {"bench": bench_of(c), "aw_split": c.get("aw_split", "std"), "out": str(c["out"]), "root": str(root),
          "priv": str(pv), "rounds": c["rounds"], "iteration": N, "round": i,
          "timeout_min": int((c.get("ahe_proposer") or {}).get("timeout_min", 60))}
    if not (root / "config_snapshot.yaml").exists():
        import yaml
        cfg = ahe_config(cj)
        (root / "config_snapshot.yaml").write_text(yaml.dump(strip_secrets({k: v for k, v in cfg.items() if k != "_meta"}),
                                                             default_flow_style=False, allow_unicode=True))
    ev = root / "evolve_agent"
    if ev.exists():
        shutil.rmtree(ev)
    shutil.copytree(A.EVOLVE_AGENT_DIR, ev)
    base = set_workspace(root, i, cur_ws)
    inp = it / "input"
    if (inp / "workspace").exists():
        shutil.rmtree(inp / "workspace")
    UN.copy_plain(root / "workspace", inp / "workspace")
    src_job = AD.adir(c, i) / "job"
    if not src_job.exists():
        raise SystemExit(f"ahe_proposer r{i}: {src_job} missing (the merged debugger stage must run first)")
    stats = full_stats(recs_round, state["rounds"][str(i)]["score"])
    job = full_job(src_job, inp / "benchmark", recs_round)
    an = inp / "analysis"
    if an.exists():
        shutil.rmtree(an)
    an.mkdir(parents=True)
    for f in ("overview.md",):
        if (AD.adir(c, i) / f).exists():
            shutil.copy2(AD.adir(c, i) / f, an / f)
    if (AD.adir(c, i) / "detail").exists():
        shutil.copytree(AD.adir(c, i) / "detail", an / "detail")
    (an / "causal_graph.md").write_text(PI.causal_graph_md(c, i, reg, stmts, state))
    ce = PI.change_evaluation(c, i, recs_round, state, stmts)
    (inp / "change_evaluation.json").write_text(json.dumps(ce, indent=2, ensure_ascii=False))
    with contextlib.redirect_stdout(io.StringIO()):
        th = A.update_task_history(root, N, stats["task_results"], per_task_rollouts=stats.get("per_task_rollouts"))
        stability = A.compute_task_stability(th)
        prev_tr, prev_ro, prev_stats = {}, {}, None
        for t, ents in th.items():
            for e in ents:
                if e[0] == N - 1:
                    prev_tr[t] = e[1]
                    if len(e) >= 3:
                        prev_ro[t] = e[2]
        scores = []
        if (root / "iteration_scores.yaml").exists():
            import yaml
            scores = (yaml.safe_load((root / "iteration_scores.yaml").read_text()) or {}).get("scores", [])
            for s_ in scores:
                if s_["iteration"] == N - 1:
                    prev_stats = {"pass_rate": s_.get("pass_rate", 0)}
        diff = A.compute_iteration_diff(stats["task_results"], prev_tr or None,
                                        current_rollouts=stats.get("per_task_rollouts"), prev_rollouts=prev_ro or None)
        A.update_history_before(root, N, stats, job, diff=diff, hide_results=False)
        best = A.update_best_ever(root, N, stats)
    ov = (an / "overview.md").read_text() if (an / "overview.md").exists() else ""
    ov = ov.split("\n", 1)[1].strip() if "\n" in ov else ov.strip()
    bb = baseline_block(cj)
    with contextlib.redirect_stdout(io.StringIO()):
        q = A.build_evolution_query(iteration=N, stats=stats, job_dir=job, iteration_dir=it, prev_stats=prev_stats,
                                    diff=diff, stability=stability, best_ever=best, scores_trend=scores or None,
                                    change_evaluation=None, adb_overview=ov or None, hide_test_results=False,
                                    runtime_note=bb["evolve_agent_runtime_note"])
    import interventions as policy
    q += "\n" + policy.feedback(state) + "\n"
    q += SECTION.format(plugin=BX.get(c)["plugin"], n=N, ws="workspace")
    (it / "evolve").mkdir(parents=True, exist_ok=True)
    (pv / f"query_r{i:02d}.txt").write_text(q)
    cj.update(query_file=str(pv / f"query_r{i:02d}.txt"), job=str(job), iteration_dir=str(it), base=base,
              stats={"pass_rate": stats["pass_rate"], "n_pass": stats["n_pass"], "n_total": stats["n_total"],
                     "n_exception": stats.get("n_exception", 0)})
    (pv / f"child_r{i:02d}.json").write_text(json.dumps(cj, indent=1))
    return cj


# ------------------------------------------------------------------ cost
def _usage_usd(path: Path) -> tuple:
    usd, n = 0.0, 0
    for line in path.read_text().splitlines() if path.exists() else []:
        try:
            usd += AD.usage_cost(json.loads(line))
            n += 1
        except ValueError:
            continue
    return usd, n


def book(hk, c, i: int) -> float:
    """Book (once, incrementally) the child's logged usage into the ledger stage r<i>/proposer."""
    f = priv_of(c) / f"usage_r{i:02d}.jsonl"
    usd, n = _usage_usd(f)
    with hk.lock:
        sk = f"r{i:02d}/proposer"
        # One atomic ledger entry is the source of truth, even after an interrupted booking.
        d = usd - hk.led["by_stage"].get(sk, 0.0)
        if d > 1e-9:
            hk.led["spent"] += d
            hk.led["by_stage"][sk] = hk.led["by_stage"].get(sk, 0.0) + d
            hk.led["calls"].append({"stage": sk, "id": "ahe_evolve_agent", "llm_calls": n, "cost_usd": d,
                                    "time": time.strftime("%Y-%m-%d %H:%M:%S")})
            AD.wj(hk.L, hk.led)
    return usd


def cap_left(hk, c, i: int) -> tuple:
    """(room in the round's proposer stage cap, reason or None) before starting the agent; dry books the estimate."""
    ap = c.get("ahe_proposer") or {}
    est = float(ap.get("est_usd", 0.02))
    caps = hk.h.get("stage_caps") or {}
    if "proposer" not in caps:
        return 0.0, "haiku.stage_caps has no 'proposer' cap"
    sk = f"r{i:02d}/proposer"
    with hk.lock:
        spent_s = hk.led["by_stage"].get(sk, 0.0)
        other = float(hk.other_spent() or 0.0)
        if hk.led["spent"] + other + est > hk.h["total_cap"]:
            return 0.0, f"total cap: spent {hk.led['spent']:.4f} + other {other:.4f} + est {est} > {hk.h['total_cap']}"
        if spent_s + est > caps["proposer"]:
            return 0.0, f"stage cap {sk}: spent {spent_s:.4f} + est {est} > {caps['proposer']}"
        if hk.dry:
            hk.led["spent"] += est
            hk.led["by_stage"][sk] = spent_s + est
            hk.led["calls"].append({"stage": sk, "dry": True, "est_usd": est, "time": time.strftime("%Y-%m-%d %H:%M:%S")})
            AD.wj(hk.L, hk.led)
    return min(caps["proposer"] - spent_s, hk.h["total_cap"] - hk.led["spent"] - other), None


# ------------------------------------------------------------------ run
def run_child(cj: dict, hk, c, i: int, room: float) -> dict:
    """The evolve agent in a child process (usage hook on); terminated when the round's booked cost passes the cap or
    on timeout. -> {"ok", "result", "error"}."""
    pv = Path(cj["priv"])
    env = {**os.environ, "HE_USAGE_LOG": str(pv / f"usage_r{i:02d}.jsonl"), "HE_USAGE_STEP": f"r{i:02d}/proposer"}
    log = open(pv / f"child_r{i:02d}.log", "a")
    before = book(hk, c, i)
    def over_budget():
        cumulative = book(hk, c, i)
        if cumulative > hk.h["stage_caps"]["proposer"] or cumulative - before > room + 1e-9:
            return "proposer budget exhausted"
        if hk.led["spent"] + float(hk.other_spent() or 0) > hk.h["total_cap"]:
            return "total budget exhausted"
        return None

    p = subprocess.Popen([str(PY), str(X / "ahe_propose.py"), "child", str(pv / f"child_r{i:02d}.json")],
                         env=env, stdout=log, stderr=subprocess.STDOUT, cwd=cj["root"])
    t0, why = time.time(), None
    while p.poll() is None:
        time.sleep(5)
        why = over_budget()
        if not why and time.time() - t0 > 60 * cj["timeout_min"]:
            why = f"timeout {cj['timeout_min']} min"
        if why:
            p.terminate()
            try:
                p.wait(60)
            except subprocess.TimeoutExpired:
                p.kill()
                p.wait()
            break
    final_error = over_budget()
    why = why or final_error
    log.close()
    res = Path(cj["iteration_dir"]) / "evolve" / "agent_result.txt"
    if why or p.returncode != 0:
        return {"ok": False, "error": why or f"child exit {p.returncode}", "result": res.read_text() if res.exists() else ""}
    return {"ok": True, "result": res.read_text() if res.exists() else ""}


def child_main(path: str) -> int:
    """Inside the child: run_evolve_agent as evolve_ahe main runs it (argv labelled evolve_ahe.py for the usage hook)."""
    cj = json.loads(Path(path).read_text())
    A = AD.import_ahe()
    sys.argv = [str(HE / "loops/ahe/evolve_ahe.py"), "--v9-proposer"]
    config = ahe_config(cj)
    root, N = Path(cj["root"]), int(cj["iteration"])
    llm = (config.get("agent_debugger") or {}).get("llm") or {}
    ev_llm = A.get_llm_config(config, role="evolve")
    if "anthropic" not in str(ev_llm.get("base_url") or "") or not ev_llm.get("api_key"):
        print("[v8.3 proposer] evolve llm base_url / api_key not resolved (source HE/.env): refusing", flush=True)
        return 3
    _ = llm
    y = root / "evolve_agent" / "evolve_agent.yaml"
    A.apply_agent_yaml_patch(y, A.build_evolve_agent_patch(config.get("evolve_agent", {})), label="evolve_agent_patch")
    A.apply_agent_yaml_patch(y, {"llm_config": {k: v for k, v in ev_llm.items() if k in ("api_key", "base_url", "model") and v}},
                             label="resume_evolve_agent_llm")
    adb_ctx = (config.get("agent_debugger") or {}).get("max_context_tokens")
    if adb_ctx:
        os.environ["ADB_MAX_CONTEXT_TOKENS"] = str(int(adb_ctx))
    q = Path(cj["query_file"]).read_text()
    out = A.run_evolve_agent(config, root, N, q, Path(cj["job"]), Path(cj["iteration_dir"]))
    (Path(cj["iteration_dir"]) / "evolve" / "agent_result.txt").write_text(out or "")
    return 0


def finish(c, i: int, cj: dict, result: str) -> dict | None:
    """evolve_ahe main's post-agent steps; returns the manifest of iteration N or None."""
    A = AD.import_ahe()
    root, N, it = Path(cj["root"]), int(cj["iteration"]), Path(cj["iteration_dir"])
    ws = root / "workspace"
    with contextlib.redirect_stdout(io.StringIO()):
        A.save_evolve_summary(it, N, result)
        A.update_history_after(root, N, result)
        A.git_tag_and_commit(ws, N, result)
        man = A.load_change_manifest(root, N)
        A.archive_change_manifest(root, N)
        st = cj["stats"]
        A.update_iteration_scores(root, {"harbor": {"k": 1}}, N, st["pass_rate"],
                                  st["n_pass"], st["n_total"], Path(cj["job"]), n_exception=st["n_exception"],
                                  stats=None)
    return man


def valid_manifest(man) -> str | None:
    if not isinstance(man, dict):
        return "no change_manifest.json for this iteration"
    ch = man.get("changes")
    if not isinstance(ch, list) or not all(isinstance(x, dict) for x in ch):
        return "change_manifest.json: 'changes' is not a list of objects"
    ids = [str(row.get("id") or f"chg-{j+1}") for j, row in enumerate(ch)]
    if len(set(ids)) != len(ids):
        return "duplicate manifest change id"
    for row in ch:
        deps = row.get("depends_on", [])
        if not isinstance(deps, list) or not all(isinstance(dep, str) and dep for dep in deps):
            return "depends_on must list nonempty IDs"
    retire = man.get("retire_rules", [])
    if not isinstance(retire, list) or not all(isinstance(x, str) for x in retire):
        return "retire_rules must be a list of rule IDs"
    replaced = [row["replaces"] for row in ch if "replaces" in row]
    if not all(isinstance(x, str) and x for x in replaced) or len(set(replaced)) != len(replaced):
        return "replaces must identify a unique inherited rule"
    for row in ch:
        if "replaces" in row and str(row.get("kind", "")).lower() not in ("check","situ") and str(row.get("constraint_level","")).lower() != "plugin_rule":
            return "only plugin rules can replace a rule"
    return None


def retirements(man, split):
    """Keep the previous rule when its replacement is rejected, including legacy mixed requests."""
    explicit = set(man.get("retire_rules", []))
    accepted = {r["chg_id"] for r in split["rules"]}
    replacements = set()
    rejected_unlinked = False
    for j, row in enumerate(man["changes"]):
        cid = str(row.get("id") or f"chg-{j+1}")
        old = row.get("replaces")
        if old:
            explicit.discard(old)
            if cid in accepted:
                replacements.add(old)
        elif cid not in accepted and (str(row.get("kind","")).lower() in ("situ","check")
                                     or str(row.get("constraint_level","")).lower()=="plugin_rule"):
            rejected_unlinked = True
    if rejected_unlinked and explicit:
        split["deferred_retirements"] = sorted(explicit)
        explicit.clear()
    return sorted(explicit | replacements)


def propose_round(c, i: int, *, recs_round: list, state: dict, stmts: dict, reg: dict, classes: set, cur_ws: Path,
                  task_ids, hk, dry: bool) -> dict:
    """One round of AHE's proposer. -> {"ok", "reason", "units", "rules", "rejected", "cost", ...} (ok False ->
    stop this stage for retry)."""
    import benches as BX
    import proposer as P
    pv = priv_of(c)
    pv.mkdir(parents=True, exist_ok=True)
    cache = pv / f"propose_r{i:02d}.json"
    if cache.exists():
        d = json.loads(cache.read_text())
        if d.get("ok") and d.get("base_ws") == Path(cur_ws).name:
            return d
    if not dry and RUNNER is None and not AD.usage_hook_ready():
        out = {"ok": False, "reason": "not started: zz_he_usage_log.pth missing (usage would not be booked)",
               "base_ws": Path(cur_ws).name}
        AD.wj(cache, out)
        return out
    if not dry:
        book(hk, c, i)  # charge any usage left by a previous interrupted attempt
    room, why = cap_left(hk, c, i)
    if why:
        out = {"ok": False, "reason": f"not started: {why}", "base_ws": Path(cur_ws).name}
        AD.wj(cache, out)
        return out
    cj = build_view(c, i, recs_round, state, stmts, reg, cur_ws)
    spec = {**cj, "c": c, "round": i}
    if RUNNER is not None:
        res = RUNNER(spec)
    elif dry:
        res = {"ok": False, "error": "dry run without a mocked agent (ahe_propose.RUNNER)"}
    else:
        res = run_child(cj, hk, c, i, room)
    cost = 0.0 if dry else book(hk, c, i)
    root = Path(cj["root"])
    ws = root / "workspace"
    base_tag = f"base_r{i:02d}"
    if not res.get("ok"):
        out = {"ok": False, "reason": f"agent failed: {res.get('error')}", "cost": cost, "base_ws": Path(cur_ws).name}
        UN.git(ws, "reset", "-q", "--hard", base_tag, check=False)
        UN.git(ws, "clean", "-qfdx", check=False)
        AD.wj(cache, out)
        return out
    man = finish(c, i, cj, res.get("result") or "")
    bad = valid_manifest(man)
    if bad:
        out = {"ok": False, "reason": bad, "cost": cost, "base_ws": Path(cur_ws).name}
        AD.wj(cache, out)
        return out
    head = UN.git(ws, "rev-parse", "HEAD").strip()
    ap = c.get("ahe_proposer") or {}
    sp = UN.split_units(ws, base_tag, head, man, bench=bench_of(c), plugin_file=BX.get(c)["plugin"], task_ids=task_ids,
                        task_content=P.TASK_CONTENT, classes=set(classes), harness=Path(cj["iteration_dir"]) / "input" / "workspace",
                        max_units=int(ap.get("max_units", 6)))
    # Keep patches relative to this actual parent, including edits to earlier additions.
    sp["retire_rules"] = retirements(man, sp)
    by_id = {str(ch.get("id") or f"chg-{j+1}"): ch for j,ch in enumerate(man["changes"])}
    for u in sp["units"]:
        u["predicted_fixes"] = sorted({t for cid in u["chg_ids"] for t in (by_id.get(cid) or {}).get("predicted_fixes") or []
                                       if isinstance(t, str)})
    out = {"ok": True, "reason": None, "cost": cost, "base_ws": Path(cur_ws).name, "iteration": cj["iteration"],
           "base": cj["base"], "head": head, "n_changes": len(man.get("changes") or []), **sp}
    AD.wj(cache, out)
    return out


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "child":
        sys.exit(child_main(sys.argv[2]))
    sys.exit(__doc__)

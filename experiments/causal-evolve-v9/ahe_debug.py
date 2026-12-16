"""[v8.3 FINAL4 2026-12-11: the plugin section shows each class's stored causal relation (causal_rel.graph_excerpt;
frozen per round as before, so r0 keeps its frozen graph); stage-cap message names in-flight reservations.]
[v8.3 FINAL2 2026-12-11, NEW module; used only by loop.py.final2] AHE's ORIGINAL debugger + ONE plugin section,
merged into one debugger pass per task (coordinator design 12-11 ~19:00).

What is AHE's, unchanged (loops/ahe/evolve_ahe.py, imported, functions called as they are):
  - task selection   _build_adb_jobs (agent_debugger.max_tasks = 90, tasks with failures first, most failures first;
                     all-pass tasks after them in "summary" mode; trials grouped by trial-dir name <task>__<suffix>)
  - prompt           _run_single_adb_ask (DEFAULT_DEBUG_QUERY / DEFAULT_SUMMARY_QUERY for k > 1, trace verdicts,
                     verifier test output of failing rollouts, timeout notes; 3 attempts with backoff; AHE's own
                     fallback text when adb fails)
  - tooling          the adb CLI (agent_debugger_core: debugger_agent, its system prompt, tools, 25 iterations)
  - model / settings agent_debugger of the bench's AHE baseline config (configs/... chain, = base.yaml + the Haiku
                     overlays) with the baseline protocol's debugger overrides (experiments/main-ahe-aw /
                     main-ahe3 / main-ahe-swe protocol.json "debugger": Haiku 5.5 effort medium, 16 in parallel,
                     600 s per task, 3 attempts), k = protocol k (2)
  - output files     _write_debugger_analyse: overview.md + detail/<task>.md (Trace Paths, QA Analysis, Verifier Test
                     Output), here under runs/<run>/round_XX/ahe_analysis/
What this module adds (and only this):
  1. the round's trials are COPIED (trace, verifier output, result.json) into round_XX/ahe_analysis/job/<task>__<sfx>
     (the Harbor job layout AHE reads); verifier output then gets the same treatment as in the bench's AHE arm
     (AppWorld: appworld-common/redact.py redact_report; τ³: main-split2/verifier_summary.apply_tree; SWE:
     swe-common/redact.py redact_job, raw output moved to round_XX/ahe_private/). Only trials listed in this round's
     rows.tsv are copied (isolation check); the originals are never touched.
  2. ONE section appended to AHE's query (after AHE's text, verbatim): the plugin's layered causal graph (frozen per
     round in ahe_analysis/plugin_graph.json; = semantic.graph_excerpt) and, per trace, its fire index; the full
     fire log of each trace is a file next to its trace (agent/plugin_fires.md), the graph also as plugin_graph.md.
     The section asks for ONE fenced JSON block at the end: one entry per trace + one contrast entry per mixed task.
  3. adb runs through adb_guarded.sh -> adb_guard.py: the same adb main(), plus AHE's IsolationGuardMiddleware with
     path patterns that refuse every absolute path outside round_XX/ahe_analysis, "..", ~ / $HOME and ~/.adb; adb's
     trace normalisation goes to ahe_analysis/adb_runtime instead of the shared ~/.adb/runtime (which holds the
     normalised traces of every run any debugger ever read); cwd = ahe_analysis.
  4. cost: every adb process logs its Anthropic usage (scripts/usage_hook, HE_USAGE_LOG per task) and is booked into
     the run's cost ledger as stage r<i>/debugger (stage cap + total cap checked before each task is started).
  5. caching across relays: per task results/<task>.json (kept unless the response is an adb error); usage booked
     once per task (usage_booked.json; a process killed mid-task is booked at the next start).
Statements: debugger_statements() turns the JSON entries into statements.json entries (same schema semantic.py
writes: fail / success / contrast, matches / new / rule_effects / graph_sha) with a pointer "diag" to the detail file
(the bottom-layer evidence). Same selection as v8.2: every failed graded run; <= SUCC_PER_TASK earliest passing runs
per task; one contrast per task with both outcomes. Missing / invalid entry for a needed run -> ONE small Haiku call
per task (stage dbg_extract) that extracts the entries from that task's diagnosis + the graph (counted: fallback
rate). Runs the debugger did not analyse (tasks beyond max_tasks, adb errors) stay to the v8.2 statement writer
(semantic.statements, unchanged), which runs right after on whatever is still missing.
Dry (config "dry"): everything above except the adb process: AHE's query is built and saved, the response is a
deterministic stub (every 4th task without a valid JSON block, to exercise the fallback), extraction is a stub.
"""
from __future__ import annotations

import contextlib
import copy
import hashlib
import io
import json
import os
import re
import shutil
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

X = Path(__file__).resolve().parent
HE = X.parents[1]
sys.path.insert(0, str(X))

import semantic as SM  # noqa: E402
from haiku import CapReached, jl, price, wj  # noqa: E402

SHIM = X / "adb_guarded.sh"
BASELINE = {"appworld": ("main-ahe-aw", "aw"), "tau3": ("main-ahe3", "t3"), "swe": ("main-ahe-swe", "swe")}
TRIAL_SUFFIX = re.compile(r"__[A-Za-z0-9]{6,}$")   # = evolve_ahe._TRIAL_SUFFIX_RE
EST_TASK_USD = {"appworld": 0.0065, "tau3": 0.009, "swe": 0.0065}   # [FINAL4] swe: r0 measured $0.0062/task   # baseline debugger $/task x 1.25 (plugin section)
EXCERPT_CHARS = 800
KINDS = ("omission", "wrong_action", "extra_action", "premature_end", "error_loop", "other")
_A = None
_LOCK = threading.Lock()


# ------------------------------------------------------------------ AHE + its settings
def import_ahe():
    """loops/ahe/evolve_ahe.py as a module (= ahe_round.import_loop; its import prints masked env keys: silenced)."""
    global _A
    if _A is None:
        sys.path.insert(0, str(HE / "loops/ahe"))
        with contextlib.redirect_stdout(io.StringIO()):
            import evolve_ahe as A
        _A = A
    return _A


def enabled(c) -> bool:
    return bool((c.get("ahe_debugger") or {}).get("enabled"))


def bench_of(c) -> str:
    return (c or {}).get("bench", "tau3")


def baseline_protocol(c) -> tuple:
    """(protocol dict with the run's overrides merged, bench key) of the bench's AHE baseline arm."""
    d, key = BASELINE[bench_of(c)]
    p = json.loads((HE / "experiments" / d / "protocol.json").read_text())
    if key == "aw" and c.get("aw_split", "std") != "std":
        p = {**p, **{k: v for k, v in p["aw_split_overrides"][c["aw_split"]].items() if not k.startswith("_")}}
    if key == "swe":
        sb = (Path(c["out"]) / "swe_bench.txt").read_text().strip() if (Path(c["out"]) / "swe_bench.txt").exists() \
            else os.environ.get("SWE_BENCH", "rebench")
        ov = (p.get("swe_bench_overrides") or {}).get(sb)
        if ov:
            p = {**p, **{k: v for k, v in ov.items() if not k.startswith("_")}}
    return p, key


def adb_settings(c) -> tuple:
    """(agent_debugger dict as the baseline's AHE run uses it, k, non-secret summary). = mahe.config_dict's
    agent_debugger block deep-merged over the base config chain (evolve_ahe.load_config), plus the visibility dict
    AHE's main passes (debugger_visibility). Secrets stay in memory (never written)."""
    A = import_ahe()
    p, key = baseline_protocol(c)
    base = HE / p["base_config"][key]
    with contextlib.redirect_stdout(io.StringIO()):
        cfg = A.load_config(str(base))
    db = p["debugger"]
    over = {"enabled": True, "max_concurrent": int(db["max_concurrent"]), "timeout_per_task": int(db["timeout_per_task"]),
            "retry_attempts": int(db["retry_attempts"]),
            "llm": {"model": db["model"], "output_config": {"effort": db["effort"]}}}
    ad = A.deep_merge(copy.deepcopy(cfg.get("agent_debugger") or {}), over)
    ad["visibility"] = A.debugger_visibility(cfg)
    k = int(p.get("k", 2))
    llm = ad.get("llm") or {}
    summary = {"base_config": str(base.relative_to(HE)), "k": k,
               **{x: ad.get(x) for x in ("max_tasks", "max_concurrent", "timeout_per_task", "retry_attempts",
                                         "retry_backoff_seconds", "failure_taxonomy")},
               "llm": {x: llm.get(x) for x in ("model", "api_type", "max_tokens", "thinking", "output_config", "stream")},
               "hide_test_results": bool(A.hide_test_results_from_agents(ad))}
    return ad, k, summary


# ------------------------------------------------------------------ paths
def adir(c, i) -> Path:
    return Path(c["out"]) / f"round_{i:02d}" / "ahe_analysis"


def pdir(c, i) -> Path:
    """Private side of the round (raw SWE verifier output, guard log, usage): outside the debugger's root."""
    return Path(c["out"]) / f"round_{i:02d}" / "ahe_private"


def copy_name(r: dict) -> str:
    m = TRIAL_SUFFIX.search(str(r["run_id"]))
    sfx = m.group(0) if m else "__" + hashlib.sha256(str(r["run_id"]).encode()).hexdigest()[:8]
    return f"{r['task']}{sfx}"


def round_row_dirs(c, i) -> list:
    out = []
    p = Path(c["out"]) / f"round_{i:02d}" / "rows.tsv"
    for line in p.read_text().splitlines() if p.exists() else []:
        f = line.split("\t")
        if len(f) >= 4 and f[3]:
            out.append(Path(f[3]).resolve())
    return out


def isolation_check(c, i, recs: list) -> list:
    """Every trial the debugger will see must be a trial of THIS run's round i: round field == i and the trial dir
    under one of the row dirs of round_XX/rows.tsv. Returns the violations (empty = ok)."""
    rows = round_row_dirs(c, i)
    bad = []
    for r in recs:
        td = Path(str(r.get("trial_dir") or "")).resolve()
        if r.get("round") != i or not any(str(td).startswith(str(d) + os.sep) for d in rows):
            bad.append(str(r.get("run_id")))
    return bad


# ------------------------------------------------------------------ job dir (copies)
def _cp(src: Path, dst: Path) -> bool:
    if not src.exists():
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return True


def prepare_job(c, i, recs: list) -> tuple:
    """Copy the round's trials into ahe_analysis/job (idempotent) and apply the bench's AHE-arm verifier treatment.
    Returns (job dir, {copy name: record}, log)."""
    job = adir(c, i) / "job"
    job.mkdir(parents=True, exist_ok=True)
    by_task = {}
    for r in recs:
        by_task.setdefault(r["task"], []).append(r)
    names, log = {}, {"copied": 0, "skipped_no_trace": [], "reused": 0}
    for t, rs in sorted(by_task.items()):
        tds = [Path(str(r.get("trial_dir") or "")) for r in rs]
        need_raw = not all((td / "agent/nexau_in_memory_tracer.cleaned.json").exists() for td in tds)
        for r, td in zip(rs, tds):
            n = copy_name(r)
            d = job / n
            if (d / ".copied").exists():
                names[n] = r
                log["reused"] += 1
                continue
            if not ((td / "agent/nexau_in_memory_tracer.cleaned.json").exists()
                    or (td / "agent/nexau_in_memory_tracer.json").exists()):
                log["skipped_no_trace"].append(r["run_id"])
                continue
            _cp(td / "agent/nexau_in_memory_tracer.cleaned.json", d / "agent/nexau_in_memory_tracer.cleaned.json")
            if need_raw:
                _cp(td / "agent/nexau_in_memory_tracer.json", d / "agent/nexau_in_memory_tracer.json")
            for f in ("verifier/reward.txt", "verifier/test-stdout.txt", "result.json", "exception.txt"):
                _cp(td / f, d / f)
            if bench_of(c) == "swe":
                _cp(td / "verifier/report.json", d / "verifier/report.json")
            (d / ".copied").write_text(str(r["run_id"]))
            names[n] = r
            log["copied"] += 1
    log["verifier"] = treat_verifier(c, i, job)
    return job, names, log


def _load(path: Path, name: str):
    import importlib.util
    spec = importlib.util.spec_from_file_location(name, path)
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def treat_verifier(c, i, job: Path) -> dict:
    """The verifier treatment of the bench's AHE arm (ahe_round.compute_stats change 2), on the copies."""
    b = bench_of(c)
    if b == "appworld":
        red = _load(HE / "experiments/appworld-common/redact.py", "he_appworld_redact").redact_report
        n = rw = 0
        for f in sorted(job.glob("*/verifier/test-stdout.txt")):
            old = f.read_text(errors="replace")
            new = red(old)
            n += 1
            if new != old:
                f.write_text(new)
                rw += 1
        return {"redact": "appworld-common/redact.py", "n_files": n, "n_rewritten": rw}
    if b == "swe":
        R = _load(HE / "experiments/swe-common/redact.py", "he_swe_redact")
        counts = R.redact_job(job, pdir(c, i) / "verifier_raw")
        left = R.check_clean(job)
        if left:
            raise RuntimeError(f"raw verifier output left in {len(left)} copied trial dirs, e.g. {left[0]}")
        return {"redact": "swe-common/redact.py", **counts}
    sys.path.insert(0, str(HE / "experiments/main-split2"))
    import verifier_summary as VS
    return {"verifier_summary": VS.apply_tree(job)}


# ------------------------------------------------------------------ the plugin section
def frozen_graph(c, i) -> tuple:
    """(graph text, {gid: layer}, edits by id) as the plugin stands before this round's grouping; frozen in
    ahe_analysis/plugin_graph.json the first time, so a relay rerun sees the same section (cache stays valid)."""
    p = adir(c, i) / "plugin_graph.json"
    ctx = SM.plugin_context(c)
    if p.exists():
        g = jl(p)
        return g["graph"], g["shown"], ctx["edits"], ctx
    import causal_rel as CR   # [v8.3 FINAL4] each class with its stored explicit causal relation
    graph, shown = CR.graph_excerpt(ctx, c)
    import interventions as policy
    graph += "\n" + policy.feedback({"edits": list(ctx["edits"].values())})

    wj(p, {"graph": graph, "shown": shown, "sha": SM._h(graph), "time": time.strftime("%Y-%m-%d %H:%M:%S")})
    (adir(c, i) / "plugin_graph.md").write_text("# Layered causal graph of the plugin (before this round's grouping)\n\n"
                                                + (graph or "(no class yet)") + "\n")
    return graph, shown, ctx["edits"], ctx


SECTION = """

## Plugin section (added by the loop; answer the questions above first, exactly as asked; the JSON block below does
not count toward the word limit)
The agent's harness carries a plugin that keeps a LAYERED CAUSAL GRAPH of the agent's runs: an upper class = the same
mechanism in several tasks and several kinds of steps; mid = several tasks, one kind of step; "rule" = the note the
plugin shows right before such a step. Current graph, top-down (also in {graph_file}):
{graph}

Traces of this task (traceNN = the order of the trace files above):
{traces}
A fired note stopped the agent's call once, before it ran, and showed the note; in the trace it is the tool result
that starts with "[Check before this action]". Judge each fired rule from the steps after that point: followed (the
agent did what the note asked), ignored (it repeated the call unchanged or did something else), followed_no_help (it
did what the note asked, but the run still failed).

End your answer with ONE fenced JSON block (```json ... ```), nothing after it:
{{"entries": [
  {{"run_id": "<run id of the trace>", "outcome": "pass|fail",
    "statement": "<fail: the most likely cause; pass: the procedure that made it pass (which reads gave which values to which writes, in what order). One or two sentences at the level of a reusable type: no task-specific values, identifiers, amounts, dates, or names of people / products>",
    "kind": "omission|wrong_action|extra_action|premature_end|error_loop|other (fail only)",
    "anchor": "<fail: one of the trace's decision points listed above; pass: null>",
    "steps": [{{"write": "<a write type of this run>", "sources": {{"<argument>": "<read type or customer>"}}}}] (pass only, else []),
    "matches": [{{"class": "<listed class id>", "relation": "confirms|refines|contradicts", "how": "<short, for refines / contradicts>"}}],
    "new": true|false,
    "rule_effects": [{{"rule": "<fired rule id>", "effect": "followed|ignored|followed_no_help"}}]}},
  ... one entry per trace ...{contrast}
]}}
"matches": go through the graph top-down (upper, then mid) and list the classes this run's causal chain matches:
CONFIRMS = same mechanism; REFINES = same mechanism, but the run shows a more precise condition or step (say how);
CONTRADICTS = a failing run did what the class's rule asks at that step and still failed there, or a passing run did
what the class says makes runs fail and still passed. [] and "new": true when no listed class matches."""

CONTRAST = """
  plus ONE contrast entry (this task has passing and failing traces):
  {"run_id": "contrast", "statement": "<what the passing traces did that the failing ones did not, type level>",
   "steps": [{"write": "<write type the passing runs did right>", "sources": {"<argument>": "<read type or customer>"}}],
   "matches": [...], "new": true|false}"""


def trace_line(k: int, r: dict, edits: dict, fires_file: Path) -> str:
    fires, fired, nr = SM.fire_log(r, edits)
    on = set(r.get("on_edits") or [])
    out = "PASS" if r.get("passed") == 1 else ("FAIL" if r.get("passed") == 0 else "UNGRADED")
    parts = [f"- trace{k:02d} = run {r['run_id']} ({out})"]
    parts.append(f"arm {r.get('role')}, removed {r.get('removed', [])}")
    if r.get("passed") == 0:
        parts.append(f"decision points (its failed checks' write types): {', '.join(SM.anchors_of(r))}")
    ws = sorted(SM._writes([r]) - SM.SPECIAL)
    parts.append(f"write types it made: {', '.join(ws)[:300] or '(none)'}")
    if fired:
        idx = "; ".join(f"{e} ({'ON' if e in on else 'OFF'} in this run, class {edits[e].get('target')})" for e in fired)
        parts.append(f"plugin notes fired: {idx} -> full fire log: {fires_file}")
    else:
        parts.append("no plugin note fired")
    if nr:
        parts.append(f"rules ON that never fired (not_reached, set by the loop): {', '.join(nr)}")
    return "; ".join(parts)


def write_fires(job: Path, names: dict, edits: dict) -> None:
    for n, r in names.items():
        fires, fired, nr = SM.fire_log(r, edits)
        txt = f"# Plugin fire log of run {r['run_id']}\n\n" + (fires or "(no plugin note fired)") + \
              (f"\n\nRules ON in this run that never fired: {', '.join(nr)}\n" if nr else "\n")
        (job / n / "agent" / "plugin_fires.md").write_text(txt)


def section_for(job_obj, names: dict, graph: str, edits: dict, graph_file: Path) -> str:
    rs = [names[Path(tp).parent.parent.name] for tp in job_obj.trace_paths]
    lines = [trace_line(k + 1, r, edits, Path(tp).parent / "plugin_fires.md")
             for k, (r, tp) in enumerate(zip(rs, job_obj.trace_paths))]
    mixed = any(r.get("passed") == 1 for r in rs) and any(r.get("passed") == 0 for r in rs)
    return SECTION.format(graph_file=graph_file, graph=graph or "(no class yet)", traces="\n".join(lines),
                          contrast=CONTRAST if mixed else "")


# ------------------------------------------------------------------ cost
def usage_cost(u: dict) -> float:
    inp = u.get("input_tokens", 0) + 1.25 * (u.get("cache_creation_input_tokens") or 0) + \
        0.10 * (u.get("cache_read_input_tokens") or 0)
    return price(inp, u.get("output_tokens", 0))


def book_usage(hk, c, i, task: str) -> float:
    """Book (once) the usage an adb process logged for this task into the run's ledger (stage r<i>/debugger)."""
    f = pdir(c, i) / "usage" / f"{task}.jsonl"
    bp = pdir(c, i) / "usage_booked.json"
    usd, n = 0.0, 0
    for line in f.read_text().splitlines() if f.exists() else []:
        try:
            usd += usage_cost(json.loads(line))
            n += 1
        except ValueError:
            continue
    with hk.lock:
        booked = jl(bp, {})
        d = usd - float(booked.get(task, 0.0))
        if d > 1e-9:
            sk = f"r{i:02d}/debugger"
            hk.led["spent"] += d
            hk.led["by_stage"][sk] = hk.led["by_stage"].get(sk, 0.0) + d
            hk.led["calls"].append({"stage": sk, "id": task, "adb_calls": n, "cost_usd": d,
                                    "time": time.strftime("%Y-%m-%d %H:%M:%S")})
            wj(hk.L, hk.led)
            booked[task] = usd
            wj(bp, booked)
    return usd


def reserve(hk, i: int, est: float) -> str | None:
    """Cap check before one task's adb process (= Haiku.ask's check, stage 'debugger'). None = go; else the reason.
    Dry: the estimate is booked (as Haiku.ask does in dry mode)."""
    sk = f"r{i:02d}/debugger"
    cap_s = hk.h["stage_caps"]["debugger"]
    with hk.lock:
        spent_s = hk.led["by_stage"].get(sk, 0.0)
        other = float(hk.other_spent() or 0.0)
        if hk.led["spent"] + other + hk.reserved + est > hk.h["total_cap"]:
            return f"total cap: spent {hk.led['spent']:.4f} + other {other:.4f} + in flight {hk.reserved:.4f} + est {est:.4f} > {hk.h['total_cap']}"
        if spent_s + hk.reserved_stage.get(sk, 0.0) + est > cap_s:
            return (f"stage cap {sk}: spent {spent_s:.4f} + in flight {hk.reserved_stage.get(sk, 0.0):.4f} + est "
                    f"{est:.4f} > {cap_s}")   # [FINAL4] the message names the in-flight reservations
        if hk.dry:
            hk.led["spent"] += est
            hk.led["by_stage"][sk] = spent_s + est
            hk.led["calls"].append({"stage": sk, "dry": True, "est_usd": est, "time": time.strftime("%Y-%m-%d %H:%M:%S")})
            wj(hk.L, hk.led)
            return None
        hk.reserved += est
        hk.reserved_stage[sk] = hk.reserved_stage.get(sk, 0.0) + est
    return None


def release(hk, i: int, est: float) -> None:
    if hk.dry:
        return
    sk = f"r{i:02d}/debugger"
    with hk.lock:
        hk.reserved -= est
        hk.reserved_stage[sk] -= est


def usage_hook_ready() -> bool:
    import sysconfig
    p = Path(sysconfig.get_paths()["purelib"]) / "zz_he_usage_log.pth"
    return p.exists() and "he_usage_hook" in p.read_text()


# ------------------------------------------------------------------ dry stub
def stub_response(job_obj, names: dict, broken: bool) -> str:
    rs = [names[Path(tp).parent.parent.name] for tp in job_obj.trace_paths]
    ents = []
    for r in rs:
        if r.get("passed") == 0 and any(not s["passed"] for s in r["slots"]):
            s0 = SM._stub_statement(r)
            ents.append({"run_id": r["run_id"], "outcome": "fail", "statement": s0["cause"], "kind": "other",
                         "anchor": s0["anchor"], "steps": [], "matches": [], "new": True,
                         "rule_effects": [{"rule": e, "effect": "ignored"} for e in SM.fire_log(r, {})[1]]})
        elif r.get("passed") == 1:
            ws = sorted(SM._writes([r]) - SM.SPECIAL)
            ents.append({"run_id": r["run_id"], "outcome": "pass", "statement": f"(dry) success: wrote {', '.join(ws) or 'nothing'} after reading",
                         "anchor": None, "steps": [{"write": w, "sources": {}} for w in ws], "matches": [], "new": True,
                         "rule_effects": []})
    if any(r.get("passed") == 1 for r in rs) and any(r.get("passed") == 0 for r in rs):
        ents.append({"run_id": "contrast", "statement": "(dry) contrast: passing runs completed the required writes",
                     "steps": [], "matches": [], "new": True})
    body = json.dumps({"entries": ents}, indent=1)
    if broken:
        body = body[: len(body) // 2]   # a cut-off block: invalid JSON
    return ("ROOT CAUSE: (dry stub, no API) the failing traces skipped a required write.\n\n"
            "PASS vs FAIL: (dry)\n\n```json\n" + body + "\n```")


# ------------------------------------------------------------------ the debugger pass
def run_debugger(c, i: int, recs_round: list, hk, dry: bool) -> dict:
    """AHE's debugger over this round's trials (+ the plugin section). Writes ahe_analysis/{overview.md, detail/,
    results/, queries/, debugger.json}. Returns the debugger.json content."""
    A = import_ahe()
    ad_dir, pv = adir(c, i), pdir(c, i)
    ad_dir.mkdir(parents=True, exist_ok=True)
    (pv / "usage").mkdir(parents=True, exist_ok=True)
    if "debugger" not in (hk.h.get("stage_caps") or {}):
        raise SystemExit("ahe_debugger: the config's haiku.stage_caps has no 'debugger' cap: refusing")
    if not dry and not usage_hook_ready():
        raise SystemExit("ahe_debugger: zz_he_usage_log.pth missing in the venv: adb usage would not be booked: refusing")
    bad = isolation_check(c, i, recs_round)
    if bad:
        raise SystemExit(f"ahe_debugger r{i}: {len(bad)} record(s) are not trials of this run's round {i} "
                         f"(e.g. {bad[0]}): refusing")
    ad, k, summ = adb_settings(c)
    if not dry and ("anthropic" not in str((ad.get("llm") or {}).get("base_url") or "")
                    or not (ad.get("llm") or {}).get("api_key")):
        # ${ANTHROPIC_BASE_URL} / key unresolved: adb would fall back to LLM_BASE_URL (the vLLM executor endpoint)
        raise SystemExit("ahe_debugger: agent_debugger.llm base_url / api_key not resolved (source HE/.env): refusing")
    job, names, plog = prepare_job(c, i, recs_round)
    graph, shown, edits, _ctx = frozen_graph(c, i)
    write_fires(job, names, edits)
    with contextlib.redirect_stdout(io.StringIO()) as so:
        stats = A.compute_stats(job, k=k)
    jobs = A._build_adb_jobs(stats["task_results"], job, ad, timeout_tasks=stats.get("timeout_tasks"))
    for f in sorted(ad_dir.glob("results/*.json")):   # usage of processes killed in an earlier piece
        book_usage(hk, c, i, f.stem)
    for f in sorted((pv / "usage").glob("*.jsonl")):
        book_usage(hk, c, i, f.stem)
    by_task = {j.task_name: j for j in jobs}
    sections = {t: section_for(j, names, graph, edits, ad_dir / "plugin_graph.md") for t, j in by_task.items()}
    (ad_dir / "queries").mkdir(exist_ok=True)
    (ad_dir / "results").mkdir(exist_ok=True)
    est = float((c.get("ahe_debugger") or {}).get("est_task_usd") or EST_TASK_USD[bench_of(c)])
    broken_every = int((c.get("ahe_debugger") or {}).get("dry_broken_every", 4))

    def task_of_cmd(cmd) -> str:
        tp = cmd[cmd.index("-t") + 1]
        return names[Path(tp).parent.parent.name]["task"]

    orig_invoke, orig_find, orig_sync = A._invoke_adb_ask_once, A._find_adb, A._sync_adb_llm_config

    def invoke(cmd, env, timeout):
        t = task_of_cmd(cmd)
        cmd = list(cmd)
        qi = cmd.index("-q") + 1
        cmd[qi] = cmd[qi] + sections[t]
        (ad_dir / "queries" / f"{t}.txt").write_text(cmd[qi])
        if dry:
            return stub_response(by_task[t], names, broken=(sorted(by_task).index(t) % broken_every == 0))
        env = dict(env)
        env.update({"HE_USAGE_LOG": str(pv / "usage" / f"{t}.jsonl"), "HE_USAGE_STEP": f"r{i}",
                    "ADB_GUARD_ROOT": str(ad_dir), "ADB_GUARD_LOG": str(pv / "guard_blocked.jsonl"),
                    "ADB_SANDBOX_WORK_DIR": str(ad_dir)})
        return orig_invoke(cmd, env, timeout)

    results, capped, n_cached = [], [], 0

    def one(j):
        p = ad_dir / "results" / f"{j.task_name}.json"
        r0 = jl(p)
        if r0 and not str(r0.get("response", "")).startswith("[adb") and r0.get("section_sha") == SM._h(sections[j.task_name]):
            return r0, True
        why = reserve(hk, i, est)
        if why:
            return {"task_name": j.task_name, "capped": why}, False
        try:
            r = A._run_single_adb_ask(j, ad, k=k)
        finally:
            release(hk, i, est)
            if not dry:
                book_usage(hk, c, i, j.task_name)
        r["section_sha"] = SM._h(sections[j.task_name])
        wj(p, r)
        return r, False

    A._invoke_adb_ask_once = invoke
    if not dry:
        A._find_adb = lambda: str(SHIM)
        A._adb_path = str(SHIM)
    else:
        A._sync_adb_llm_config = lambda llm_cfg: True
    try:
        todo = list(jobs)
        if todo:   # AHE: the first job serially (warms adb's runtime), then max_concurrent in parallel
            r, cached = one(todo[0])
            results.append(r)
            n_cached += cached
            with ThreadPoolExecutor(max_workers=max(1, int(ad.get("max_concurrent", 10)))) as ex:
                futs = [ex.submit(one, j) for j in todo[1:]]
                for f in as_completed(futs):
                    r, cached = f.result()
                    results.append(r)
                    n_cached += cached
    finally:
        A._invoke_adb_ask_once, A._find_adb, A._sync_adb_llm_config = orig_invoke, orig_find, orig_sync
    capped = [r for r in results if r.get("capped")]
    if capped:
        raise CapReached(f"ahe_debugger r{i}: {len(capped)} task(s) not started ({capped[0]['capped']}); done ones "
                         "are cached, the relay continues after the cap is raised")
    results.sort(key=lambda r: (r["mode"] == "summary", -r["n_fail"]))   # = run_parallel_adb_ask
    A._write_debugger_analyse(results, ad_dir.parent, i, hide_results=bool(A.hide_test_results_from_agents(ad)),
                              analyse_dir=ad_dir, failure_taxonomy=bool(ad.get("failure_taxonomy")))
    selected = {r["task_name"] for r in results}
    info = {"time": time.strftime("%Y-%m-%d %H:%M:%S"), "dry": dry, "settings": summ, "prepare": plog,
            "stats_log": so.getvalue()[-2000:], "n_tasks_round": len({r["task"] for r in recs_round}),
            "n_selected": len(selected), "n_cached": n_cached,
            "n_adb_error": sum(1 for r in results if str(r["response"]).startswith("[adb")),
            "not_selected": sorted({r["task"] for r in recs_round} - selected),
            "graph_sha": SM._h(graph),
            "tasks": {r["task_name"]: {"mode": r["mode"], "detail": f"round_{i:02d}/ahe_analysis/detail/{r['task_name']}.md",
                                       "runs": [names[Path(tp).parent.parent.name]["run_id"] for tp in r["trace_paths"]],
                                       "adb_error": str(r["response"]).startswith("[adb")}
                      for r in results}}
    wj(ad_dir.parent / "ahe_debugger.json", info)   # outside the debugger's root (never read by it)
    return {**info, "responses": {r["task_name"]: r["response"] for r in results}}


# ------------------------------------------------------------------ JSON block -> statements
_FENCE = re.compile(r"```(?:json|JSON)?\s*\n(.*?)\n?```", re.S)


def parse_block(text: str):
    """The entries list of the LAST fenced JSON block holding "entries" (or a bare trailing object); None if none
    parses."""
    s = str(text or "")
    cands = [m.group(1) for m in _FENCE.finditer(s)][::-1]
    k = s.rfind('{"entries"')
    if k >= 0:
        cands.append(s[k: s.rfind("}") + 1])
    for b in cands:
        try:
            j = json.loads(b)
        except ValueError:
            continue
        if isinstance(j, dict) and isinstance(j.get("entries"), list):
            return j["entries"]
    return None


def valid_entry(e, run_ids: set) -> bool:
    return isinstance(e, dict) and (e.get("run_id") in run_ids or e.get("run_id") == "contrast") \
        and isinstance(e.get("statement"), str) and bool(e["statement"].strip())


def effects_dict(e: dict) -> dict:
    ef = e.get("rule_effects")
    if isinstance(ef, dict):
        return ef
    out = {}
    for x in ef or [] if isinstance(ef, list) else []:
        if isinstance(x, dict) and x.get("rule"):
            out[str(x["rule"])] = x.get("effect")
    return out


P_EXTRACT = """A trace debugger analysed the runs of ONE task of {agent}. Its diagnosis (task-specific details are for
understanding only):
{diag}
{section}
Return JSON only: {{"entries": [...]}} with exactly the fields described above, one entry per listed trace (plus the
contrast entry when asked), taken from the diagnosis; type level, no task-specific values."""


def needed(recs_all: list, task: str, rs_round: list, have: dict) -> tuple:
    """(needed run ids, needs contrast) of one analysed task, by the v8.2 selection rules."""
    allt = [r for r in recs_all if r["task"] == task]
    succ = {r["run_id"] for r in SM.graded_runs(allt, 1)[:SM.SUCC_PER_TASK]}
    need = []
    for r in rs_round:
        if r["run_id"] in have:
            continue
        if r in SM.failed_runs([r]) or (r.get("passed") == 1 and r.get("basis") and r["run_id"] in succ):
            need.append(r["run_id"])
    ps = SM.graded_runs(allt, 1)
    fs = [r for r in SM.graded_runs(allt, 0) if any(not s["passed"] for s in r["slots"])]
    rp = any(r.get("passed") == 1 for r in rs_round) and any(r in fs for r in rs_round)
    return need, bool(ps and fs and rp and f"C:{task}" not in have)


def make_statement(r_or_task, e: dict, *, kind: str, i: int, graph: str, shown: dict, edits: dict, diag: dict,
                   rs_round: list | None = None) -> tuple:
    if kind == "contrast":
        t = r_or_task
        ps = [r for r in rs_round if r.get("passed") == 1]
        allowed = SM._writes(ps)
        st = {"sid": f"C:{t}", "task": t, "round": i, "kind": "contrast", "anchor": None, "fail_wtypes": [],
              "cause": SM.clean_cause(e.get("statement")), "steps": SM.steps_of(e, allowed - SM.SPECIAL),
              "ok": bool(str(e.get("statement") or "").strip())}
        st.update(SM.parse_plugin(e, shown, [], [], with_effects=False), graph_sha=SM._h(graph))
        st.update(diag=diag, src="ahe_debugger")
        return st["sid"], st
    r = r_or_task
    fires, fired, nr = SM.fire_log(r, edits)
    res = {**e, "rule_effects": effects_dict(e)}
    if r.get("passed") == 0:
        anc = SM.anchors_of(r)
        st = {"sid": r["run_id"], "task": r["task"], "round": r["round"],
              "anchor": e.get("anchor") if e.get("anchor") in anc else anc[0],
              "fail_wtypes": sorted({s["wtype"] for s in r["slots"] if not s["passed"]}),
              "cause": SM.clean_cause(e.get("statement")),
              "kind": e.get("kind") if e.get("kind") in KINDS else "other",
              "ok": bool(str(e.get("statement") or "").strip())}
        if graph or fires or nr:
            st.update(SM.parse_plugin(res, shown, fired, nr), graph_sha=SM._h(graph))
    else:
        allowed = SM._writes([r]) - SM.SPECIAL
        st = {"sid": r["run_id"], "task": r["task"], "round": r["round"], "kind": "success", "anchor": None,
              "fail_wtypes": [], "cause": SM.clean_cause(e.get("statement")), "steps": SM.steps_of(e, allowed),
              "ok": bool(str(e.get("statement") or "").strip())}
        if graph or fired or nr:
            st.update(SM.parse_plugin(res, shown, fired, nr, with_effects=True), graph_sha=SM._h(graph))
    st.update(diag=diag, src="ahe_debugger")
    return st["sid"], st


def qa_text(detail: Path) -> str:
    """The QA Analysis part of a detail file (AHE's diagnosis), without the JSON block."""
    s = detail.read_text(errors="replace") if detail.exists() else ""
    a = s.find("## QA Analysis")
    b = s.find("\n## Verifier Test Output")
    s = s[a + len("## QA Analysis"): b if b > a else None] if a >= 0 else s
    s = _FENCE.sub("", s)
    return re.sub(r"```(?:json|JSON)?\s*\n.*\Z", "", s, flags=re.S).strip()   # also a cut-off block


def stub_extract(rs: list, need_c: bool) -> dict:
    ents = []
    for r in rs:
        if r.get("passed") == 0:
            s0 = SM._stub_statement(r)
            ents.append({"run_id": r["run_id"], "statement": s0["cause"], "anchor": s0["anchor"], "kind": "other"})
        else:
            ents.append({"run_id": r["run_id"], "statement": "(dry extract) success",
                         "steps": [{"write": w, "sources": {}} for w in sorted(SM._writes([r]))]})
    if need_c:
        ents.append({"run_id": "contrast", "statement": "(dry extract) contrast", "steps": []})
    return {"entries": ents}


def debugger_statements(c, i: int, recs_all: list, dbg: dict, hk, agent: str, dry: bool) -> dict:
    """Statements from the debugger's JSON blocks (fallback: one dbg_extract call per task) into statements.json.
    Writes ahe_analysis/entries.json (every parsed entry, incl. traces not needed for a statement) and returns
    counts (fallback rate)."""
    p = Path(c["out"]) / "semantic" / "statements.json"
    have = jl(p, {})
    graph, shown, edits, _ctx = frozen_graph(c, i)
    by_run = {r["run_id"]: r for r in recs_all if r.get("round") == i}
    cnt = {"traces_needed": 0, "from_block": 0, "fallback_traces": 0, "fallback_tasks": 0, "fallback_failed": 0,
           "contrast_from_block": 0, "contrast_fallback": 0, "adb_error_tasks_left_to_v82": 0}
    all_entries, flog = {}, []
    for t, info in sorted(dbg["tasks"].items()):
        if info["adb_error"]:
            cnt["adb_error_tasks_left_to_v82"] += 1
            continue
        rs = [by_run[x] for x in info["runs"] if x in by_run]
        need, need_c = needed(recs_all, t, rs, have)
        ents = parse_block(dbg["responses"].get(t)) or []
        good = {e["run_id"]: e for e in ents if valid_entry(e, set(info["runs"]))}
        all_entries[t] = {"entries": ents, "valid": sorted(good)}
        tr = {x: f"trace{k + 1:02d}" for k, x in enumerate(info["runs"])}
        missing = [x for x in need if x not in good]
        miss_c = need_c and "contrast" not in good
        cnt["traces_needed"] += len(need)
        cnt["from_block"] += len(need) - len(missing)
        cnt["contrast_from_block"] += int(need_c and not miss_c)
        src = {x: "debugger" for x in good}
        if missing or miss_c:
            cnt["fallback_tasks"] += 1
            cnt["fallback_traces"] += len(missing)
            cnt["contrast_fallback"] += int(miss_c)
            mrs = [by_run[x] for x in missing]
            sec = SECTION.format(graph_file="(not available)", graph=graph or "(no class yet)",
                                 traces="\n".join(trace_line(int(tr[x][5:]), by_run[x], edits, Path("(n/a)"))
                                                  for x in missing),
                                 contrast=CONTRAST if miss_c else "")
            sec = sec.replace("End your answer with ONE fenced JSON block (```json ... ```), nothing after it:",
                              "Entry format:")
            prompt = P_EXTRACT.format(agent=agent, diag=qa_text(Path(c["out"]) / info["detail"])[:6000], section=sec)
            cid = f"X_{t}_{SM._h(prompt)}"
            q = hk.ask(SM._stage(hk, "dbg_extract"), i, cid, prompt, est_out=900, max_tokens=4000, thinking=False)
            if dry:
                j = stub_extract(mrs, miss_c)
            else:
                if not q.get("ok") and not q.get("text"):
                    raise SystemExit(f"dbg_extract r{i}: Haiku call failed after 3 attempts for {t}; the relay "
                                     "retries this stage (debugger results are cached)")
                j = q.get("parsed") or {}
            for e in (j.get("entries") if isinstance(j, dict) else None) or []:
                if valid_entry(e, set(missing) | ({"contrast"} if miss_c else set())) and e["run_id"] not in good:
                    good[e["run_id"]] = e
                    src[e["run_id"]] = "extract"
            failed = [x for x in missing if x not in good] + (["contrast"] if miss_c and "contrast" not in good else [])
            cnt["fallback_failed"] += len(failed)
            flog.append({"task": t, "missing": missing, "contrast": miss_c, "failed": failed, "cid": cid})
        for x in need:
            e = good.get(x) or {"statement": ""}   # still invalid after the fallback: ok=False (never grouped)
            sid, st = make_statement(by_run[x], e, kind="run", i=i, graph=graph, shown=shown, edits=edits,
                                     diag={"file": info["detail"], "trace": tr[x], "src": src.get(x, "none")})
            have[sid] = st
        if need_c and "contrast" in good:
            sid, st = make_statement(t, good["contrast"], kind="contrast", i=i, graph=graph, shown=shown,
                                     edits=edits, rs_round=rs,
                                     diag={"file": info["detail"], "trace": "contrast", "src": src["contrast"]})
            have[sid] = st
    wj(p, have)
    n = cnt["traces_needed"] + cnt["contrast_from_block"] + cnt["contrast_fallback"]
    cnt["fallback_rate"] = round((cnt["fallback_traces"] + cnt["contrast_fallback"]) / n, 4) if n else 0.0
    wj(adir(c, i) / "entries.json", all_entries)
    wj(adir(c, i).parent / "ahe_statements.json", {**cnt, "fallback": flog})
    return cnt


# ------------------------------------------------------------------ proposer inputs
OVERVIEW_CHARS = 20000


def overview_text(c, i: int, cap: int = OVERVIEW_CHARS) -> str:
    """The round's overview.md as AHE writes it (heading dropped, as AHE's adb_overview), at most `cap` characters:
    over the cap, the "Summary (all pass)" block (task names) is cut first, then debug / timeout lines from the end
    (the order AHE sorts them in: most failures first); a note says what was cut. "" when there is none."""
    p = adir(c, i) / "overview.md"
    if not p.exists():
        return ""
    s = p.read_text(errors="replace")
    s = s.split("\n", 1)[1].strip() if "\n" in s else s.strip()
    if len(s) <= cap:
        return s
    k = s.find("### Summary (all pass)")
    e = s.find("Detail per task:")
    if k >= 0:
        s = s[:k] + "### Summary (all pass): task names omitted (prompt cap)\n\n" + (s[e:] if e > k else "")
    if len(s) <= cap:
        return s
    lines, out, n = s.splitlines(), [], 0
    for ln in lines:
        if n + len(ln) + 1 > cap - 80:
            break
        out.append(ln)
        n += len(ln) + 1
    return "\n".join(out) + f"\n(... {len(lines) - len(out)} more overview lines omitted: prompt cap)"



def class_excerpts(c, reg: dict, stmts: dict, gids: list, top: int = 4, per_top: int = 2) -> dict:
    """{gid: [excerpt, ...]}: 2 diagnoses for the first `top` classes, 1 for the others; member statements with a
    debugger pointer, failure > contrast > success, latest round first, one per task; each <= EXCERPT_CHARS."""
    out = {}
    order = {"fail": 0, "contrast": 1, "success": 2}
    for n, g in enumerate(gids):
        base = g.split("/")[0]
        ms = ((reg.get("classes") or {}).get(base) or {}).get("members") or []
        if "/" in g:
            ms = [s for s in ms if (stmts.get(s) or {}).get("anchor") == g.split("/", 1)[1]]
        cand = [stmts[s] for s in ms if s in stmts and (stmts[s].get("diag") or {}).get("file") and stmts[s].get("ok", True)]
        cand.sort(key=lambda st: (order.get(SM.kind_of(st), 3), -(st.get("round") or 0), st["sid"]))
        k = per_top if n < top else 1
        seen, ex = set(), []
        for st in cand:
            if st["task"] in seen:
                continue
            txt = re.sub(r"\s+", " ", qa_text(Path(c["out"]) / st["diag"]["file"]))
            if not txt:
                continue
            seen.add(st["task"])
            kind = SM.kind_of(st)
            ex.append(f"[{kind} run, round {st.get('round')}, {st['diag'].get('trace')}] "
                      + txt[:EXCERPT_CHARS] + ("…" if len(txt) > EXCERPT_CHARS else ""))
            if len(ex) >= k:
                break
        if ex:
            out[g] = ex
    return out

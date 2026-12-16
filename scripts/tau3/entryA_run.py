#!/usr/bin/env python3
"""Entry point A pilot (docs/entryA_proposer_pilot_prereg.md): run the tau3 loop's own evolve agent (AHE proposer,
Haiku 5.5, its prompts, tools and round-1 workspace unchanged) on one case query, offline. No executor, no GPU.

    .venv/bin/python scripts/tau3/entryA_run.py prepare D 1     # build /scratch/.../entryA_runs/D-s1 (no LLM)
    .venv/bin/python scripts/tau3/entryA_run.py propose D 1     # one proposer session (Haiku); separate process per run
    .venv/bin/python scripts/tau3/entryA_run.py all --jobs 3    # prepare + propose every planned run, in parallel processes
    .venv/bin/python scripts/tau3/entryA_run.py audit           # guard log + every tool call that names a path outside the run

Isolation: each run dir is outside the repo; the evolve agent's yaml gets the IsolationGuardMiddleware with patterns
that refuse any path in the repo, tau2-bench, the tau3 runs, other entryA runs, ~/.claude, the home tree and '../'.
The tau3 loop itself ran its evolve agent without a guard, so this is stricter than the loop.
"""
import argparse, concurrent.futures, json, os, re, shutil, subprocess, sys
from pathlib import Path
import yaml

ROOT = Path(__file__).resolve().parents[2]
LOOP = ROOT / "experiments/he-tau3-e2e-loop"
CFG = ROOT / "configs/experiments/he-tau3-e2e-loop.yaml"
RUNS = Path("/home/users/astar/cfar/yux/data/harness-evolve/entryA_runs")
CASES = ROOT / "experiments/entryA"
import os as _os
STAGE = _os.environ.get("ENTRYA_STAGE", "pilot")
if STAGE == "full1":   # docs/entryA_full_prereg.md stage 1 ("ok，跑吧"): cap $1.5
    PLAN = {"MD": 15, "MV": 3, "GD": 10, "GF": 10}
    CAP = 1.50
elif STAGE == "native":  # add-on native arm (user "ok"): cap $0.6
    PLAN = {"ND": 15}
    CAP = 0.60
elif STAGE == "dose":   # stage 2 dose ring (docs/entryA_stage2_prereg.md §3, user "ok"): ring cap $1.4
    PLAN = {"XN": 15, "RQ": 10}
    CAP = 1.40
elif STAGE == "late":   # late-round hypothesis (docs/entryA_lateround_prereg.md, user "可以"): cap $1.2
    PLAN = {"LM": 10, "LH": 10}
    CAP = 1.20
else:                  # pilot ("批准 $2.0 方案"): cap $2.5
    PLAN = {"D": 5, "F": 5, "V": 5}
    CAP = 2.50
CASE_OF = {"GD": "D", "GF": "F"}  # gold-revealing arms reuse the pilot's case files and queries


def run_dir(g, s):
    return RUNS / f"{g}-s{s}"


def guard_patterns(name):
    return [r"Harness-Evolve", r"tau2-bench", r"tau3-runs", r"\.claude", r"/home/users/<old_user>", r"(?:^|[\s'\"=])~/",
            r"\.\./", rf"entryA_runs/(?!{re.escape(name)}(?![\w-]))"]


def cmd_prepare(g, s):
    d = run_dir(g, s)
    if d.exists():
        shutil.rmtree(d)
    (d / "runs/iteration_001/input").mkdir(parents=True)
    subprocess.run(["cp", "-r", str(LOOP / "evolve_agent"), str(d / "evolve_agent")], check=True)
    y = yaml.safe_load(open(d / "evolve_agent/evolve_agent.yaml"))
    y.setdefault("middlewares", []).insert(0, {"import": "middleware.isolation_guard:IsolationGuardMiddleware",
                                               "params": {"blocked_log": str(d / "isolation_guard_blocked.jsonl"),
                                                          "extra_path_patterns": guard_patterns(d.name)}})
    yaml.safe_dump(y, open(d / "evolve_agent/evolve_agent.yaml", "w"), sort_keys=False, allow_unicode=True)
    # the loop's workspace repo as it was when round 1's proposer started
    subprocess.run(["git", "clone", "-q", "--no-hardlinks", str(LOOP / "workspace"), str(d / "workspace")], check=True)
    subprocess.run(["git", "checkout", "-q", "-B", "master", "iteration_1_before"], cwd=d / "workspace", check=True)
    for tag in subprocess.run(["git", "tag"], cwd=d / "workspace", capture_output=True, text=True).stdout.split():
        if tag != "iteration_1_before":
            subprocess.run(["git", "tag", "-d", tag], cwd=d / "workspace", capture_output=True)
    subprocess.run(["git", "remote", "remove", "origin"], cwd=d / "workspace", capture_output=True)
    subprocess.run(["rsync", "-a", "--exclude", ".git", str(d / "workspace") + "/", str(d / "runs/iteration_001/input/workspace") + "/"], check=True)
    if g in ("RQ", "LM", "LH"):  # the real loop's round-1 proposer input, verbatim (LM/LH: then late-round transform): its query, analysis files, trial dirs, history
        src = LOOP / "runs/iteration_001/input"
        subprocess.run(["cp", "-r", str(src / "analysis"), str(d / "runs/iteration_001/input/analysis")], check=True)
        subprocess.run(["rsync", "-a", "--exclude", "nexau_in_memory_tracer.json", "--exclude", "nexau.txt",
                        str(src / "benchmark") + "/", str(d / "runs/iteration_001/input/benchmark") + "/"], check=True)
        hist = (LOOP / "evolution_history.md").read_text().split("**Evolve Agent Output:**")[0].rstrip() + "\n"
        (d / "evolution_history.md").write_text(hist)
        (d / "query.md").write_text((CASES / "orig_query_it1.md").read_text())
        # the loop's detail files cite trace paths absolutely inside the repo; point them at the run-local copy (path only)
        absp = str(LOOP / "runs") + "/"
        for f in (d / "runs/iteration_001/input/analysis").rglob("*.md"):
            f.write_text(f.read_text().replace(absp, "runs/"))
        if g in ("LM", "LH"):
            sys.path.insert(0, str(ROOT / "scripts/tau3")); import entryA_late
            entryA_late.transform(d, g)
        print(f"[prepare] {d}"); return
    subprocess.run(["cp", "-r", str(CASES / "cases" / CASE_OF.get(g, g)), str(d / "cases")], check=True)
    (d / "evolution_history.md").write_text("# Harness Evolution History\n\n## Iteration 1\n- **Evaluation** (each task up to 2 rollouts)\n- pass@1=0.0%\n")
    (d / "query.md").write_text((CASES / f"query_{CASE_OF.get(g, g)}.md").read_text())
    print(f"[prepare] {d}")


def cmd_propose(g, s):
    sys.path.insert(0, str(ROOT))
    import evolve_ahe as ea
    d = run_dir(g, s)
    if (d / "done.json").exists():
        print(f"[propose] {d.name} already done"); return
    cfg = ea.load_config(str(CFG))
    query = (d / "query.md").read_text()
    it = d / "runs/iteration_001"
    wt = ea.setup_variant_workspace(d, 1, 0)
    result = ea.run_evolve_agent_on_variant(cfg, d, str(wt.relative_to(d)), 1, query, it / "input", it, 0)
    out = it / "evolve/variant_0"; out.mkdir(parents=True, exist_ok=True)
    (out / "evolve_summary.md").write_text(f"# Variant 0 — Evolve Agent Output\n\n{result}\n")
    for src in (wt / "change_manifest.json", d / "change_manifest.json"):
        if src.exists():
            shutil.copy2(src, out / "change_manifest.json"); break
    diff = subprocess.run(["diff", "-ruN", "-x", "__pycache__", "-x", ".git", "-x", "change_manifest.json",
                           str(it / "input/workspace"), str(wt)], capture_output=True, text=True)
    (out / "proposal.diff").write_text(diff.stdout)
    (d / "done.json").write_text(json.dumps({"diff_lines": len(diff.stdout.splitlines())}))
    print(f"[propose] {d.name} done, diff {len(diff.stdout.splitlines())} lines")


def cmd_all(jobs):
    todo = [(g, s) for g, n in PLAN.items() for s in range(1, n + 1)]
    for g, s in todo:
        if not run_dir(g, s).exists():
            cmd_prepare(g, s)

    def one(gs):
        g, s = gs; d = run_dir(g, s)
        if spent() + float(os.environ.get('ENTRYA_MARGIN', '0.20')) > CAP:  # margin under the cap (one session ~$0.02-0.06 measured)
            print(f"[all] budget stop before {d.name}: spent ${spent():.3f}", flush=True)
            return gs, "skipped_budget"
        env = dict(os.environ, HE_USAGE_LOG=str(d / "usage.jsonl"), HE_USAGE_STEP=f"entryA_{g}{s}")
        with open(d / "propose.log", "a") as f:
            return gs, subprocess.run([sys.executable, __file__, "propose", g, str(s)], cwd=ROOT, env=env, stdout=f, stderr=subprocess.STDOUT).returncode
    # interleave groups so a budget stop leaves the groups balanced
    order = [gs for k in range(1, max(PLAN.values()) + 1) for gs in [(g, k) for g in PLAN if k <= PLAN[g]]]
    with concurrent.futures.ThreadPoolExecutor(jobs) as ex:
        for gs, rc in ex.map(one, order):
            print("[all]", gs, "exit", rc, "| spent so far $%.3f" % spent(), flush=True)


def spent():
    tot = 0.0
    for f in [RUNS / f"{g}-s{k}" / "usage.jsonl" for g, n in PLAN.items() for k in range(1, n + 1)]:
        if not f.exists():
            continue
        for l in open(f):
            u = json.loads(l)
            prompt = sum(u.get(k, 0) or 0 for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"))
            m = 5.0 if prompt > 100_000 else 1.0
            tot += m * ((u.get("input_tokens") or 0) * 0.10 + (u.get("cache_creation_input_tokens") or 0) * 0.125
                        + (u.get("cache_read_input_tokens") or 0) * 0.01 + (u.get("output_tokens") or 0) * 0.50) / 1e6
    return tot


def cmd_audit():
    rep = {}
    for d in sorted(RUNS.glob("*-s*")):
        blocked = [json.loads(l) for l in open(d / "isolation_guard_blocked.jsonl")] if (d / "isolation_guard_blocked.jsonl").exists() else []
        outside = []
        tr = d / "runs/iteration_001/evolve/variant_0"
        for f in tr.glob("*trace*.json"):
            s = f.read_text(errors="ignore")
            for m in re.finditer(r"/scratch/users/<old_user>/[^\s\"']+|/home/users/<old_user>/[^\s\"']+", s):
                if not m.group(0).startswith(str(d)):
                    outside.append(m.group(0)[:160])
        rep[d.name] = {"blocked": len(blocked), "blocked_reasons": sorted({b.get("reason", "")[:80] for b in blocked}),
                       "paths_outside_run_in_trace": sorted(set(outside))[:20]}
    json.dump(rep, open(CASES / "audit.json", "w"), indent=1)
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("g", nargs="?"); ap.add_argument("s", nargs="?", type=int)
    ap.add_argument("--jobs", type=int, default=3)
    a = ap.parse_args()
    if a.cmd == "prepare": cmd_prepare(a.g, a.s)
    elif a.cmd == "propose": cmd_propose(a.g, a.s)
    elif a.cmd == "all": cmd_all(a.jobs)
    elif a.cmd == "prepall":  # prepare only, no LLM
        for g, n in PLAN.items():
            for k in range(1, n + 1):
                if not run_dir(g, k).exists():
                    cmd_prepare(g, k)
    elif a.cmd == "audit": cmd_audit()
    elif a.cmd == "spent": print("$%.4f" % spent())

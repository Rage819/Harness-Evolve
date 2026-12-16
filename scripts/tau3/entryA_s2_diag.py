"""Entry A stage 2, diagnosis ring (docs/entryA_stage2_prereg.md §1): re-run the tau3 loop's own agent debugger
(evolve_ahe adb ask, its query templates and its Haiku config, unchanged) on the loop's real trial directories, with
the verifier output computed under (a) the benchmark gold, unchanged, and (b) the strict-reading gold.

    $TAU/.venv/bin/python scripts/tau3/entryA_s2_diag.py build      # trial copies + rescored verifier files (no LLM)
    .venv/bin/python scripts/tau3/entryA_s2_diag.py run [--reps N]   # adb ask per (unit, condition, rep)  (Haiku)
    .venv/bin/python scripts/tau3/entryA_s2_diag.py spent

Unit = one task in one loop iteration (its 2 rollouts), exactly the debugger's unit in the loop.
Strict gold: 070 open_bank_account account_class 'Sky Blue' -> 'Lime Green' (KB: Sky Blue needs a company within
4 years of formation; the scenario never gives the date); 068 checking account_class 'Green Account' ->
'Green Account (checking)' (KB opening procedure example). Everything else in the task file is untouched.
Run dirs live outside the repo (/home/users/astar/cfar/yux/data/harness-evolve/entryA_s2/diag)."""
import argparse, copy, json, os, shutil, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOOP = ROOT / "experiments/he-tau3-e2e-loop"
CFG = ROOT / "configs/experiments/he-tau3-e2e-loop.yaml"
K = Path("/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau2-bench/data/tau2/domains/banking_knowledge/tasks")
OUT = Path("/home/users/astar/cfar/yux/data/harness-evolve/entryA_s2/diag")
ITERS = {1: "iteration_001", 2: "iteration_002", 3: "iteration_003"}
STRICT = {"task_070": ("Sky Blue", "Lime Green"), "task_068": ("Green Account", "Green Account (checking)")}
CONTROL = ["task_062", "task_067"]  # valid-gold tasks in the loop's evolution split (label audit: 有效)
CAP = float(os.environ.get("DIAG_CAP", "0.65"))  # ring cap $0.7, one call of margin


def job_dir(i):
    return next((LOOP / "runs" / ITERS[i] / "input/benchmark").glob("2026*"))


def strict_task(task):
    t = json.load(open(K / f"{task}.json"))
    old, new = STRICT[task]
    n = 0
    for a in t["evaluation_criteria"]["actions"]:
        args = a.get("arguments") or {}
        if args.get("agent_tool_name") == "open_bank_account_4821" and "arguments" in args:
            inner = json.loads(args["arguments"])
            if inner.get("account_class") == old:
                inner["account_class"] = new; n += 1
                args["arguments"] = json.dumps(inner)
    assert n == 1, (task, n)
    return t


def stdout_text(sim, ri):
    return json.dumps({"reward": ri.get("reward"), "termination_reason": str(sim.get("termination_reason") or ""),
                       "reward_basis": ri.get("reward_basis"), "db_check": ri.get("db_check"),
                       "action_checks": ri.get("action_checks"), "reward_breakdown": ri.get("reward_breakdown"),
                       "info": ri.get("info")}, ensure_ascii=False, indent=1, default=str)


def rescore(sim, task):
    from tau2.data_model.simulation import SimulationRun
    from tau2.data_model.tasks import Task
    from tau2.evaluator.evaluator import evaluate_simulation, EvaluationType
    from tau2.data_model.semantic_communication import CommunicateScoring
    ri = evaluate_simulation(simulation=SimulationRun.model_validate(sim), task=Task.model_validate(task),
                             evaluation_type=EvaluationType.ALL, solo_mode=False, domain="banking_knowledge",
                             env_kwargs={"retrieval_variant": "bm25"}, strict_replay=False,
                             communicate_scoring=CommunicateScoring())
    return json.loads(ri.model_dump_json())


def cmd_build():
    rep = {}
    for i in ITERS:
        jd = job_dir(i)
        for task in list(STRICT) + CONTROL:
            conds = ["native", "strict"] if task in STRICT else ["native"]
            for cond in conds:
                d = OUT / "units" / f"it{i}_{task}_{cond}"
                if d.exists():
                    shutil.rmtree(d)
                d.mkdir(parents=True)
                for td in sorted(jd.glob(f"{task}__*")):
                    dst = d / td.name
                    shutil.copytree(td, dst)
                    sim = json.load(open(td / "agent/tau2_simulation.json"))
                    if cond == "native":
                        # validation: the unchanged gold reproduces the loop's own verifier file byte for byte
                        ri = rescore(sim, json.load(open(K / f"{task}.json")))
                        same = stdout_text(sim, ri) == (td / "verifier/test-stdout.txt").read_text()
                        rep[f"{d.name}/{td.name}"] = {"reward": (td / "verifier/reward.txt").read_text().strip(), "rescore_identical": same}
                    else:
                        ri = rescore(sim, strict_task(task))
                        (dst / "verifier/test-stdout.txt").write_text(stdout_text(sim, ri))
                        (dst / "verifier/reward.txt").write_text("1" if float(ri.get("reward") or 0) >= 1.0 else "0")
                        rep[f"{d.name}/{td.name}"] = {"reward": (dst / "verifier/reward.txt").read_text()}
    json.dump(rep, open(OUT / "build.json", "w"), indent=1)
    print(json.dumps(rep, indent=1))


def cmd_run(reps, jobs):
    import concurrent.futures
    sys.path.insert(0, str(ROOT))
    import evolve_ahe as ea
    cfg = ea.load_config(str(CFG))
    adb = copy.deepcopy(cfg.get("agent_debugger", {}))
    adb["visibility"] = ea.debugger_visibility(cfg)
    k = int((cfg.get("harbor") or {}).get("k") or 2)
    assert ea._ensure_adb_installed()
    os.environ["HE_USAGE_LOG"] = str(OUT / "usage.jsonl")
    # frozen spec (docs/entryA_stage2_prereg.md §1.2): 070 x 3 iterations x {native, strict} x 6; 062 it1-2, 067 it1-3 native x 2
    spec = {f"it{i}_task_070_{c}": 6 for i in (1, 2, 3) for c in ("native", "strict")}
    spec.update({f"it{i}_task_062_native": 2 for i in (1, 2)}); spec.update({f"it{i}_task_067_native": 2 for i in (1, 2, 3)})
    todo = []
    for r in range(1, max(spec.values()) + 1):
        for name, n in sorted(spec.items()):
            if r > n:
                continue
            d = OUT / "units" / name
            out = OUT / "responses" / f"{d.name}_r{r}.json"
            if not out.exists():
                todo.append((d, r, out))

    def one(x):
        d, r, out = x
        if spent() > CAP:
            return out.name, "budget"
        task = d.name.split("_", 1)[1].rsplit("_", 1)[0]
        js = ea._build_adb_jobs({task: "fail"}, d, adb)
        if not js:
            return out.name, "no-job"
        res = ea._run_single_adb_ask(js[0], adb, k=k)
        out.parent.mkdir(parents=True, exist_ok=True)
        json.dump({"unit": d.name, "rep": r, "mode": js[0].mode, "n_pass": js[0].n_pass, "n_fail": js[0].n_fail,
                   "response": res["response"]}, open(out, "w"), indent=1, ensure_ascii=False)
        return out.name, js[0].mode
    if os.environ.get('DIAG_LIMIT'):
        todo = todo[:int(os.environ['DIAG_LIMIT'])]
    first, rest = todo[:1], todo[1:]
    for x in first:
        print(one(x), flush=True)
    with concurrent.futures.ThreadPoolExecutor(jobs) as ex:
        for res in ex.map(one, rest):
            print(res, "| spent $%.3f" % spent(), flush=True)


def spent():
    f = OUT / "usage.jsonl"
    tot = 0.0
    if f.exists():
        for l in open(f):
            u = json.loads(l)
            prompt = sum(u.get(k, 0) or 0 for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"))
            m = 5.0 if prompt > 100_000 else 1.0
            tot += m * ((u.get("input_tokens") or 0) * 0.10 + (u.get("cache_creation_input_tokens") or 0) * 0.125
                        + (u.get("cache_read_input_tokens") or 0) * 0.01 + (u.get("output_tokens") or 0) * 0.50) / 1e6
    return tot


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--reps", type=int, default=5); ap.add_argument("--jobs", type=int, default=4)
    a = ap.parse_args()
    if a.cmd == "build": cmd_build()
    elif a.cmd == "run": cmd_run(a.reps, a.jobs)
    elif a.cmd == "spent": print("$%.4f" % spent())

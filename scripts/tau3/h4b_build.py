"""H4b branch tasks (docs/tau3_H4_prereg_draft.md v2, section 2). No LLM calls. tau2 venv.
States (h0 pool: E1v2-h0-diag, tau3-AHE iteration 1, h0-evo-s301, DQ2-1 when present):
  S_ob = the state right before the first EXECUTING open_bank_account_4821 call of each run (all of them; failed / success
         by the run's reward, E1v2 with the forkfix override);
  S_w  = the state right before the first write call of runs that never call open_bank_account_4821 and whose task gold
         has no open_bank; task-stratified round robin, seed 20261121, 20 F + 60 S (SU revision 11-20).
Cut rule (as oracle_build): if the native prefix is not representable (cut inside a parallel batch), move the cut back
(at most 12 messages). States whose prefix exceeds 650k characters are dropped (context).
Arms: T, C (agents/tau3_H4b/*), A0 (seed). One branch per state per arm (k = 1).
    python h4b_build.py [--dry]   -> experiments/tau3-H4/b/{states.json, bt_<arm>.json, seeds_<arm>.json}"""
import argparse, glob, json, random, sys
from collections import defaultdict
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import native_seed as N  # noqa: E402
import v2_runtime as R  # noqa: E402
HE = HERE.parents[1]
RUNS = Path("/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau3-runs")
POOL = [RUNS / "E1v2-h0-diag/2026-11-12__23-01-46"] + \
    [Path(p) for p in glob.glob(str(HE / "experiments/he-tau3-e2e-loop/runs/iteration_001/input/benchmark/*"))] + \
    [Path(p) for p in glob.glob(str(RUNS / "h0-evo-s301/*"))] + [Path(p) for p in glob.glob(str(RUNS / "dq21-pool-s302-tp4/*"))]
KB = Path("/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau2-bench/data/tau2/domains/banking_knowledge")
OUT = HE / "experiments/tau3-H4/b"
OB = "open_bank_account_4821"
MAX_CHARS = 700_000   # ~200k tokens of native prefix; + 16k output < 262k


def runs():
    ov = json.load(open(HE / "experiments/tau3-forkfix/E1v2-h0-orig_override.json"))
    for root in POOL:
        for d in sorted(root.glob("task_*")):
            f = d / "agent/tau2_simulation.json"
            if not f.exists() or not (d / "agent/nexau_in_memory_tracer.json").exists():
                continue
            s = json.load(open(f)); s = s["simulations"][0] if "simulations" in s else s
            rew = (s.get("reward_info") or {}).get("reward") or 0
            ok = bool(ov[d.name]) if (root.name.startswith("2026-11-12") and isinstance(ov.get(d.name), (bool, int, float))) else rew >= 1
            yield d, s, ok


def first_call(msgs, pred):
    for i, m in enumerate(msgs):
        if m.get("role") != "assistant":
            continue
        for tc in m.get("tool_calls") or []:
            if tc.get("requestor", "assistant") == "assistant" and pred(tc["name"], tc.get("arguments") or {}):
                return i
    return None


def is_ob(n, a):
    return n == "call_discoverable_agent_tool" and R.inner_tool(n, a) == OB


def any_ob(msgs):
    return first_call(msgs, lambda n, a: R.inner_tool(n, a) == OB) is not None


def cut(d, msgs, i):
    reqs = N.requests(d)
    n = i
    nat = N.native_prefix(reqs, msgs, n)
    while nat is None and n > 0 and msgs[n - 1].get("role") in ("assistant", "tool") and i - n < 12:
        n -= 1
        nat = N.native_prefix(reqs, msgs, n)
    return n, nat


def main(a):
    tasks = {t["id"]: t for t in json.load(open(KB / "tasks.json"))}
    gold_ob = {tid for tid, t in tasks.items() if OB in json.dumps((t.get("evaluation_criteria") or {}).get("actions"))}
    test = set(json.load(open(HE / "experiments/tau3-split/split.json"))["test"])
    S_ob, cand_w = [], []
    skipped = defaultdict(int)
    for d, s, ok in runs():
        if s["task_id"] in test:
            skipped["test_task"] += 1; continue
        msgs = s["messages"]
        i = first_call(msgs, is_ob)
        if i is not None:
            S_ob.append((d, s, ok, i))
        elif s["task_id"] not in gold_ob and not any_ob(msgs):
            j = first_call(msgs, lambda n, a_: R.is_write(n, a_))
            if j is not None:
                cand_w.append((d, s, ok, j))
    # S_w: task-stratified round robin per group
    rng = random.Random(20261121)
    def strat(items, n):
        by = defaultdict(list)
        for x in items:
            by[x[1]["task_id"]].append(x)
        keys = sorted(by); rng.shuffle(keys)
        for k in keys:
            rng.shuffle(by[k])
        out = []
        while len(out) < n and any(by.values()):
            for k in keys:
                if by[k] and len(out) < n:
                    out.append(by[k].pop())
        return out
    W_F = strat([x for x in cand_w if not x[2]], 45)   # oversample, replaced if not representable
    W_S = strat([x for x in cand_w if x[2]], 80)
    states, bt, seeds = [], defaultdict(list), defaultdict(dict)   # bt/seeds keyed by state set ("ob", "w")
    def add(group, x, quota=None, counter=None):
        d, s, ok, i = x
        n, nat = cut(d, s["messages"], i)
        hist = [{k: v for k, v in m.items() if k not in ("turn_idx", "timestamp")} for m in s["messages"][:n]]
        if nat is None:
            skipped[f"{group}_not_representable"] += 1; return False
        if len(json.dumps(nat, ensure_ascii=False)) > MAX_CHARS:   # what the executor actually sees
            skipped[f"{group}_too_long"] += 1; return False
        sid = f"{d.name}__{group}"
        states.append({"state": sid, "set": group, "task": s["task_id"], "ok": ok, "run": str(d), "cut": n,
                       "moved": i - n, "prefix_chars": len(json.dumps(hist)), "native_chars": len(json.dumps(nat, ensure_ascii=False))})
        if a.dry:
            return True
        from tau2.data_model.tasks import Task
        t = json.loads(json.dumps(tasks[s["task_id"]]))
        t["id"] = f"{sid}__k0"
        t["initial_state"] = dict(t.get("initial_state") or {}, message_history=hist)
        Task.model_validate(t)
        key = "ob" if group == "ob" else "w"
        bt[key].append(t)
        seeds[key][t["id"]] = {"native": nat, "ends_with_tool": bool(hist) and hist[-1]["role"] == "tool"}
        return True
    for x in S_ob:
        add("ob", x)
    for grp, pool, n in (("wF", W_F, 20), ("wS", W_S, 60)):   # SU revision 11-20: S_w = 20 F + 60 S
        k = 0
        for x in pool:
            if k >= n:
                break
            k += add(grp, x)
    OUT.mkdir(parents=True, exist_ok=True)
    summ = {"pool_dirs": [str(p) for p in POOL], "n": {g: [sum(1 for s in states if s["set"] == g and not s["ok"]),
                                                          sum(1 for s in states if s["set"] == g and s["ok"])] for g in ("ob", "wF", "wS")},
            "cand_w": [sum(1 for x in cand_w if not x[2]), sum(1 for x in cand_w if x[2])], "skipped": dict(skipped),
            "S_ob_tasks": sorted({s["task"] for s in states if s["set"] == "ob"})}
    (OUT / ("states_dry.json" if a.dry else "states.json")).write_text(json.dumps({"summary": summ, "states": states}, indent=1))
    if not a.dry:
        # per job and arm (SU revision 11-20): DQ2-2 = A0, E+ (Ep), E0, E- (Em) on S_ob; H4b = T on S_ob, C on S_ob + S_w,
        # A0 on S_w (H4b reuses DQ2-2's A0 on S_ob)
        JOBS = {"dq22": {"A0": ["ob"], "Ep": ["ob"], "E0": ["ob"], "Em": ["ob"]},
                "h4b": {"T": ["ob"], "C": ["ob", "w"], "A0": ["w"]}}
        for job, arms in JOBS.items():
            for arm, keys in arms.items():
                ts = [t for k in keys for t in bt[k]]
                ts.sort(key=lambda t: len(json.dumps(t["initial_state"]["message_history"])))
                sd = {k2: v for k in keys for k2, v in seeds[k].items()}
                (OUT / f"{job}_{arm}.json").write_text(json.dumps(ts, ensure_ascii=False))
                (OUT / f"{job}_seeds_{arm}.json").write_text(json.dumps(sd, ensure_ascii=False))
                summ.setdefault("files", {})[f"{job}_{arm}"] = len(ts)
    print(json.dumps(summ, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--dry", action="store_true")
    main(ap.parse_args())

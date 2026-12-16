"""Whitespace / formatting sensitivity of tau2 action checks (plan request 11-21). CPU, $0.
For every h0 run of the 9 ACTION-scored tasks: for each gold action, is there a trajectory call with the same name and
semantically equal compared arguments (nested JSON 'arguments' strings parsed; numbers compared as floats)?
    python3 scripts/tau3/ws_scoring_check.py -> experiments/tau3-v2/ws_scoring_check.json"""
import glob, json
from collections import Counter
from pathlib import Path
HE = Path(__file__).resolve().parents[2]
K = Path("/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau2-bench/data/tau2/domains/banking_knowledge/tasks")
POOLS = {"E1v2": "/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau3-runs/E1v2-h0-diag/2026-11-12__23-01-46",
         "it1": str(HE / "experiments/he-tau3-e2e-loop/runs/iteration_001/input/benchmark/2026-11-20__13-02-09"),
         "s301": "/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau3-runs/h0-evo-s301/2026-11-20__14-13-44"}


def norm(v):
    if isinstance(v, str):
        s = v.strip()
        if s[:1] in "{[":
            try:
                return norm(json.loads(s, parse_float=float, parse_int=float))
            except Exception:
                return v
        return v
    if isinstance(v, bool) or v is None:
        return v
    if isinstance(v, (int, float)):
        return float(v)
    if isinstance(v, dict):
        return {k: norm(x) for k, x in v.items()}
    if isinstance(v, list):
        return [norm(x) for x in v]
    return v


def sem_match(gold, call):
    if gold["name"] != call["name"]:
        return False
    keys = gold.get("compare_args")
    ca = call.get("arguments") or {}
    keys = list(ca.keys()) if keys is None else keys
    if not keys:
        return True
    return norm({k: ca.get(k) for k in keys if k in ca}) == norm({k: (gold.get("arguments") or {}).get(k) for k in keys if k in ca})


def main():
    out = {}
    for f in sorted(K.glob("task_*.json")):
        t = json.load(open(f))
        if "ACTION" not in (t["evaluation_criteria"].get("reward_basis") or []):
            continue
        gold = t["evaluation_criteria"]["actions"]
        rows = []
        for pool, root in POOLS.items():
            for d in sorted(glob.glob(f"{root}/{t['id']}__*")):
                p = Path(d) / "agent/tau2_simulation.json"
                if not p.exists():
                    continue
                s = json.load(open(p)); s = s["simulations"][0] if "simulations" in s else s
                if not s.get("messages"):
                    continue
                calls = [c for m in s["messages"] for c in (m.get("tool_calls") or [])]
                ri = s.get("reward_info") or {}
                am = {c["action"]["action_id"]: c["action_match"] for c in (ri.get("action_checks") or [])}
                sem = {g["action_id"]: any(sem_match(g, c) for c in calls) for g in gold}
                strict_false = [a for a, v in am.items() if not v]
                ws_only = [a for a in strict_false if sem.get(a)]
                rows.append({"pool": pool, "run": Path(d).name, "reward": ri.get("reward"), "n_gold": len(gold),
                             "strict_false": len(strict_false), "ws_only_false": len(ws_only),
                             "all_gold_semantic": all(sem.values()), "ws_examples": ws_only[:3]})
        out[t["id"]] = rows
    summ = {}
    for t, rows in out.items():
        fails = [r for r in rows if not r["reward"]]
        summ[t] = {"runs": len(rows), "fails": len(fails), "fails_all_gold_semantic": sum(r["all_gold_semantic"] for r in fails),
                   "strict_false": sum(r["strict_false"] for r in rows), "ws_only_false": sum(r["ws_only_false"] for r in rows),
                   "passes_with_ws_false": sum(1 for r in rows if r["reward"] and r["ws_only_false"])}
    json.dump({"summary": summ, "rows": out}, open(HE / "experiments/tau3-v2/ws_scoring_check.json", "w"), indent=1)
    for t, v in summ.items():
        print(t, v)
    tot = Counter()
    for v in summ.values():
        tot.update(v)
    print("TOTAL", dict(tot))


if __name__ == "__main__":
    main()

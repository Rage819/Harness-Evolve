"""A2 bridge analysis (docs/tau3_A2_bridge_prereg.md):  python bridge_analyze.py [--runs A2bridge]"""
import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import candidate_score as C  # noqa: E402
import forkfix as FF  # noqa: E402

P, W, AF = C.P, C.W, C.AF
RUNS = Path("/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau3-runs")
OUT = W.HE / "experiments/tau3-A2bridge"
ARMS = ("D", "M26", "O6")
PW = 0.2609  # natural share of a0-wrong first writes (A stage 1)


def sims(names, a):
    """Completed simulations of arm a over several runs (main job + top-ups), read from the incrementally written
    tau2/results.json (a walltime-killed job never exports the per-task dirs). First occurrence of a task id wins."""
    seen = set()
    for name in names:
        for p in sorted(glob.glob(str(RUNS / f"{name}-{a}/*/tau2/results.json"))):
            for s in json.load(open(p)).get("simulations", []):
                if s["task_id"] not in seen:
                    seen.add(s["task_id"])
                    yield FF.apply(s, f"{name}-{a}")


def load(names):
    meta = {m["branch_id"]: m for m in json.load(open(OUT / "meta.json"))}
    for m in meta.values():
        m["orig_ok"] = FF.orig_ok("__".join(m["branch_id"].split("__")[:2]), m["orig_ok"])
    X = {json.loads(l)["id"]: json.loads(l) for l in open(W.HE / "experiments/tau3-writeprobe/states.jsonl")}
    rows = []
    for a in ARMS:
        for s in sims(names, a):
            m = meta.get(s["task_id"])
            if m is None:
                continue
            ri = s.get("reward_info") or {}
            msgs = s["messages"]
            k = next((i for i, x in enumerate(msgs) if x.get("execution_status") == "rejected"), None)
            executed = []
            for i, x in enumerate(msgs):
                if x.get("role") == "assistant":
                    for c in AF._calls(x):
                        if not (k is not None and c.get("id") == m["a0_call_id"]):
                            executed.append(c)
            reward = (ri.get("reward") or 0) >= 1.0
            # corrected success: a gold action matched only by the rejected a0 does not count
            ok = reward
            if reward and not m["a0_wrong"]:
                g = [gg for gg in m["gold"] if AF.matches_gold(m["a0"], [gg])]
                if g and not any(AF.matches_gold(c, g) for c in executed):
                    ok = False
            # first response after the gate (online analogue of the offline single-step sample)
            first = None
            if k is not None:
                nx = next((x for x in msgs[k + 1:] if x.get("role") == "assistant"), None)
                if nx is not None:
                    calls = [{"name": c["name"], "arguments": c.get("arguments") or {}} for c in AF._calls(nx)]
                    first = P.classify(X[m["state"]], calls, P.same_loose)
            rows.append({"arm": a, "bid": m["branch_id"], "a0_wrong": m["a0_wrong"], "orig_ok": m["orig_ok"],
                         "ok": ok, "reward": reward, "first": first, "offline": m["offline"].get(a)})
    return rows


def boot(vals_by_state, B=5000, seed=0):
    keys = sorted(vals_by_state)
    v = np.array([vals_by_state[k] for k in keys], dtype=float)
    rng = np.random.default_rng(seed)
    bs = v[rng.integers(0, len(v), (B, len(v)))].mean(1)
    return [round(v.mean() * 100, 1), round(np.percentile(bs, 2.5) * 100, 1), round(np.percentile(bs, 97.5) * 100, 1)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["A2bridge", "A2bridge-g0", "A2bridge-g1", "A2bridge-g2", "A2bridge-g3", "A2bridge-m1", "A2bridge-r2"])
    a = ap.parse_args()
    rows = load(a.runs)
    res = {"n_rollouts": len(rows)}
    wr = [r for r in rows if r["a0_wrong"]]
    rt = [r for r in rows if not r["a0_wrong"]]
    # B1: offline "not always wrong" vs "always wrong" (pooled arms, wrong states); bootstrap over rollouts by state
    g1 = [r for r in wr if r["offline"] and r["offline"]["wrong"] < 1]
    g0 = [r for r in wr if r["offline"] and r["offline"]["wrong"] >= 1]
    rng = np.random.default_rng(1)
    s1 = np.array([r["ok"] for r in g1], float)
    s0 = np.array([r["ok"] for r in g0], float)
    bs = [s1[rng.integers(0, len(s1), len(s1))].mean() - s0[rng.integers(0, len(s0), len(s0))].mean() for _ in range(5000)]
    res["B1"] = {"n_notwrong": len(g1), "succ_notwrong": round(s1.mean() * 100, 1), "n_alwayswrong": len(g0),
                 "succ_alwayswrong": round(s0.mean() * 100, 1),
                 "diff_pp": [round((s1.mean() - s0.mean()) * 100, 1), round(np.percentile(bs, 2.5) * 100, 1),
                             round(np.percentile(bs, 97.5) * 100, 1)]}
    # online first response vs offline prediction (same state, same arm)
    agree = [(r["first"][1] if r["first"] else None, r["offline"]["wrong"]) for r in wr if r["offline"] and r["first"]]
    res["first_response_wrong_rate_online_vs_offline"] = {
        "online": round(float(np.mean([x for x, _ in agree])) * 100, 1),
        "offline": round(float(np.mean([y for _, y in agree])) * 100, 1), "n": len(agree)}
    # ok given the online first response
    res["ok_by_online_first"] = {}
    for kind in ("repeat", "other_write", "defer"):
        z = [r["ok"] for r in wr if r["first"] and r["first"][0] == kind]
        res["ok_by_online_first"][kind] = [len(z), round(float(np.mean(z)) * 100, 1) if z else None]
    # B2/B3/B4 per arm (paired with the original continuation)
    res["arms"] = {}
    for arm in ARMS:
        w = {r["bid"]: r["ok"] - r["orig_ok"] for r in wr if r["arm"] == arm}
        t = {r["bid"]: r["ok"] - r["orig_ok"] for r in rt if r["arm"] == arm}
        ws = [r["ok"] for r in wr if r["arm"] == arm]
        ts = [r["ok"] for r in rt if r["arm"] == arm]
        bw, bt = boot(w), boot(t, seed=2)
        res["arms"][arm] = {"wrong_states": {"n": len(ws), "succ": round(float(np.mean(ws)) * 100, 1) if ws else None,
                                             "minus_orig_pp": bw},
                            "right_states": {"n": len(ts), "succ_corrected": round(float(np.mean(ts)) * 100, 1) if ts else None,
                                             "reward_raw": round(float(np.mean([r["reward"] for r in rt if r["arm"] == arm])) * 100, 1) if ts else None,
                                             "minus_orig_pp": bt},
                            "online_equiv_pp": round(PW * bw[0] + (1 - PW) * bt[0], 2)}
    res["orig"] = {"wrong_states_ok": round(float(np.mean([r["orig_ok"] for r in wr if r["arm"] == "D"])) * 100, 1),
                   "right_states_ok": round(float(np.mean([r["orig_ok"] for r in rt if r["arm"] == "D"])) * 100, 1)}
    (OUT / "analysis.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

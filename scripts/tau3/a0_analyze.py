"""A2 bridge A0 control (docs/tau3_A2_bridge_prereg.md, A0 decision rule 2026-11-19 02:30):
does branching itself change the outcome, and the A2 results recomputed with A0 as the right-state baseline.
  python a0_analyze.py"""
import glob
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import bridge_analyze as B  # noqa: E402
import seq_stop_sim as S  # noqa: E402
import forkfix as FF  # noqa: E402

RUNS = Path("/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau3-runs")
OUT = HERE.parents[1] / "experiments/tau3-A2bridge"


def boot(x, rng, R=5000):
    x = np.asarray(x, float)
    bs = [x[rng.integers(0, len(x), len(x))].mean() for _ in range(R)]
    return [round(100 * float(np.percentile(bs, 2.5)), 1), round(100 * float(np.percentile(bs, 97.5)), 1)]


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="A2bridge-A0-A0", help="A0 run name (nsfix-A0 = native rebuild)")
    ap.add_argument("--out", default="A0_analysis.json")
    ap.add_argument("--no-arms", action="store_true", help="only the fork effect (arms used the old rebuild)")
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    meta = {m["branch_id"]: m for m in json.load(open(OUT / "meta.json"))}
    for m in meta.values():
        m["orig_ok"] = FF.orig_ok("__".join(m["branch_id"].split("__")[:2]), m["orig_ok"])
    a0 = defaultdict(list)
    seen = set()
    for p in glob.glob(str(RUNS / args.run / "*/tau2/results.json")):
        for s in json.load(open(p))["simulations"]:
            if s["task_id"] in seen:
                continue
            seen.add(s["task_id"])
            FF.apply(s, args.run)
            a0[s["task_id"].rsplit("__", 1)[0]].append(float((s.get("reward_info") or {}).get("reward") or 0) >= 1.0)
    states = sorted(b for b in a0 if not meta[b]["a0_wrong"])
    A0m = {b: float(np.mean(a0[b])) for b in states}
    orig = {b: float(meta[b]["orig_ok"]) for b in states}
    d_fork = [A0m[b] - orig[b] for b in states]
    pt = 100 * float(np.mean(d_fork))
    ci = boot(d_fork, rng)
    verdict = ("分叉改变结局" if (ci[0] > 0 or ci[1] < 0) else
               ("分叉不改变结局" if abs(pt) <= 10 else "不确定（功效不足）"))
    res = {"n_states": len(states), "n_rollouts": sum(len(a0[b]) for b in states),
           "A0_success": round(100 * float(np.mean([A0m[b] for b in states])), 1),
           "orig_success": round(100 * float(np.mean([orig[b] for b in states])), 1),
           "fork_effect_pp": round(pt, 1), "fork_effect_ci": ci, "verdict": verdict}
    if args.no_arms:
        (OUT / args.out).write_text(json.dumps(res, indent=1, ensure_ascii=False))
        print(json.dumps(res, indent=1, ensure_ascii=False))
        return
    # A2 arms recomputed with A0 as the right-state baseline (wrong states keep the original as baseline)
    rows = B.load(["A2bridge", "A2bridge-g0", "A2bridge-g1", "A2bridge-g2", "A2bridge-g3", "A2bridge-m1", "A2bridge-r2"])
    res["arms"] = {}
    for a in ("D", "M26", "O6"):
        rr = [r for r in rows if r["arm"] == a and (r["a0_wrong"] or r["bid"] in A0m)]
        right = [r for r in rr if not r["a0_wrong"]]
        d_r_orig = [float(r["ok"]) - float(r["orig_ok"]) for r in right]
        d_r_a0 = [float(r["ok"]) - A0m[r["bid"]] for r in right]
        d_w = [float(r["ok"]) - float(r["orig_ok"]) for r in rr if r["a0_wrong"]]
        oe = lambda dr: 100 * (S.PW * np.mean(d_w) + (1 - S.PW) * np.mean(dr))  # noqa: E731
        d = np.array([float(r["ok"]) - (A0m[r["bid"]] if not r["a0_wrong"] else float(r["orig_ok"])) for r in rr])
        w = np.array([bool(r["a0_wrong"]) for r in rr])
        e, se = S.est(d, w)
        res["arms"][a] = {
            "right_vs_orig_pp": [round(100 * float(np.mean(d_r_orig)), 1)] + boot(d_r_orig, rng),
            "right_vs_A0_pp": [round(100 * float(np.mean(d_r_a0)), 1)] + boot(d_r_a0, rng),
            "online_equiv_orig_pp": round(float(oe(d_r_orig)), 1),
            "online_equiv_A0_pp": round(float(oe(d_r_a0)), 1),
            "online_equiv_A0_upper_pp": round(100 * (e + S.Z * se), 1),
            "seq_A0": S.run(d, w, rng)}
    (OUT / args.out).write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()

"""Positive-control analysis (docs/tau3_positive_control_prereg.md): two-layer net effect + fork-equivalence accumulation.

  python pc_analyze.py [--name pc]    (tau2 venv; after fork_rescore.py on every arm run)
  -> experiments/tau3-pc/analysis.json

Runs: <name>-P1E, <name>-P1A, <name>-P5E, <name>-P5A (E arm = edit workspace, A arm = A0 seed workspace).
Rewards via forkfix (offline deterministic replay). Per state: E and A0 success rates over k branches.
  Δ_F = mean over failed states of (E − A0);  Δ_S = mean over successful states of (E − A0)
  net = r_F × Δ_F + r_S × Δ_S   (r from the prereg: P1 20/140, 4/140; P5 51/140, 23/140)
CI: two-level bootstrap (tasks, then states within task), 5000 draws. Also: share of E branches where the rule fired
(from nexau.txt [tau3-v2] events), and the A0-vs-original fork effect per state type (accumulation, report only).
"""
import argparse
import glob
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import forkfix as FF  # noqa: E402

HE = HERE.parents[1]
RUNS = Path("/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau3-runs")
PC = HE / "experiments/tau3-pc"
R_RATES = {"P1": (20 / 140, 4 / 140), "P5": (51 / 140, 23 / 140)}


def sims(run):
    seen = {}
    for p in sorted(glob.glob(str(RUNS / run / "*/tau2/results.json"))):
        for s in json.load(open(p)).get("simulations", []):
            seen.setdefault(s["task_id"], FF.apply(s, run))
    return seen


def fired(run, tid):
    n = 0
    for d in glob.glob(str(RUNS / run / f"*/{tid}__*/agent/nexau.txt")):
        for line in open(d, errors="ignore"):
            if "[tau3-v2] " in line and ('"on": "before_tool_call"' in line or '"on": "after_tool_result"' in line):
                n += 1
    return n


def main(a):
    rng = np.random.default_rng(20261119)
    ts = json.load(open(PC / "trigger_states.json"))
    res = {}
    acc = {}
    for cand, key in (("P1", "P1"), ("P5", "P5_sample")):
        E, A = sims(f"{a.name}-{cand}E"), sims(f"{a.name}-{cand}A")
        if not E or not A:
            res[cand] = {"missing_runs": True}
            continue
        st_rows = []
        for st in ts[key]:
            ids = [f"{st['traj']}__{cand}__k{j}" for j in range(a.k)]
            e = [float((E[i].get("reward_info") or {}).get("reward") or 0) >= 1 for i in ids if i in E]
            z = [float((A[i].get("reward_info") or {}).get("reward") or 0) >= 1 for i in ids if i in A]
            if not e or not z:
                continue
            fe = [fired(f"{a.name}-{cand}E", i) > 0 for i in ids if i in E]
            st_rows.append({"traj": st["traj"], "task": st["task"], "orig_ok": st["ok"], "E": float(np.mean(e)),
                            "A0": float(np.mean(z)), "nE": len(e), "nA": len(z), "fired_share": float(np.mean(fe))})
        rF, rS = R_RATES[cand]
        F = [r for r in st_rows if not r["orig_ok"]]
        S = [r for r in st_rows if r["orig_ok"]]
        dF = float(np.mean([r["E"] - r["A0"] for r in F])) if F else 0.0
        dS = float(np.mean([r["E"] - r["A0"] for r in S])) if S else 0.0
        net = rF * dF + rS * dS
        # bootstrap: tasks then states; each state contributes its (E − A0) to F or S
        groups = defaultdict(list)
        for r in st_rows:
            groups[r["task"]].append((r["E"] - r["A0"], r["orig_ok"]))

        def stat_net(vals):
            f = [d for d, ok in vals if not ok]
            s = [d for d, ok in vals if ok]
            return rF * (np.mean(f) if f else 0.0) + rS * (np.mean(s) if s else 0.0)

        def stat_f(vals):
            f = [d for d, ok in vals if not ok]
            return np.mean(f) if f else 0.0

        def stat_s(vals):
            s = [d for d, ok in vals if ok]
            return np.mean(s) if s else 0.0
        gb = {t: [tuple(x) for x in v] for t, v in groups.items()}
        tasks = sorted(gb)
        B = 5000
        nets, fs, ss = [], [], []
        for _ in range(B):
            vals = []
            for t in rng.choice(tasks, len(tasks)):
                g = gb[t]
                vals.extend(g[i] for i in rng.integers(0, len(g), len(g)))
            nets.append(stat_net(vals))
            fs.append(stat_f(vals))
            ss.append(stat_s(vals))
        lv = a.level / 100

        def pct(x, level=None):
            q = (1 - (level or lv)) / 2 * 100
            return [round(float(np.percentile(x, q)) * 100, 1), round(float(np.percentile(x, 100 - q)) * 100, 1)]
        res[cand] = {"n_states": len(st_rows), "n_failed_states": len(F), "n_success_states": len(S),
                     "ci_level": a.level, "delta_F_pp": round(100 * dF, 1), "delta_F_ci": pct(fs),
                     "delta_F_ci90_futility": pct(fs, 0.90),
                     "delta_S_pp": round(100 * dS, 1), "delta_S_ci": pct(ss),
                     "net_pp": round(100 * net, 2), "net_ci": pct(nets), "positive_control": pct(nets)[0] > 0,
                     "futility_stop": pct(fs, 0.90)[1] < 20.0,
                     "E_fired_share": round(float(np.mean([r["fired_share"] for r in st_rows])), 3),
                     "E_success": round(100 * float(np.mean([r["E"] for r in st_rows])), 1),
                     "A0_success": round(100 * float(np.mean([r["A0"] for r in st_rows])), 1), "states": st_rows}
        acc[cand] = [r["A0"] - float(r["orig_ok"]) for r in st_rows]
    # fork-equivalence accumulation (report only), by state type
    m = json.load(open(HE / "experiments/tau3-A2bridge/A0_native_merged.json"))
    by = defaultdict(list)
    for r in m["rows"]:
        by[r["state"]].append(r["ok"])
    meta = {x["branch_id"]: x for x in json.load(open(HE / "experiments/tau3-A2bridge/meta.json"))}
    acc["right_write"] = [float(np.mean(v)) - float(FF.orig_ok("__".join(s.split("__")[:2]), meta[s]["orig_ok"]))
                          for s, v in by.items()]

    def bs(x):
        x = np.asarray(x, float)
        b = x[rng.integers(0, len(x), (5000, len(x)))].mean(1)
        return [round(100 * float(x.mean()), 1), round(100 * float(np.percentile(b, 2.5)), 1),
                round(100 * float(np.percentile(b, 97.5)), 1), len(x)]
    res["fork_equivalence"] = {k: bs(v) for k, v in acc.items() if v}
    allv = [x for v in acc.values() for x in v]
    if allv:
        res["fork_equivalence"]["pooled"] = bs(allv)
    (PC / "analysis.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps({k: ({kk: vv for kk, vv in v.items() if kk != "states"} if isinstance(v, dict) else v)
                      for k, v in res.items()}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="pc")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--level", type=float, default=95.2, help="CI level for net (interim 99.5, final 95.2)")
    main(ap.parse_args())

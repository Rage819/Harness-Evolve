"""DQ-0 (docs/tau3_DQ_prereg_draft.md): acceptors under an exact null, from existing data only ($0).

  A_AHE / A_stat: E1v2-h0 (35 tasks x 4): per task, 2 random runs = "candidate", the other 2 = "H0".
  A_ours: existing A0 branches at fork states (k = 2): k0 = "E arm", k1 = "A0 arm" (random swap per state).
    nsfix A0 merged (36 right-write states) and pcb1-P1A (24 P1 states); r_F, r_S = group sizes / 140.
    Decision: net = r_F*mean_F(d) + r_S*mean_S(d); accept iff net - 1.96*SE > 0, SE by task-clustered
    bootstrap (inner 400). Outer: 1000 pseudo-pools (tasks resampled, states within, random swaps).
    $TAU/.venv/bin/python scripts/tau3/dq0_null.py   -> experiments/tau3-DQ/dq0_null.json
"""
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
OUT = HE / "experiments/tau3-DQ"
rng = np.random.default_rng(20261120)


def pcb1_A0():
    by = defaultdict(dict)
    for p in glob.glob(str(RUNS / "pcb1-P1A/*/tau2/results.json")):
        for s in json.load(open(p))["simulations"]:
            s = FF.apply(s, "pcb1-P1A")
            st, k = s["task_id"].rsplit("__P1__k", 1)
            by[st][int(k)] = float((s.get("reward_info") or {}).get("reward") or 0) >= 1
    ts = json.load(open(HE / "experiments/tau3-pc/trigger_states.json"))["P1"]
    ok = {t["traj"]: t["ok"] for t in ts}
    return [{"state": st, "task": st.split("__")[0], "orig_ok": ok[st], "k": [v[0], v[1]]} for st, v in by.items()
            if len(v) == 2]


def nsfix_A0():
    m = json.load(open(HE / "experiments/tau3-A2bridge/A0_native_merged.json"))
    meta = {x["branch_id"]: x for x in json.load(open(HE / "experiments/tau3-A2bridge/meta.json"))}
    by = defaultdict(list)
    for r in m["rows"]:
        by[r["state"]].append(r["ok"])
    return [{"state": s, "task": s.split("__")[0], "orig_ok": meta[s]["orig_ok"], "k": v[:2]} for s, v in by.items()
            if len(v) >= 2]


def ours_null(states, n_total=140, outer=1000, inner=400):
    nF = sum(not s["orig_ok"] for s in states)
    nS = len(states) - nF
    rF, rS = nF / n_total, nS / n_total
    by = defaultdict(list)
    for s in states:
        by[s["task"]].append(s)
    tasks = sorted(by)

    def net(vals):
        f = [d for d, ok in vals if not ok]
        g = [d for d, ok in vals if ok]
        return rF * (np.mean(f) if f else 0) + rS * (np.mean(g) if g else 0)

    acc, nets = 0, []
    for _ in range(outer):
        pool = defaultdict(list)
        for t in rng.choice(tasks, len(tasks)):
            g = by[t]
            for i in rng.integers(0, len(g), len(g)):
                k = g[i]["k"]
                sw = rng.random() < 0.5
                d = float(k[1]) - float(k[0]) if sw else float(k[0]) - float(k[1])
                pool[t].append((d, g[i]["orig_ok"]))
        pt = list(pool)
        allv = [x for t in pt for x in pool[t]]
        est = net(allv)
        bs = []
        for _ in range(inner):
            v = []
            for t in rng.choice(pt, len(pt)):
                gg = pool[t]
                v.extend(gg[i] for i in rng.integers(0, len(gg), len(gg)))
            bs.append(net(v))
        se = float(np.std(bs))
        acc += est - 1.96 * se > 0
        nets.append(est)
    return {"n_states": len(states), "nF": nF, "nS": nS, "P_accept_null": acc / outer,
            "net_sd_pp": round(100 * float(np.std(nets)), 2)}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    res = {"A_ours_nsfixA0": ours_null(nsfix_A0()), "A_ours_pcb1A": ours_null(pcb1_A0())}
    res["A_ours_pooled"] = ours_null(nsfix_A0() + pcb1_A0())
    (OUT / "dq0_null.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

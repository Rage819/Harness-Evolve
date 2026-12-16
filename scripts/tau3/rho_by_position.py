"""Analysis A (plan session, 11-20; docs/method_dpca_draft_2026-11-20.md): pre-trigger variance share rho by trigger
position, and a check of the fork-vs-outcome efficiency formula against measured standard errors. CPU only, $0.

    $TAU/.venv/bin/python scripts/tau3/rho_by_position.py   -> experiments/tau3-DQ/rho_by_position.json

For a group of fork states s, each with k_s Bernoulli outcomes Y (no intervention), Var(Y) = Var(E[Y|s]) + E[Var(Y|s)]:
  W   = mean_s p_s(1-p_s) k_s/(k_s-1)        (within-state variance, unbiased per state)
  T   = pbar(1-pbar), pbar = mean_s p_s     (total variance, states weighted equally)
  rho = (T - W) / T                         (share of variance already fixed at the state; may be < 0 by noise)
CI: task-cluster bootstrap (2,000). Groups (all arms without intervention, all rewards via forkfix):
  start/E1v2-h0 (35 tasks x 4, state = task), recover1 S/A1/B1/A2/C (same 26 failed trajectories; S only for the 20 luck
  ones), P1 KB-search states (pcb1-P1A), right-write states (nsfix A0 merged), first wrong write (orc-OA).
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
rng = np.random.default_rng(20261120)


def ok(s):
    return float((s.get("reward_info") or {}).get("reward") or 0) >= 1


def run_outcomes(run, key):
    """{state: [0/1, ...]} for every branch of a run; key(task_id) -> state id or None."""
    by = defaultdict(list)
    for p in glob.glob(str(RUNS / run / "*/tau2/results.json")):
        for s in json.load(open(p))["simulations"]:
            st = key(s["task_id"])
            if st is not None:
                by[st].append(ok(FF.apply(s, run)))
    return by


def stats(states, B=2000):
    """states: list of (task, outcomes). Returns rho, W, T, pbar, n with task-cluster bootstrap CIs."""
    def core(sts):
        ps = [np.mean(o) for _, o in sts]
        W = float(np.mean([np.mean(o) * (1 - np.mean(o)) * len(o) / (len(o) - 1) for _, o in sts]))
        pbar = float(np.mean(ps))
        T = pbar * (1 - pbar)
        return (T - W) / T if T > 0 else float("nan"), W, T, pbar
    rho, W, T, pbar = core(states)
    by = defaultdict(list)
    for t, o in states:
        by[t].append((t, o))
    tasks = sorted(by)
    bs = []
    for _ in range(B):
        samp = [x for t in rng.choice(tasks, len(tasks)) for x in by[t]]
        bs.append(core(samp))
    bs = np.array(bs, float)

    def ci(j):
        v = bs[:, j][~np.isnan(bs[:, j])]
        return [round(float(np.percentile(v, 2.5)), 3), round(float(np.percentile(v, 97.5)), 3)] if len(v) else None
    return {"n_states": len(states), "n_tasks": len(tasks), "k": sorted({len(o) for _, o in states}),
            "pbar": round(pbar, 3), "T": round(T, 4), "W_within": round(W, 4), "W_ci": ci(1),
            "rho": None if np.isnan(rho) else round(rho, 3), "rho_ci": ci(0)}


def main():
    res = {}
    # start: E1v2-h0, state = task
    L = json.load(open(HE / "experiments/tau3-v2/labels_E1v2-h0-diag.json"))
    ov = json.load(open(HE / "experiments/tau3-forkfix/E1v2-h0-orig_override.json"))
    by = defaultdict(list)
    orig_ok = {}
    for r in L:
        o = ov.get(r["traj"], (r["reward"] or 0) >= 1) if isinstance(ov.get(r["traj"]), (bool, int, float)) else (r["reward"] or 0) >= 1
        by[r["task"]].append(bool(o))
        orig_ok[r["traj"]] = bool(o)
    res["start_E1v2_h0_all"] = stats([(t, o) for t, o in by.items()])

    # recover1: same failed trajectories along the trajectory
    meta = {m["traj"]: m for m in json.load(open(HE / "experiments/tau3-recover/meta.json"))}
    rv = run_outcomes("recover1-V", lambda i: i.rsplit("__k", 1)[0])
    rs = run_outcomes("recover1S-V", lambda i: i.rsplit("__k", 1)[0])
    for cut in ("S", "A1", "B1", "A2", "C"):
        src = rs if cut == "S" else rv
        sts = [(st.split("__")[0], o) for st, o in src.items() if st.endswith("__" + cut) and len(o) >= 2]
        res[f"recover1_{cut}_failed"] = stats(sts)
        luck = [(st.split("__")[0], o) for st, o in src.items() if st.endswith("__" + cut) and len(o) >= 2
                and meta["__".join(st.split("__")[:2])]["kind"] == "luck"]
        res[f"recover1_{cut}_luck_only"] = stats(luck)

    # P1 KB-search states (no intervention arm)
    ts = {t["traj"]: t["ok"] for t in json.load(open(HE / "experiments/tau3-pc/trigger_states.json"))["P1"]}
    p1 = run_outcomes("pcb1-P1A", lambda i: i.rsplit("__P1__k", 1)[0])
    res["P1_kbsearch_failed"] = stats([(s.split("__")[0], o) for s, o in p1.items() if not ts[s]])
    res["P1_kbsearch_success"] = stats([(s.split("__")[0], o) for s, o in p1.items() if ts[s]])
    res["P1_kbsearch_all"] = stats([(s.split("__")[0], o) for s, o in p1.items()])

    # right-write states (nsfix A0 merged)
    mg = json.load(open(HE / "experiments/tau3-A2bridge/A0_native_merged.json"))
    mm = {x["branch_id"]: x for x in json.load(open(HE / "experiments/tau3-A2bridge/meta.json"))}
    w = defaultdict(list)
    for r in mg["rows"]:
        w[r["state"]].append(bool(r["ok"]))
    res["rightwrite_failed"] = stats([(s.split("__")[0], o) for s, o in w.items() if not mm[s]["orig_ok"]])
    res["rightwrite_success"] = stats([(s.split("__")[0], o) for s, o in w.items() if mm[s]["orig_ok"]])
    res["rightwrite_all"] = stats([(s.split("__")[0], o) for s, o in w.items()])

    # first wrong write (oracle OA, failed only)
    oa = run_outcomes("orc-OA", lambda i: i.rsplit("__k", 1)[0])
    res["firstwrongwrite_failed"] = stats([(s.split("__")[0], o) for s, o in oa.items()])

    # arms with intervention, for the SE check (within-state variance after the trigger)
    p1e = run_outcomes("pcb1-P1E", lambda i: i.rsplit("__P1__k", 1)[0])
    oe = run_outcomes("orc-OE", lambda i: i.rsplit("__k", 1)[0])
    stF = set(json.load(open(HE / "experiments/tau3-oracle/states.json"))["failed"])
    res["_P1E_failed"] = stats([(s.split("__")[0], o) for s, o in p1e.items() if not ts[s]])
    res["_P1E_success"] = stats([(s.split("__")[0], o) for s, o in p1e.items() if ts[s]])
    res["_OE_failed"] = stats([(s.split("__")[0], o) for s, o in oe.items() if s in stF])

    out = HE / "experiments/tau3-DQ/rho_by_position.json"
    out.write_text(json.dumps(res, indent=1))
    for k, v in res.items():
        print(f"{k:28s} n={v['n_states']:3d} k={v['k']} pbar={v['pbar']:.3f} T={v['T']:.4f} W={v['W_within']:.4f} "
              f"rho={v['rho']} {v['rho_ci']}")


if __name__ == "__main__":
    main()

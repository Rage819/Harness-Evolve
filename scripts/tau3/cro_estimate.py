"""Zero-cost estimate of A_CRO (single-arm suffix replay vs the parent's RECORDED outcome; SHEPHERD/CRO 2605.10913
App. F) on a null edit E0, by trigger position. CPU only.

Under E0 the candidate arm at a trigger state is distributed like the no-intervention A0 branch, so existing A0
branches stand in for it. CRO rule (App. F.2.5, verified by the plan session): one run per example, no test;
  fix set   = failed states (recorded parent score 0), guard set = successful states (recorded 1);
  accept iff  total lift >= 0  and  no guard example drops by > 0.02  and  >= 67% of fix examples strictly improve.
Bias = credit wrongly given to the edit = mean A0 success on failed states (regression to the mean) and
mean A0 failure on successful states (spurious harm). Example counts: "typically 4-8 targeted examples".
    $TAU/.venv/bin/python scripts/tau3/cro_estimate.py   -> experiments/tau3-DQ/cro_estimate.json
"""
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rho_by_position as RP  # noqa: E402

HE = HERE.parents[1]
rng = np.random.default_rng(20261120)
CONFIGS = [(2, 2), (3, 3), (4, 4), (4, 2), (6, 2), (4, 0), (6, 0)]   # (n_fix, n_guard)


def branches(by):
    """{state: [0/1,...]} -> list of (task, outcomes)."""
    return [(s.split("__")[0], o) for s, o in by.items() if o]


def cro_accept_prob(fix, guard, nf, ng, B=20000):
    acc = 0
    for _ in range(B):
        f = [fix[i] for i in rng.integers(0, len(fix), nf)] if nf else []
        g = [guard[i] for i in rng.integers(0, len(guard), ng)] if ng else []
        yf = [o[rng.integers(0, len(o))] for _, o in f]          # one run per example
        yg = [o[rng.integers(0, len(o))] for _, o in g]
        lift = sum(yf) - sum(1 - y for y in yg)                  # vs recorded 0 (fix) and 1 (guard)
        no_drop = all(yg)                                        # binary: any guard failure is a drop of 1 > 0.02
        improve = (sum(yf) / nf >= 0.67) if nf else True
        acc += lift >= 0 and no_drop and improve
    return acc / B


def main():
    R = json.load(open(HE / "experiments/tau3-DQ/rho_by_position.json"))
    ts = {t["traj"]: t["ok"] for t in json.load(open(HE / "experiments/tau3-pc/trigger_states.json"))["P1"]}
    p1 = RP.run_outcomes("pcb1-P1A", lambda i: i.rsplit("__P1__k", 1)[0])
    mg = json.load(open(HE / "experiments/tau3-A2bridge/A0_native_merged.json"))
    mm = {x["branch_id"]: x for x in json.load(open(HE / "experiments/tau3-A2bridge/meta.json"))}
    w = defaultdict(list)
    for r in mg["rows"]:
        w[r["state"]].append(bool(r["ok"]))
    rv = RP.run_outcomes("recover1-V", lambda i: i.rsplit("__k", 1)[0])
    rs = RP.run_outcomes("recover1S-V", lambda i: i.rsplit("__k", 1)[0])
    oa = RP.run_outcomes("orc-OA", lambda i: i.rsplit("__k", 1)[0])
    guard_rw = branches({s: o for s, o in w.items() if mm[s]["orig_ok"]})
    pos = {
        "recover1_S (start, luck failures)": (branches({s: o for s, o in rs.items() if s.endswith("__S")}), guard_rw, "recover1_S_failed"),
        "recover1_A1": (branches({s: o for s, o in rv.items() if s.endswith("__A1")}), guard_rw, "recover1_A1_failed"),
        "recover1_B1": (branches({s: o for s, o in rv.items() if s.endswith("__B1")}), guard_rw, "recover1_B1_failed"),
        "recover1_A2": (branches({s: o for s, o in rv.items() if s.endswith("__A2")}), guard_rw, "recover1_A2_failed"),
        "recover1_C (before first commit)": (branches({s: o for s, o in rv.items() if s.endswith("__C")}), guard_rw, "recover1_C_failed"),
        "P1 KB-search states": (branches({s: o for s, o in p1.items() if not ts[s]}),
                                branches({s: o for s, o in p1.items() if ts[s]}), "P1_kbsearch_failed"),
        "right-write states (nsfix A0)": (branches({s: o for s, o in w.items() if not mm[s]["orig_ok"]}), guard_rw, "rightwrite_failed"),
        "first wrong write (oracle OA)": (branches(oa), guard_rw, "firstwrongwrite_failed"),
    }
    out = {}
    for name, (fix, guard, rkey) in pos.items():
        bias_fix = float(np.mean([np.mean(o) for _, o in fix]))
        bias_guard = float(np.mean([1 - np.mean(o) for _, o in guard]))
        row = {"n_fix_states": len(fix), "n_guard_states": len(guard),
               "mean_reversion_credit_on_fix (A0 success)": round(bias_fix, 3),
               "spurious_harm_on_guard (A0 failure)": round(bias_guard, 3),
               "rho_failed": R.get(rkey, {}).get("rho"), "one_minus_rho": None if R.get(rkey, {}).get("rho") is None
               else round(1 - R[rkey]["rho"], 3), "W_failed": R.get(rkey, {}).get("W_within")}
        for nf, ng in CONFIGS:
            row[f"P_accept_E0 fix{nf}+guard{ng}"] = round(cro_accept_prob(fix, guard, nf, ng), 3)
        out[name] = row
    out["_note"] = ("guard sets for the recover1 positions and the oracle position are the right-write successful "
                    "states (nsfix A0, A0 success 0.765), since those runs have no successful states of their own")
    (HE / "experiments/tau3-DQ/cro_estimate.json").write_text(json.dumps(out, indent=1))
    for k, v in out.items():
        if k.startswith("_"):
            continue
        print(k, {kk: vv for kk, vv in v.items() if not kk.startswith("P_accept") or kk in
                  ("P_accept_E0 fix4+guard4", "P_accept_E0 fix4+guard2", "P_accept_E0 fix6+guard0", "P_accept_E0 fix4+guard0")})


if __name__ == "__main__":
    main()

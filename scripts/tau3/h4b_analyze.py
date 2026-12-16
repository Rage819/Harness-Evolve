"""H4b frozen analysis (docs/tau3_H4_prereg_draft.md §2.3 + 20:12 revision). CPU, $0.

Criterion 1: C - T of total harm  sum_g r_S,g * Delta_S,g  (T does not fire on S_w by construction -> Delta_S,w(T) = 0;
             on S_ob C - T is paired directly). One-sided 95% upper bound < 0.
Criterion 2: on S_ob failure states, Delta_F(C) - Delta_F(T) = mean(C - T); 90% two-sided CI upper < +10pp.
Outcomes = forkfix-corrected rewards (experiments/tau3-forkfix/h4b-<arm>.jsonl). Two-level task-clustered bootstrap
(tasks, then states within task), 20,000 draws, seed 20261121. Parts needing the S_ob A0 arm (DQ2-2) are left out.
"""
import json, random, sys
from collections import defaultdict
from pathlib import Path
import numpy as np
HE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HE / "scripts/tau3"))


def arm(a):
    out = {}
    for l in open(HE / f"experiments/tau3-forkfix/h4b-{a}.jsonl"):
        r = json.loads(l); out[r["task_id"].rsplit("__k", 1)[0]] = float(r["new"] >= 1)
    return out


def pool_counts():
    import h4b_build as H
    tasks = {t["id"]: t for t in json.load(open(H.KB / "tasks.json"))}
    test = set(json.load(open(HE / "experiments/tau3-split/split.json"))["test"])
    return sum(1 for d, s, ok in H.runs() if s["task_id"] not in test)


def main():
    S = json.load(open(HE / "experiments/tau3-H4/b/states.json"))
    st = {s["state"]: s for s in S["states"]}
    T, C, A0 = arm("T"), arm("C"), arm("A0")
    N = pool_counts()
    nF_ob, nS_ob = S["summary"]["n"]["ob"]; nF_w, nS_w = S["summary"]["cand_w"]
    r = dict(F_ob=nF_ob / N, S_ob=nS_ob / N, F_w=nF_w / N, S_w=nS_w / N)
    # per-state paired differences
    ob = [k for k in st if st[k]["set"] == "ob"]
    rows = defaultdict(list)  # task -> list of (kind, value)
    for k in ob:
        if k in C and k in T:
            rows[st[k]["task"]].append(("obS" if st[k]["ok"] else "obF", C[k] - T[k]))
    for k in st:
        if st[k]["set"] in ("wF", "wS") and k in C and k in A0:
            rows[st[k]["task"]].append(("wS" if st[k]["ok"] else "wF", C[k] - A0[k]))
    tasks = sorted(rows)

    def stats(sample):
        acc = defaultdict(list)
        for t, items in sample:
            for kind, v in items:
                acc[kind].append(v)
        m = {k: (np.mean(v) if v else np.nan) for k, v in acc.items()}
        m["crit1"] = r["S_ob"] * m.get("obS", np.nan) + r["S_w"] * m.get("wS", np.nan)
        return m
    point = stats([(t, rows[t]) for t in tasks])
    rng = random.Random(20261121); B = defaultdict(list)
    for _ in range(20000):
        smp = []
        for _ in tasks:
            t = tasks[rng.randrange(len(tasks))]; it = rows[t]
            smp.append((t, [it[rng.randrange(len(it))] for _ in it]))
        for k, v in stats(smp).items():
            B[k].append(v)
    q = lambda k, a: 100 * float(np.nanpercentile(B[k], a))
    out = {"N_pool": N, "weights": {k: round(v, 4) for k, v in r.items()},
           "n_states": {k: sum(1 for t in tasks for kk, _ in rows[t] if kk == k) for k in ("obF", "obS", "wF", "wS")},
           "raw_rates": {"T_ob": np.mean([T[k] for k in ob if k in T]), "C_ob": np.mean([C[k] for k in ob if k in C]),
                         "T_obF": np.mean([T[k] for k in ob if k in T and not st[k]["ok"]]),
                         "T_obS": np.mean([T[k] for k in ob if k in T and st[k]["ok"]]),
                         "C_obF": np.mean([C[k] for k in ob if k in C and not st[k]["ok"]]),
                         "C_obS": np.mean([C[k] for k in ob if k in C and st[k]["ok"]]),
                         "C_wF": np.mean([C[k] for k in st if st[k]["set"] == "wF" and k in C]),
                         "C_wS": np.mean([C[k] for k in st if st[k]["set"] == "wS" and k in C]),
                         "A0_wF": np.mean([A0[k] for k in st if st[k]["set"] == "wF" and k in A0]),
                         "A0_wS": np.mean([A0[k] for k in st if st[k]["set"] == "wS" and k in A0])},
           "C_minus_T_obS_pp": [100 * point["obS"], q("obS", 2.5), q("obS", 97.5)],
           "C_minus_A0_wS_pp": [100 * point["wS"], q("wS", 2.5), q("wS", 97.5)],
           "C_minus_A0_wF_pp": [100 * point["wF"], q("wF", 2.5), q("wF", 97.5)],
           "crit1_pp": {"point": 100 * point["crit1"], "upper95_one_sided": q("crit1", 95)},
           "crit2_pp": {"point": 100 * point["obF"], "ci90": [q("obF", 5), q("obF", 95)]}}
    out["crit1_holds"] = out["crit1_pp"]["upper95_one_sided"] < 0
    out["crit2_holds"] = out["crit2_pp"]["ci90"][1] < 10
    out["H4b_holds"] = out["crit1_holds"] and out["crit2_holds"]
    out["raw_rates"] = {k: round(float(v), 3) for k, v in out["raw_rates"].items()}
    json.dump(out, open(HE / "experiments/tau3-H4/h4b_analysis.json", "w"), indent=1, default=float)
    print(json.dumps(out, indent=1, default=float))


if __name__ == "__main__":
    main()

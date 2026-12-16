"""POST-HOC, non-frozen description (plan request 11-21 15:1x): H4b C arm vs A0 on S_ob, side by side with T.
Outcome deltas (same estimator as dq22_analyze) + key action (first executed open_bank call after the cut) vs A0:
per-state concordance and correctness difference, same definition as dq22_pdiag. CPU, $0.
    .venv/bin/python scripts/tau3/dq22_C_posthoc.py -> experiments/tau3-DQ/dq22_C_posthoc.json"""
import json, sys
from collections import Counter
from pathlib import Path
HE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HE / "scripts/tau3"))
import dq22_pdiag as P, dq22_analyze as DA, ring_mechanism as RM, annotate_failures as AF

YA, srcA = P.ff(["dq22-A0", "dq22b-A0"])
W = {"F": 25 / 33, "S": 8 / 33}
out = {"note": "事后、非冻结描述；P 仍只用 T 判定"}
for arm in ("T", "C"):
    o = DA.boot(DA.rows_for(DA.diff(arm, "A0")))
    rows, conc, gate = [], Counter(), Counter()
    for st, x in sorted(P.ST.items()):
        gold = P.gold_ob(x["task"]); d = P.branch_dir(f"h4b-{arm}", st)
        e = P.exec_after_cut(d, st) if d else None
        a = P.exec_after_cut(None, st, sim=P.sim_from_results(srcA[st], st))
        t, aa = int(bool(e) and AF.matches_gold(e, gold)), int(bool(a) and AF.matches_gold(a, gold))
        g = "S" if x["ok"] else "F"
        rows.append(dict(task=x["task"], stratum=g, t=t, a=aa, same=int(RM.ckey(e) == RM.ckey(a)), none=int(e is None)))
        conc[(g, f"A0{aa}", f"{arm}{t}")] += 1
        gate[("gate_fired" if (d and P.GATE.split(" Pre")[0] in open(d / "agent/nexau_in_memory_tracer.json").read()) else "no_gate_msg")] += 1
    out[arm] = {"dF_pp": o["dF"], "dS_pp": o["dS"], "net_pp": o["net"],
                "key_correct_diff": RM.boot2(rows, lambda r: r["t"] - r["a"], strata_w=W),
                "key_correct_rate": {g: round(sum(r["t"] for r in rows if r["stratum"] == g) / sum(r["stratum"] == g for r in rows), 3) for g in "FS"},
                "A0_key_correct_rate": {g: round(sum(r["a"] for r in rows if r["stratum"] == g) / sum(r["stratum"] == g for r in rows), 3) for g in "FS"},
                "correctness_concordance": {g: f"{sum(r['t'] == r['a'] for r in rows if r['stratum'] == g)}/{sum(r['stratum'] == g for r in rows)}" for g in "FS"},
                "identical_call": {g: f"{sum(r['same'] for r in rows if r['stratum'] == g)}/{sum(r['stratum'] == g for r in rows)}" for g in "FS"},
                "no_exec_call": sum(r["none"] for r in rows), "transitions": {"|".join(k): v for k, v in sorted(conc.items())}, "gate": dict(gate)}
json.dump(out, open(HE / "experiments/tau3-DQ/dq22_C_posthoc.json", "w"), indent=1, ensure_ascii=False, default=float)
for arm in ("T", "C"):
    x = out[arm]; f = lambda v: (round(v["pt"], 2), [round(c, 1) for c in v["ci95"]])
    print(arm, "dF", f(x["dF_pp"]), "dS", f(x["dS_pp"]), "net", f(x["net_pp"]), "key", x["key_correct_diff"], x["key_correct_rate"], x["A0_key_correct_rate"],
          x["correctness_concordance"], x["identical_call"], x["no_exec_call"], x["transitions"], x["gate"])

"""Re-decide the real AHE loop's 4 acceptance decisions under corrected signals (docs/decision_rescoring_prereg.md). $0."""
import json
import sys
from pathlib import Path

from math import comb


def fisher_exact(tab, alternative):
    """One-sided Fisher exact test on [[a, b], [c, d]] (no scipy in the project venv); returns (None, p)."""
    (a, b), (c, d) = tab
    r1, c1, n = a + b, a + c, a + b + c + d
    lo, hi = max(0, c1 - (n - r1)), min(r1, c1)
    pmf = {x: comb(c1, x) * comb(n - c1, r1 - x) / comb(n, r1) for x in range(lo, hi + 1)}
    p = sum(v for x, v in pmf.items() if (x >= a if alternative == "greater" else x <= a))
    return None, min(1.0, p)

HE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HE / "scripts/tau3"))
import link_classify as LC  # noqa: E402
from ahe_rule_sim import verdict  # noqa: E402

RUNS = HE / "experiments/he-tau3-e2e-loop/runs"
FINAL = LC.FINAL
lab = lambda t: FINAL[t]["label"] if t in FINAL else "未审"  # noqa: E731

EV = {c["change_id"]: c for i in (2, 3) for c in json.load(open(RUNS / f"iteration_00{i}/input/change_evaluation.json"))["change_evaluations"]}
MAN = {c["id"]: c for i in (1, 2) for c in json.load(open(RUNS / f"iteration_00{i}/evolve/change_manifest.json"))["changes"]}
DEC = [("D1", "chg-1", "h1", "h0", "拒绝"), ("D2", "chg-2", "h1", "h0", "保留"),
       ("D3", "chg-3", "h2", "h1", "保留"), ("D4", "chg-4", "h2", "h1", "拒绝")]
ROLLS = {"chg-3": "chg-1"}


def runs(T, arm, tasks):
    r = [x["ok"] for x in T[arm] if x["task"] in tasks]
    return sum(r), len(r)


def s1(cid):
    e = EV[cid]; m = MAN[cid]
    keep = lambda L: [t for t in (L or []) if lab(t) != "效度存疑"]  # noqa: E731
    pred, risk = keep(m.get("predicted_fixes")), keep(m.get("risk_tasks"))
    v = verdict(pred, risk, set(e.get("actually_fixed") or []), set(e.get("risk_realized") or []))
    return ("拒绝" if v in ("HARMFUL", "INEFFECTIVE") else "保留"), dict(verdict=v, pred=pred, risk=risk)


def s2(cid, arm, base, T):
    m = MAN[cid]
    keep = lambda L: [t for t in (L or []) if lab(t) != "效度存疑"]  # noqa: E731
    pred, risk = keep(m.get("predicted_fixes")), keep(m.get("risk_tasks"))
    d = {}
    pf = hf = None
    if pred:
        a, n = runs(T, arm, pred); b, nb = runs(T, base, pred)
        pf = fisher_exact([[a, n - a], [b, nb - b]], alternative="greater")[1]; d["fix"] = dict(edit=f"{a}/{n}", base=f"{b}/{nb}", p=round(pf, 3))
    if risk:
        a, n = runs(T, arm, risk); b, nb = runs(T, base, risk)
        hf = fisher_exact([[a, n - a], [b, nb - b]], alternative="less")[1]; d["harm"] = dict(edit=f"{a}/{n}", base=f"{b}/{nb}", p=round(hf, 3))
    fs, hs = (pf is not None and pf < .05), (hf is not None and hf < .05)
    return ("保留" if fs and not hs else "拒绝" if hs and not fs else "证据不足"), d


def s3(cid, units, flips):
    U = [u for u in units if u["edit"] == cid]
    target = [u["task"] for u in U if u["steps"].get("L3") == "pass" and u["steps"].get("L4") == "pass" and u["label"] != "效度存疑"]
    dead = bool(U) and all(u["steps"].get("L1") == "fail" or u["steps"].get("L2") == "fail" for u in U)
    harms = []
    for f in flips:
        if f["edit"] != cid or f["kind"] != "reg":
            continue
        rel = f["rel"]
        exposed = any(r["note"] for r in rel) if cid == "chg-1" else True
        supported = exposed and f["cls"] == "E-M"
        harms.append(dict(task=f["task"], cls=f["cls"], exposed=exposed, supported=supported))
    sup = any(h["supported"] for h in harms)
    if target and not sup:
        v = "保留"
    elif dead or (sup and not target):
        v = "拒绝"
    else:
        v = "证据不足"
    return v, dict(target_evidence=target, all_units_dead_L1L2=dead, harms=harms)


def main():
    T = LC.build()
    units = json.load(open(HE / "experiments/problem-layer/link_classify.json"))["units"]
    flips = json.load(open(HE / "experiments/he-tau3-e2e-loop/exposure_mediation.json"))["flips"]
    inv = {"保留": "拒绝", "拒绝": "保留", "证据不足": "证据不足"}
    out = []
    cache = {}
    for d, cid, arm, base, ahe in DEC:
        r1, x1 = s1(cid)
        r2, x2 = s2(cid, arm, base, T)
        if cid in ROLLS:
            src = ROLLS[cid]
            r3 = inv[cache[src]["S3"]]; x3 = {"follows": src}
            r4 = inv[cache[src]["S4"]]
        else:
            r3, x3 = s3(cid, units, flips)
            r4 = "拒绝" if r3 == "拒绝" else ("保留" if r3 == "保留" and r2 != "拒绝" else "证据不足")
        row = dict(decision=d, edit=cid, AHE=ahe, S1=r1, S2=r2, S3=r3, S4=r4, S1_detail=x1, S2_detail=x2, S3_detail=x3)
        cache[cid] = row; out.append(row)
    def cmp(r):
        return {k: ("同" if r[k] == r["AHE"] else "证据不足" if r[k] == "证据不足" else "翻转") for k in ("S1", "S2", "S3", "S4")}
    for r in out:
        r["vs_AHE"] = cmp(r)
    summ = {k: {c: sum(r["vs_AHE"][k] == c for r in out) for c in ("同", "翻转", "证据不足")} for k in ("S1", "S2", "S3", "S4")}
    res = dict(decisions=out, summary=summ)
    o = HE / "experiments/problem-layer/decision_rescore.json"
    json.dump(res, open(o, "w"), indent=1, ensure_ascii=False)
    for r in out:
        print(r["decision"], r["edit"], "AHE", r["AHE"], "| S1", r["S1"], "| S2", r["S2"], "| S3", r["S3"], "| S4", r["S4"])
        print("   S2", json.dumps(r["S2_detail"], ensure_ascii=False), "\n   S3", json.dumps(r["S3_detail"], ensure_ascii=False)[:300], "\n   S1", json.dumps(r["S1_detail"], ensure_ascii=False))
    print(json.dumps(summ, ensure_ascii=False))


if __name__ == "__main__":
    main()

"""Link classification v2 (docs/link_framework_check_prereg.md §6): key action = gold write actions (agent or user side)
that h0 does not always match; L3 by name+requestor call rate, L4 by full-argument match rate, L5 by pass rate."""
import json
import sys
from collections import Counter
from pathlib import Path

HE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HE / "scripts/tau3"))
import exposure_mediation as EM  # noqa: E402
import link_classify as LC  # noqa: E402

UNWRAP = ("call_discoverable_agent_tool", "give_discoverable_user_tool", "call_discoverable_user_tool")
SKIP = EM.EXCL | {"KB_search", "unlock_discoverable_user_tool"}


def P(x):
    if isinstance(x, str):
        try:
            return P(json.loads(x))
        except Exception:
            return x.strip()
    if isinstance(x, dict):
        return {k: P(v) for k, v in x.items()}
    if isinstance(x, list):
        return [P(v) for v in x]
    return x


def gold_writes(task):
    out = []
    for a in json.load(open(LC.GOLD_DIR / f"{task}.json"))["evaluation_criteria"]["actions"]:
        n = a["name"]
        if n in SKIP or n.startswith(EM.READ_PFX):
            continue
        out.append((a.get("requestor", "assistant"), n, P(a.get("arguments") or {}), a.get("action_id")))
    return out


def calls_of(arm, row, labels):
    lab = labels.get(arm, {}).get(row["traj"])
    if row.get("src") == "db":   # s301: only label calls exist
        return [(c.get("req", "assistant"), c["name"], P(c.get("args") or {})) for c in (lab or {}).get("calls", [])], bool(lab and lab.get("calls"))
    d = LC.run_dir(arm, row["traj"])
    out = []
    for m in EM.sim_of(d)["messages"]:
        if m.get("role") in ("assistant", "user"):
            for tc in (m.get("tool_calls") or []):
                out.append((m["role"], tc["name"], P(tc.get("arguments") or {})))
    return out, True


def match(g, c, full):
    req, n, ga, _ = g
    cr, cn, ca = c
    if cr != req or cn != n:
        return False
    if not full:
        if n in UNWRAP:   # name level: same inner tool
            k = "agent_tool_name" if "agent_tool_name" in ga else "discoverable_tool_name"
            return ca.get(k) == ga.get(k)
        return True
    return all(k in ca and EM.norm(ca[k]) == EM.norm(v) if not isinstance(v, dict) else (isinstance(ca.get(k), dict) and all(EM.norm(ca[k].get(kk)) == EM.norm(vv) for kk, vv in v.items()))
               for k, v in ga.items())


V21 = "--v21" in sys.argv


def inner_name(n, a):
    return EM.inner(n, a)[0].split(":")[-1] if n in UNWRAP else n


def db_full(g, lab):
    """v2.1: DB-basis full correctness from DB-effect labels: gold effect not omitted and no WRONG call on the same inner tool."""
    idx = int(str(g[3]).split("_")[-1]) if str(g[3]).split("_")[-1].isdigit() else None
    if idx is None:
        return None
    if any(o.get("gold") == idx for o in lab.get("omissions", [])):
        return False
    tn = inner_name(g[1], g[2])
    return not any(c["label"] == "WRONG" and inner_name(c["name"], c.get("args")) == tn for c in lab.get("calls", []))


def rates(arm, task, T, labels, G):
    rows = [r for r in T[arm] if r["task"] == task]
    nm = Counter(); fm = Counter(); n = 0; ok = 0
    for r in rows:
        cs, have = calls_of(arm, r, labels)
        if not have:
            continue
        n += 1; ok += r["ok"]
        lab = labels.get(arm, {}).get(r["traj"]) or {}
        for g in G:
            if any(match(g, c, False) for c in cs): nm[g[3]] += 1
            f = db_full(g, lab) if (V21 and "DB" in (lab.get("basis") or [])) else None
            if f is None:
                f = any(match(g, c, True) for c in cs)
            if f: fm[g[3]] += 1
    return n, ok, nm, fm


def main():
    T = LC.build()
    labels = {}
    for arm, runs in {"h0": ["loop-it1", "h0-evo-s301"], "h1": ["loop-it2"], "h2": ["loop-it3"]}.items():
        labels[arm] = {}
        for run in runs:
            labels[arm].update({r["traj"]: r for r in json.load(open(EM.LAB / f"labels_{run}.json"))})
    v1 = {(u["edit"], u["task"]): u for u in json.load(open(HE / "experiments/problem-layer/link_classify.json"))["units"]}
    units = []
    for cid in ("chg-1", "chg-2", "chg-4"):
        arm = EM.EDIT_ARM[cid]; base = "h0" if arm == "h1" else "h1"
        for task in EM.PRED[cid]:
            u1 = v1[(cid, task)]
            G = gold_writes(task)
            n0, ok0, nm0, fm0 = rates(base, task, T, labels, G)
            n1, ok1, nm1, fm1 = rates(arm, task, T, labels, G)
            K = [g for g in G if fm0[g[3]] < n0]
            st = {k: u1["steps"].get(k) for k in ("L0", "L1", "L2")}
            first = "L0" if st["L0"] == "fail" else None
            if st.get("L1") == "fail" and not first: first = "L1"
            if st.get("L2") == "fail" and not first: first = "L2"
            det = [dict(a=g[3], req=g[0], name=g[1], base_name=f"{nm0[g[3]]}/{n0}", base_full=f"{fm0[g[3]]}/{n0}",
                        edit_name=f"{nm1[g[3]]}/{n1}", edit_full=f"{fm1[g[3]]}/{n1}") for g in K]
            r = lambda c, n, a: c[a] / n if n else 0  # noqa: E731
            if not K:
                st["L3"] = "不适用(h0 已全匹配)"
            else:
                l3 = any(r(nm1, n1, g[3]) > r(nm0, n0, g[3]) for g in K)
                l3s = any(nm1[g[3]] > 0 and nm0[g[3]] == 0 for g in K)
                st["L3"] = ("pass" if l3 else "fail") + ("(严格也过)" if l3s else "")
                if not l3 and not first: first = "L3"
                l4 = any(r(fm1, n1, g[3]) > r(fm0, n0, g[3]) for g in K)
                st["L4"] = "pass" if l4 else "fail"
                if l3 and not l4 and not first: first = "L4"
            l5 = (ok1 / n1 if n1 else 0) > (ok0 / n0 if n0 else 0)
            st["L5"] = f"{'pass' if l5 else 'fail'} ({ok1}/{n1} vs {ok0}/{n0})"
            if not l5 and not first: first = "L5"
            joint = cid in ("chg-1", "chg-2")
            units.append(dict(edit=cid, task=task, label=u1["label"], base=base, arm=arm, first_fail_v2=first or "到达结局",
                              first_fail_v1=u1["first_fail"], joint=joint, steps=st, K=det))
    cnt = Counter(u["first_fail_v2"] for u in units)
    v1n = sum(1 for u in v1.values() if str(u["steps"].get("L3", "")).startswith("pass"))
    v2n = sum(1 for u in units if str(u["steps"].get("L3", "")).startswith("pass"))
    v2_l5_solo = sum(1 for u in units if u["steps"]["L5"].startswith("pass") and not u["joint"])
    res = dict(first_fail_counts=dict(cnt), V1=dict(v1_L3_pass=v1n, v2_L3_pass=v2n, holds=v2n >= 4),
               V2=dict(L5_pass_not_joint=v2_l5_solo, holds=v2_l5_solo <= 1), units=units)
    json.dump(res, open(HE / ("experiments/problem-layer/link_classify_v21.json" if V21 else "experiments/problem-layer/link_classify_v2.json"), "w"), indent=1, ensure_ascii=False)
    for u in units:
        print(u["edit"], u["task"], u["label"], "v1:", u["first_fail_v1"], "-> v2:", u["first_fail_v2"], "| joint" if u["joint"] else "", json.dumps(u["steps"], ensure_ascii=False))
        for k in u["K"]: print("      K", json.dumps(k, ensure_ascii=False))
    print(json.dumps({k: v for k, v in res.items() if k != "units"}, ensure_ascii=False))


if __name__ == "__main__":
    main()

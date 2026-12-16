"""M2/M4 of docs/mh_tau3_loop_prereg.md: link classification (v2.1 judgement) of the 3 Meta-Harness candidates and of
AHE h3 (h0 + chg-2 only), against h0 = loop-it1 + s301 (4 runs per task). $0, labels from tau3_labels.py.

L1/L2 signatures are the ones frozen in prereg §6 (written from the code diff before any per-task result was seen)."""
import json
import sys
from collections import Counter
from pathlib import Path

HE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HE / "scripts/tau3"))
import exposure_mediation as EM  # noqa: E402
import link_classify as LC  # noqa: E402
import link_classify_v2 as LV  # noqa: E402

LAB = HE / "experiments/tau3-v2"
RUNS = Path("/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau3-runs")
ARMS = {"h0": ["loop-it1", "h0-evo-s301"], "mh1": ["mh-it1"], "mh2": ["mh-it2"], "mh3": ["mh-it3"], "h3": ["h3-orion"]}
RUNDIR = {"mh1": "mh-it1/2026-11-22__18-54-37", "mh2": "mh-it2/2026-11-22__21-02-36", "mh3": "mh-it3/2026-11-22__23-11-34",
          "h3": "h3-orion/2026-11-22__18-52-49"}
lab = lambda t: LC.FINAL[t]["label"] if t in LC.FINAL else "未审"  # noqa: E731


def load(arm):
    out = []
    for run in ARMS[arm]:
        for r in json.load(open(LAB / f"labels_{run}.json")):
            r["calls3"] = [(c.get("req", "assistant"), c["name"], LV.P(c.get("args") or {})) for c in r.get("calls") or []]
            out.append(r)
    return out


def rates(rows, task, G):
    rows = [r for r in rows if r["task"] == task]
    nm, fm = Counter(), Counter()
    for r in rows:
        for g in G:
            if any(LV.match(g, c, False) for c in r["calls3"]):
                nm[g[3]] += 1
            f = LV.db_full(g, r) if "DB" in (r.get("basis") or []) else None
            if f is None:
                f = any(LV.match(g, c, True) for c in r["calls3"])
            if f:
                fm[g[3]] += 1
    return len(rows), sum((r.get("reward") or 0) >= 1 for r in rows), nm, fm


def msgs(arm, traj):
    return EM.sim_of(RUNS / RUNDIR[arm] / traj)["messages"]


def hint_l1l2(arm, traj, strong, weak):
    """The hint text is appended inside the harness (tools/native.py) and is NOT in tau2_simulation.json, so the
    trigger is replayed from the agent's tool-call sequence with the candidate's own counter rule (checked against the
    nexau traces: same runs have / lack the hint). L1: a hint fired; L2 (as chg-1): the next assistant turn after the
    first strong (else weak) hint does not call KB_search."""
    M = msgs(arm, traj)
    first, burst, steps = {}, 0, 0
    for i, m in enumerate(M):
        if m.get("role") != "assistant":
            continue
        for tc in (m.get("tool_calls") or []):
            if arm == "mh1":   # search_pace: consecutive KB_search, reset by any other tool; soft >=15, hard >=25
                burst = burst + 1 if tc["name"] == "KB_search" else 0
                lvl = "strong" if burst >= 25 else ("weak" if burst >= 15 and tc["name"] == "KB_search" else None)
                if tc["name"] != "KB_search":
                    lvl = None
            else:              # budget_aware: every tool call counts; info >=45, stop-searching >=70
                steps += 1
                lvl = "strong" if steps >= 70 else ("weak" if steps >= 45 else None)
            if lvl and lvl not in first:
                first[lvl] = i
    if not first:
        return "fail", None
    tag = "strong" if "strong" in first else "weak"
    i = first[tag]
    nxt = next((m for m in M[i + 1:] if m.get("role") == "assistant"), None)
    if nxt is None:
        return "pass", f"{tag}: 无后续轮"
    kb = any(tc["name"] == "KB_search" for tc in (nxt.get("tool_calls") or []))
    return "pass", f"{tag}: {'没照做(下一轮仍搜索)' if kb else '照做'}"


def classify(arm, task, base_rows, rows, l1l2=None):
    G = LV.gold_writes(task)
    n0, ok0, nm0, fm0 = rates(base_rows, task, G)
    n1, ok1, nm1, fm1 = rates(rows, task, G)
    K = [g for g in G if fm0[g[3]] < n0]
    st, first = {"L0": lab(task)}, None
    if lab(task) == "效度存疑":
        first = "L0"
    if l1l2:
        st["L1"], st["L2"] = l1l2
        if st["L1"].startswith("fail") and not first:
            first = "L1"
        if st["L2"].startswith("没照做") and not first:
            first = "L2"
    r = lambda c, n, a: c[a] / n if n else 0  # noqa: E731
    if not K:
        st["L3"] = "不适用(h0 已全匹配)"
    else:
        l3 = any(r(nm1, n1, g[3]) > r(nm0, n0, g[3]) for g in K)
        st["L3"] = "pass" if l3 else "fail"
        if not l3 and not first:
            first = "L3"
        l4 = any(r(fm1, n1, g[3]) > r(fm0, n0, g[3]) for g in K)
        st["L4"] = "pass" if l4 else "fail"
        if l3 and not l4 and not first:
            first = "L4"
    l5 = (ok1 / n1 if n1 else 0) > (ok0 / n0 if n0 else 0)
    st["L5"] = f"{'pass' if l5 else 'fail'} ({ok1}/{n1} vs h0 {ok0}/{n0})"
    if not l5 and not first:
        first = "L5"
    det = [dict(a=g[3], req=g[0], name=LV.inner_name(g[1], g[2]), h0_name=f"{nm0[g[3]]}/{n0}", h0_full=f"{fm0[g[3]]}/{n0}",
                cand_name=f"{nm1[g[3]]}/{n1}", cand_full=f"{fm1[g[3]]}/{n1}") for g in K]
    return dict(arm=arm, task=task, label=lab(task), first_fail=first or "到达结局", steps=st, K=det)


def main():
    R = {a: load(a) for a in ARMS}
    h0 = R["h0"]
    train = sorted({r["task"] for r in R["mh1"]})
    out = {"M1": {}, "units": [], "M4": []}
    for a in ("h0", "mh1", "mh2", "mh3", "h3"):
        rows = [r for r in R[a] if r["task"] in train]
        out["M1"][a] = dict(pass_=sum((r.get("reward") or 0) >= 1 for r in rows), n=len(rows),
                            max_steps=sum(r.get("termination") == "max_steps" for r in rows))
    # it1 search_pace + it3 budget_aware: targets 066/067/068
    sig = {"mh1": ("[Search limit:", "[Search pace:"), "mh3": ("Stop open-ended searching", "[step budget:")}
    for arm in ("mh1", "mh3"):
        for task in ("task_066", "task_067", "task_068"):
            l12 = [hint_l1l2(arm, r["traj"], *sig[arm]) for r in R[arm] if r["task"] == task]
            l1 = "pass" if any(x[0] == "pass" for x in l12) else "fail"
            l2s = [x[1] for x in l12 if x[1]]
            l2 = "没照做" if any("没照做" in s for s in l2s) and not any(s.endswith("照做") and "没" not in s for s in l2s) else \
                 ("部分照做" if any("没照做" in s for s in l2s) else ("照做" if l2s else "—"))
            u = classify(arm, task, h0, R[arm], (f"{l1} ({sum(x[0] == 'pass' for x in l12)}/{len(l12)})", f"{l2} {l2s}"))
            out["units"].append(u)
        tg = [r for r in R[arm] if r["task"] in ("task_066", "task_067", "task_068")]
        tg0 = [r for r in h0 if r["task"] in ("task_066", "task_067", "task_068")]
        out["M1"][arm]["target_max_steps"] = f"{sum(r.get('termination') == 'max_steps' for r in tg)}/{len(tg)} vs h0 " \
                                             f"{sum(r.get('termination') == 'max_steps' for r in tg0)}/{len(tg0)}"
    # it2 action_ownership: targets = gold has call_discoverable_agent_tool and h0 has a failing run; risk = user-side handoff
    tgt, risk = [], []
    for t in train:
        acts = json.load(open(LC.GOLD_DIR / f"{t}.json"))["evaluation_criteria"]["actions"]
        names = {a["name"] for a in acts}
        if "call_discoverable_agent_tool" in names and any(r["task"] == t and (r.get("reward") or 0) < 1 for r in h0):
            tgt.append(t)
        if "give_discoverable_user_tool" in names or any(a.get("requestor") == "user" and "discoverable" in a["name"] for a in acts):
            risk.append(t)
    for task in tgt:
        rows = [r for r in R["mh2"] if r["task"] == task]
        viol = []
        for r in rows:
            gv = Counter(str((c[2] or {}).get("discoverable_tool_name")) for c in r["calls3"] if c[1] == "give_discoverable_user_tool")
            if any(v >= 2 for v in gv.values()):
                viol.append("重复 handoff")
            if any(c[1] == "transfer_to_human_agents" for c in r["calls3"]) and r.get("omissions"):
                viol.append("转人工且 gold 写未完成")
        u = classify("mh2", task, h0, R["mh2"], ("pass (全局)", ("没照做 " + str(viol)) if viol else "照做"))
        u["role"] = "目标"
        out["units"].append(u)
    rk = []
    for task in risk:
        n0, ok0 = sum(r["task"] == task for r in h0), sum(r["task"] == task and (r.get("reward") or 0) >= 1 for r in h0)
        n1, ok1 = sum(r["task"] == task for r in R["mh2"]), sum(r["task"] == task and (r.get("reward") or 0) >= 1 for r in R["mh2"])
        rk.append(dict(task=task, label=lab(task), h0=f"{ok0}/{n0}", mh2=f"{ok1}/{n1}"))
    out["mh2_risk"] = rk
    out["mh2_targets"] = tgt
    # M4: AHE h3 on chg-2's 7 predicted tasks (L1 always: system prompt)
    for task in EM.PRED["chg-2"]:
        u = classify("h3", task, h0, R["h3"])
        out["M4"].append(u)
    out["first_fail_counts"] = {a: dict(Counter(u["first_fail"] for u in out["units"] if u["arm"] == a)) for a in ("mh1", "mh2", "mh3")}
    out["M4_counts"] = dict(Counter(u["first_fail"] for u in out["M4"]))
    out["M4_L3_pass"] = sum(str(u["steps"].get("L3", "")).startswith("pass") for u in out["M4"])
    o = HE / "experiments/mh-tau3-loop/mh_link.json"
    json.dump(out, open(o, "w"), indent=1, ensure_ascii=False)
    print(json.dumps(out["M1"], ensure_ascii=False))
    for u in out["units"] + out["M4"]:
        print(u["arm"], u["task"], u["label"], "->", u["first_fail"], json.dumps(u["steps"], ensure_ascii=False))
        for k in u["K"]:
            print("     K", json.dumps(k, ensure_ascii=False))
    print("mh2 targets", tgt)
    print("mh2 risk", json.dumps(rk, ensure_ascii=False))
    print(json.dumps({k: out[k] for k in ("first_fail_counts", "M4_counts", "M4_L3_pass")}, ensure_ascii=False))


if __name__ == "__main__":
    main()

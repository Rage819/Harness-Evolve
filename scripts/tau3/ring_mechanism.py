"""Mechanism effects of the 6 real proposer edits (docs/eval_vs_proposal_ring_prereg.md, frozen 11:05). CPU, $0.
AHE chg-1/2/4 on the held-out arms (first substantive write, DB-effect labels); A2 M26/O6 and H4 T on fork states
(first executed write after the gate vs the original call at the same state, strict gold match).
"""
import glob, json, random, sys
from pathlib import Path
import numpy as np

HE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HE / "scripts/tau3"))
import exposure_mediation as EM
import bridge_analyze as BA
import annotate_failures as AF

RUNS = Path("/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau3-runs")
TASKS = {t["id"]: t for t in json.load(open("/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau2-bench/data/tau2/domains/banking_knowledge/tasks.json"))}
SKIP = {"KB_search", "unlock_discoverable_agent_tool", "log_verification"}
OB = "open_bank_account_4821"


def boot2(rows, f, n=5000, seed=20261121, strata_w=None):
    """rows: dicts with task, stratum; f(row)->value. Two-level task-clustered bootstrap of the (stratum-weighted) mean."""
    by = {}
    for r in rows: by.setdefault(r["task"], []).append(r)
    ts = sorted(by); rng = np.random.default_rng(seed)
    def est(sample):
        if strata_w is None:
            v = [f(r) for r in sample]; return float(np.mean(v)) if v else np.nan
        tot = 0.0
        for s, w in strata_w.items():
            v = [f(r) for r in sample if r["stratum"] == s]
            if not v: return np.nan
            tot += w * float(np.mean(v))
        return tot
    pt = est(rows); bs = []
    for _ in range(n):
        smp = []
        for t in rng.choice(ts, len(ts)):
            g = by[t]; smp += [g[i] for i in rng.integers(0, len(g), len(g))]
        bs.append(est(smp))
    bs = np.array(bs); bs = bs[~np.isnan(bs)]
    return dict(est=round(pt, 3), ci95=[round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)], n=len(rows), n_tasks=len(ts))


def ahe(T):
    out = {}
    wexp = lambda r: r["nwrites"] > 0
    spec = {"chg-2": ("D_X2", "D_h0", wexp, 3), "chg-1": ("D_h1", "D_X2", lambda r: r["note"], 1), "chg-4": ("D_h2", "D_X2", wexp, 1)}
    for cid, (ea, ca, exp, ks) in spec.items():
        corr = lambda r: 1 if (r["fw"] != "NONE" and r["fw_right"]) else 0
        E = [r for r in T[ea] if exp(r)]; C = T[ca] if cid == "chg-1" else [r for r in T[ca] if wexp(r)]
        st = {}
        for t in sorted({r["task"] for r in T[ea]} & {r["task"] for r in T[ca]}):
            e = [corr(r) for r in E if r["task"] == t]; c = [corr(r) for r in C if r["task"] == t]
            st[t] = (sum(e), len(e), sum(c), len(c))
        m = EM.boot_diff(st)
        st_itt = {t: (sum(corr(r) for r in T[ea] if r["task"] == t), sum(r["task"] == t for r in T[ea]),
                      sum(corr(r) for r in T[ca] if r["task"] == t), sum(r["task"] == t for r in T[ca])) for t in st}
        nov = EM.boot_diff(EM.novelty_stats(T[ea], T[ca], exp if cid != "chg-1" else wexp, k_sup=ks))
        out[cid] = dict(m_exposed=m, m_itt=EM.boot_diff(st_itt), change=nov,
                        exposure_rate=round(float(np.mean([exp(r) for r in T[ea]])), 3))
    return out


def first_exec_write(msgs, start, skip_ids=()):
    for x in msgs[start:]:
        if x.get("role") != "assistant": continue
        for c in AF._calls(x):
            if c.get("id") in skip_ids: continue
            cc = {"name": c["name"], "arguments": c.get("arguments") or {}}
            if c["name"] in SKIP or AF.is_read_call(cc): continue
            inn = (cc["arguments"] or {}).get("agent_tool_name") if isinstance(cc["arguments"], dict) else None
            if inn == "unlock_discoverable_agent_tool": continue
            return cc
    return None


def ckey(c):
    return "NONE" if c is None else EM.key(c["name"], c["arguments"])


def a2(arm, audit):
    meta = {m["branch_id"]: m for m in json.load(open(BA.OUT / "meta.json"))}
    rows = []; viol = 0
    for s in BA.sims(["A2bridge", "A2bridge-g0", "A2bridge-g1", "A2bridge-g2", "A2bridge-g3", "A2bridge-m1", "A2bridge-r2"], arm):
        m = meta.get(s["task_id"])
        if m is None: continue
        msgs = s["messages"]
        k = next((i for i, x in enumerate(msgs) if x.get("execution_status") == "rejected"), None)
        if k is None: continue
        c = first_exec_write(msgs, k + 1, skip_ids={m["a0_call_id"]})
        ok_e = bool(c) and AF.matches_gold(c, m["gold"])
        a0_ok = AF.matches_gold(m["a0"], m["gold"])
        if bool(m["a0_wrong"]) == bool(a0_ok): viol += 1   # flag vs strict match disagree
        rows.append(dict(task=m["task"], stratum="wrong" if m["a0_wrong"] else "right", e=int(ok_e), c=int(a0_ok),
                         changed=int(ckey(c) != ckey(m["a0"])), none=int(c is None), call=ckey(c)[:200], a0=ckey(m["a0"])[:200]))
        tool = EM.inner(c["name"], c["arguments"])[0] if c else None
        audit.append(dict(src=f"A2-{arm}", branch=s["task_id"], e_call=ckey(c)[:260], e_ok=ok_e, a0=ckey(m["a0"])[:200], a0_ok=a0_ok,
                          gold_same_tool=[EM.key(g["name"], g.get("arguments"))[:260] for g in m["gold"] if EM.inner(g["name"], g.get("arguments"))[0] == tool][:2]))
    W = {"wrong": BA.PW, "right": 1 - BA.PW}
    return dict(m=boot2(rows, lambda r: r["e"] - r["c"], strata_w=W),
                e_rate=boot2(rows, lambda r: r["e"], strata_w=W), c_rate=boot2(rows, lambda r: r["c"], strata_w=W),
                change=boot2(rows, lambda r: r["changed"], strata_w=W), none=boot2(rows, lambda r: r["none"], strata_w=W),
                by_stratum={s: dict(n=sum(r["stratum"] == s for r in rows), e=round(float(np.mean([r["e"] for r in rows if r["stratum"] == s])), 3),
                                    c=round(float(np.mean([r["c"] for r in rows if r["stratum"] == s])), 3)) for s in ("wrong", "right")},
                flag_vs_strict_disagree=viol)


def ob_calls(msgs):
    out = []
    for x in msgs:
        if x.get("role") != "assistant": continue
        for c in AF._calls(x):
            a = c.get("arguments") or {}
            if c["name"] == "call_discoverable_agent_tool" and isinstance(a, dict) and a.get("agent_tool_name") == OB:
                out.append({"name": c["name"], "arguments": a})
    return out


def loose_ok(c, gold):
    if c is None: return False
    _, a = EM.inner(c["name"], c["arguments"])
    for g in gold:
        _, ga = EM.inner(g["name"], g.get("arguments"))
        if all(str(a.get(k, "")).strip().lower() == str(ga.get(k, "")).strip().lower() for k in ("account_class", "account_type")):
            return True
    return False


def h4t(audit):
    S = {x["state"]: x for x in json.load(open(HE / "experiments/tau3-H4/b/states.json"))["states"] if x["set"] == "ob"}
    rows = []
    for d in sorted(glob.glob(str(RUNS / "h4b-T/*/task_*__ob__k0__*"))):
        name = Path(d).name; st = name.split("__k0__")[0]
        x = S.get(st)
        if x is None or not Path(d, "agent/tau2_simulation.json").exists(): continue
        bs = EM.sim_of(Path(d)); os_ = EM.sim_of(Path(x["run"]))
        cut = int(x["cut"]); n0 = len(ob_calls(os_["messages"][:cut]))
        oc = ob_calls(os_["messages"]); bc = ob_calls(bs["messages"])
        o = oc[n0] if len(oc) > n0 else None; e = bc[n0] if len(bc) > n0 else None
        gold = [g for g in TASKS[x["task"]]["evaluation_criteria"]["actions"] if (g.get("arguments") or {}).get("agent_tool_name") == OB]
        so = bool(o) and AF.matches_gold(o, gold); se = bool(e) and AF.matches_gold(e, gold)
        rows.append(dict(task=x["task"], stratum="F" if str(x["ok"]) in ("False", "0") else "S", e=int(se), c=int(so),
                         el=int(loose_ok(e, gold)), cl=int(loose_ok(o, gold)), changed=int(ckey(e) != ckey(o)), none=int(e is None)))
        audit.append(dict(src="H4-T", branch=name, e_call=ckey(e)[:260], e_ok=se, orig_call=ckey(o)[:260], orig_ok=so,
                          gold=[EM.key(g["name"], g.get("arguments"))[:260] for g in gold][:2]))
    W = {"F": 0.744, "S": 0.256}
    return dict(m_strict=boot2(rows, lambda r: r["e"] - r["c"], strata_w=W), m_loose=boot2(rows, lambda r: r["el"] - r["cl"], strata_w=W),
                e_strict=boot2(rows, lambda r: r["e"], strata_w=W), c_strict=boot2(rows, lambda r: r["c"], strata_w=W),
                e_loose=boot2(rows, lambda r: r["el"], strata_w=W), c_loose=boot2(rows, lambda r: r["cl"], strata_w=W),
                change=boot2(rows, lambda r: r["changed"], strata_w=W), none=boot2(rows, lambda r: r["none"], strata_w=W),
                by_stratum={s: dict(n=sum(r["stratum"] == s for r in rows), e=round(float(np.mean([r["e"] for r in rows if r["stratum"] == s])), 3),
                                    c=round(float(np.mean([r["c"] for r in rows if r["stratum"] == s])), 3),
                                    el=round(float(np.mean([r["el"] for r in rows if r["stratum"] == s])), 3),
                                    cl=round(float(np.mean([r["cl"] for r in rows if r["stratum"] == s])), 3)) for s in ("F", "S")})


def main():
    T = EM.build(); audit = []
    out = {"AHE": ahe(T), "M26": a2("M26", audit), "O6": a2("O6", audit), "T": h4t(audit)}
    rng = random.Random(20261121); out["audit10"] = rng.sample(audit, 10)
    json.dump(out, open(HE / "experiments/he-tau3-e2e-loop/ring_mechanism.json", "w"), indent=1, ensure_ascii=False, default=str)
    print(json.dumps({k: v for k, v in out.items() if k != "audit10"}, indent=1, ensure_ascii=False))
    print(json.dumps(out["audit10"], indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()

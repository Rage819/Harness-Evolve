"""Exposure / mediation gaps in AHE's attribution (docs/ahe_exposure_mediation_prereg.md, frozen 10:47). CPU, $0.
Key action = first substantive write (DB-effect call by the assistant, excluding log_verification and
unlock_discoverable_agent_tool; give_discoverable_user_tool kept). Novelty vs size-3 h0 supports; A/A = h0 leave-one-out.
"""
import glob, itertools, json, random, sys
from pathlib import Path
import numpy as np

HE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HE / "scripts/tau3"))
import astat_placebo as AP

R = Path("/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau3-runs")
LAB = HE / "experiments/tau3-v2"
ARMS = {"h0": ["loop-it1/2026-11-20__13-02-09", "h0-evo-s301/2026-11-20__14-13-44"],
        "h1": ["loop-it2/2026-11-20__17-01-01"], "h2": ["loop-it3/2026-11-20__20-25-13"],
        "D_h0": ["E1v2-h0-diag/2026-11-12__23-01-46"], "D_X2": ["audit-X2-diag/2026-11-21__00-33-32"],
        "D_h1": ["audit-h1-diag/2026-11-21__03-57-16"], "D_h2": ["e2e-h2-heldout-diag/2026-11-21__00-07-03"]}
EXCL = {"log_verification", "unlock_discoverable_agent_tool"}
import os
WREQ = ("assistant", "user") if os.environ.get("USER_WRITES") else ("assistant",)   # post-hoc sensitivity: user-executed writes
SUFFIX = "_userwrites" if os.environ.get("USER_WRITES") else ""
READ_PFX = ("get_", "list_", "search_", "lookup_", "check_", "calculate_", "view_", "find_")
FLIPS = [("chg-1", "reg", "task_095", "h1"), ("chg-2", "fix", "task_028", "h1"), ("chg-2", "fix", "task_101", "h1"),
         ("chg-2", "reg", "task_002", "h1"), ("chg-2", "reg", "task_095", "h1"),
         ("chg-4", "reg", "task_028", "h2"), ("chg-4", "reg", "task_101", "h2")]
UNATTR = [("unattributed", "reg", "task_090", "h2")]
PRED = {"chg-1": ["task_066", "task_067", "task_068"],
        "chg-2": ["task_083", "task_088", "task_040", "task_044", "task_028", "task_101", "task_070"],
        "chg-4": ["task_067", "task_083"]}
EDIT_ARM = {"chg-1": "h1", "chg-2": "h1", "chg-4": "h2"}


def inner(name, args):
    args = args or {}
    if isinstance(args, str):
        try: args = json.loads(args)
        except Exception: args = {"_raw": args}
    if name in ("call_discoverable_agent_tool", "give_discoverable_user_tool"):
        tn = args.get("agent_tool_name") or args.get("discoverable_tool_name")
        a = args.get("arguments") or {}
        if isinstance(a, str):
            try: a = json.loads(a)
            except Exception: a = {"_raw": a}
        return f"{name}:{tn}", a
    return name, args


def norm(v):
    if isinstance(v, bool) or v is None: return v
    if isinstance(v, (int, float)): return round(float(v), 2)
    if isinstance(v, str):
        s = v.strip().lower()
        try: return round(float(s.replace("$", "").replace(",", "")), 2)
        except ValueError: return s
    if isinstance(v, dict): return {k: norm(x) for k, x in sorted(v.items()) if not (isinstance(x, str) and len(x.strip()) > 40)}
    if isinstance(v, list): return [norm(x) for x in v]
    return str(v)


def key(name, args):
    n, a = inner(name, args)
    return n + "|" + json.dumps(norm(a), sort_keys=True)


def sim_of(d):
    s = json.load(open(d / "agent/tau2_simulation.json"))
    return s["simulations"][0] if "simulations" in s else s


def build():
    labels = {}
    for f in LAB.glob("labels_*.json"):
        if f.name.endswith("_check.json"): continue
        if not any(f.name == f"labels_{p.split('/')[0]}.json" for v in ARMS.values() for p in v): continue
        for r in json.load(open(f)): labels[(f.name, r["traj"])] = r
    write_tools = set()
    for r in labels.values():
        for c in r["calls"]:
            if c["label"] in ("RIGHT", "WRONG") and c.get("req", "assistant") == "assistant":
                write_tools.add(inner(c["name"], c.get("args"))[0])
    T = {}
    for arm, runs in ARMS.items():
        rows = []
        for run in runs:
            lf = f"labels_{run.split('/')[0]}.json"
            for d in sorted((R / run).glob("task_*__*")):
                if not (d / "agent/tau2_simulation.json").exists(): continue
                s = sim_of(d)
                if "infrastructure" in str(s.get("termination_reason") or ""): continue
                task = d.name.split("__")[0]
                if task == "task_102": continue
                rew = (s.get("reward_info") or {}).get("reward") or 0
                ok = bool(AP.OV[d.name]) if (arm == "D_h0" and isinstance(AP.OV.get(d.name), (bool, int, float))) else rew >= 1
                msgs = s["messages"]
                kb = any(tc["name"] == "KB_search" for m in msgs if m.get("role") == "assistant" for tc in (m.get("tool_calls") or []))
                tr = d / "agent/nexau_in_memory_tracer.json"   # the note is added harness-side; tau2 messages do not carry it
                note = tr.exists() and "[KB_search note] No new documents" in tr.read_text(errors="replace")
                lr = labels.get((lf, d.name))
                writes = []
                if lr and lr["calls"]:
                    for c in lr["calls"]:
                        if c.get("req", "assistant") not in WREQ or c["name"] in EXCL: continue
                        if c["label"] in ("RIGHT", "WRONG"):
                            writes.append((c["msg"], key(c["name"], c.get("args")), c["label"] == "RIGHT"))
                    src = "db"
                else:  # ACTION-basis task (no call labels): rebuild from messages; correctness from action_checks
                    gold = [(key(a["action"]["name"], a["action"]["arguments"]), a.get("action_match"))
                            for a in ((s.get("reward_info") or {}).get("action_checks") or [])]
                    for i, m in enumerate(msgs):
                        if m.get("role") != "assistant": continue
                        for tc in (m.get("tool_calls") or []):
                            if tc["name"] in EXCL or tc["name"] == "KB_search": continue
                            n, _ = inner(tc["name"], tc.get("arguments"))
                            inn = n.split(":")[-1]
                            if n in write_tools or (not inn.startswith(READ_PFX) and (":" in n or tc["name"] in write_tools)):
                                k = key(tc["name"], tc.get("arguments"))
                                writes.append((i, k, any(g == k and bool(mt) for g, mt in gold)))
                    src = "action"
                writes.sort()
                rows.append(dict(traj=d.name, task=task, ok=int(ok), reward=rew, kb=kb, note=note, src=src,
                                 nwrites=len(writes), fw=writes[0][1] if writes else "NONE",
                                 fw_right=(writes[0][2] if writes else None),
                                 any_wrong=any(not w[2] for w in writes), wrong_keys=sorted({w[1] for w in writes if not w[2]})))
        T[arm] = rows
    return T


def by_task(rows):
    g = {}
    for r in rows: g.setdefault(r["task"], []).append(r)
    return g


def novelty_stats(edit_rows, base_rows, exposed, k_sup=3):
    """per task: (sum novelty over exposed edit trials, n) and A/A (sum, n) with size-k_sup supports from base."""
    E, B = by_task(edit_rows), by_task(base_rows); out = {}
    for t in sorted(set(E) & set(B)):
        b = B[t]
        if len(b) < k_sup + 1: continue
        subs = list(itertools.combinations(range(len(b)), k_sup))
        ev = [np.mean([r["fw"] not in {b[i]["fw"] for i in S} for S in subs]) for r in E[t] if exposed(r)]
        aa = []
        for j, r in enumerate(b):
            if not exposed(r): continue
            others = [i for i in range(len(b)) if i != j]
            aa.append(np.mean([r["fw"] not in {b[i]["fw"] for i in S} for S in itertools.combinations(others, k_sup)]))
        out[t] = (sum(ev), len(ev), sum(aa), len(aa))
    return out


def boot_diff(st, n=5000, seed=20261121):
    ts = list(st); rng = np.random.default_rng(seed)
    def est(sel):
        a = sum(st[t][0] for t in sel); na = sum(st[t][1] for t in sel)
        b = sum(st[t][2] for t in sel); nb = sum(st[t][3] for t in sel)
        return (a / na if na else np.nan), (b / nb if nb else np.nan)
    e, a = est(ts); bs = []
    for _ in range(n):
        sel = [ts[i] for i in rng.integers(0, len(ts), len(ts))]
        x, y = est(sel); bs.append(x - y)
    bs = np.array(bs); bs = bs[~np.isnan(bs)]
    return dict(edit=round(float(e), 3), aa=round(float(a), 3), diff=round(float(e - a), 3),
                ci95=[round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)],
                n_tasks=len(ts), n_edit=int(sum(st[t][1] for t in ts)), n_aa=int(sum(st[t][3] for t in ts)))


def classify(cid, kind, task, arm, T):
    rows = [r for r in T[arm] if r["task"] == task]
    rel = [r for r in rows if r["ok"]] if kind == "fix" else [r for r in rows if not r["ok"]]
    exp = (lambda r: r["kb"]) if cid == "chg-1" else (lambda r: r["nwrites"] > 0)
    sup = {r["fw"] for r in T["h0"] if r["task"] == task}
    if not any(exp(r) for r in rel): c = "N"
    elif any(exp(r) and r["fw"] not in sup for r in rel): c = "E-M"
    else: c = "E-0"
    out = dict(edit=cid, kind=kind, task=task, arm=arm, cls=c, n_rel=len(rel),
               rel=[dict(traj=r["traj"], ok=r["ok"], kb=r["kb"], note=r["note"], nwrites=r["nwrites"], fw=r["fw"][:160],
                         fw_right=r["fw_right"], in_h0_support=r["fw"] in sup) for r in rel],
               h0_support=sorted(s[:160] for s in sup))
    if cid == "chg-4":
        sup1 = {r["fw"] for r in T["h1"] if r["task"] == task}
        out["cls_vs_h1"] = "N" if c == "N" else ("E-M" if any(exp(r) and r["fw"] not in sup1 for r in rel) else "E-0")
    return out


def base_rates(arm, T, exp):
    sup = {}
    for r in T["h0"]: sup.setdefault(r["task"], set()).add(r["fw"])
    from collections import Counter
    C = Counter()
    for r in T[arm]:
        if r["task"] not in sup: continue
        C["N" if not exp(r) else ("E-M" if r["fw"] not in sup[r["task"]] else "E-0")] += 1
    n = sum(C.values()); return {k: [v, round(v / n, 3)] for k, v in sorted(C.items())}


def pred_writes(cid, T, n=5000, seed=20261121):
    arm = EDIT_ARM[cid]; P = PRED[cid]
    E = {t: [r for r in T[arm] if r["task"] == t] for t in P}; B = {t: [r for r in T["h0"] if r["task"] == t] for t in P}
    def m(rows, f):
        v = [f(r) for r in rows if f(r) is not None]; return (sum(v), len(v))
    out = {}
    for name, f in (("fw_right", lambda r: (1 if r["fw_right"] else 0) if r["fw"] != "NONE" else 0),
                    ("any_wrong", lambda r: int(r["any_wrong"]))):
        st = {t: (*m(E[t], f), *m(B[t], f)) for t in P}
        out[name] = boot_diff(st, n, seed)
    # FID persistence: edit trial's first write is a WRONG key seen in h0 (same task) vs h0 leave-one-out
    st = {}
    for t in P:
        wk = [set(k for k in r["wrong_keys"]) for r in B[t]]
        allw = set().union(*wk) if wk else set()
        e = [int(r["fw"] in allw) for r in E[t]]
        aa = [int(r["fw"] in set().union(*[wk[i] for i in range(len(B[t])) if i != j])) for j, r in enumerate(B[t])]
        st[t] = (sum(e), len(e), sum(aa), len(aa))
    out["fid_persist"] = boot_diff(st, n, seed)
    out["per_task"] = {t: dict(edit=[(r["ok"], r["fw"][:120], r["fw_right"]) for r in E[t]],
                               h0=[(r["ok"], r["fw"][:120], r["fw_right"]) for r in B[t]]) for t in P}
    return out


def checks(T):
    viol = [r["traj"] for a in T for r in T[a] if r["src"] == "db" and r["fw_right"] is False and r["ok"]]
    pool = [(a, r) for a in ("h0", "h1", "h2") for r in T[a] if r["fw"] != "NONE"]
    rng = random.Random(20261121); samp = rng.sample(pool, 10)
    return dict(first_write_wrong_but_success=viol, audit10=[dict(arm=a, traj=r["traj"], src=r["src"], fw=r["fw"][:300],
                                                                   right=r["fw_right"], ok=r["ok"]) for a, r in samp])


def main():
    T = build()
    wexp = lambda r: r["nwrites"] > 0
    out = {"n_trials": {a: len(v) for a, v in T.items()},
           "src_counts": {a: {s: sum(r["src"] == s for r in v) for s in ("db", "action")} for a, v in T.items()},
           "checks": checks(T)}
    out["exposure_rates"] = {a: dict(kb=round(np.mean([r["kb"] for r in T[a]]), 3), note=round(np.mean([r["note"] for r in T[a]]), 3),
                                     write=round(np.mean([wexp(r) for r in T[a]]), 3)) for a in T}
    out["flips"] = [classify(*f, T) for f in FLIPS + UNATTR]
    out["base_rates"] = {"h1_chg1(kb)": base_rates("h1", T, lambda r: r["kb"]), "h1_chg2(write)": base_rates("h1", T, wexp),
                         "h2_chg4(write)": base_rates("h2", T, wexp)}
    out["mediation"] = {
        "h1(chg-1+chg-2) vs h0, exposed=write": boot_diff(novelty_stats(T["h1"], T["h0"], wexp)),
        "h1(chg-1+chg-2) vs h0, exposed=kb": boot_diff(novelty_stats(T["h1"], T["h0"], lambda r: r["kb"])),
        "h2(chg-2+chg-4) vs h0, exposed=write": boot_diff(novelty_stats(T["h2"], T["h0"], wexp)),
        "h2 vs h1 (secondary, size-2 supports), exposed=write": None,
        "holdout X2 vs D_h0, exposed=write": boot_diff(novelty_stats(T["D_X2"], T["D_h0"], wexp)),
        "holdout h1 vs D_h0, exposed=write": boot_diff(novelty_stats(T["D_h1"], T["D_h0"], wexp)),
        "holdout h2 vs D_h0, exposed=write": boot_diff(novelty_stats(T["D_h2"], T["D_h0"], wexp))}
    # secondary for chg-4: novelty of h2 vs h1 (2-run supports) against A/A on h0 with size-2 supports
    st = {}
    E, B1, B0 = by_task(T["h2"]), by_task(T["h1"]), by_task(T["h0"])
    for t in sorted(set(E) & set(B1) & set(B0)):
        ev = [r["fw"] not in {x["fw"] for x in B1[t]} for r in E[t] if wexp(r)]
        aa = []
        b = B0[t]
        for j, r in enumerate(b):
            if not wexp(r): continue
            others = [i for i in range(len(b)) if i != j]
            aa.append(np.mean([r["fw"] not in {b[i]["fw"] for i in S} for S in itertools.combinations(others, 2)]))
        st[t] = (sum(ev), len(ev), sum(aa), len(aa))
    out["mediation"]["h2 vs h1 (secondary, size-2 supports), exposed=write"] = boot_diff(st)
    out["pred_writes"] = {c: pred_writes(c, T) for c in PRED}
    out["outcome_rates"] = {a: round(np.mean([r["ok"] for r in T[a]]), 3) for a in T}
    json.dump(out, open(HE / f"experiments/he-tau3-e2e-loop/exposure_mediation{SUFFIX}.json", "w"), indent=1, ensure_ascii=False, default=str)
    return out


if __name__ == "__main__":
    o = main()
    print(json.dumps({k: o[k] for k in ("n_trials", "src_counts", "exposure_rates", "base_rates", "mediation", "outcome_rates")}, indent=1))
    print(json.dumps(o["checks"], indent=1, ensure_ascii=False)[:6000])
    for f in o["flips"]: print(f["edit"], f["kind"], f["task"], f["cls"], f.get("cls_vs_h1", ""), [(x["ok"], x["kb"], x["nwrites"], x["in_h0_support"]) for x in f["rel"]])
    for c, v in o["pred_writes"].items(): print(c, {k: v[k] for k in ("fw_right", "any_wrong", "fid_persist")})

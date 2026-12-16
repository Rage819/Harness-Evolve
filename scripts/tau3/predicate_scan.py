"""Predicate scan (docs/tau3_predicate_scan_prereg.md, final): which runtime-observable v2 conditions fire more at wrong
first writes than at right first writes?  Offline, $0.

  python predicate_scan.py dry                     # states, conditions, vocabulary; prints no firing rates
  python predicate_scan.py run [--tests tests_fixed.json]   -> experiments/tau3-v2/predicate_scan.json

States (main, revised 11-19 20:05 before any firing rate was seen): all first-of-key write states of
write_probe.collect (experiments/tau3-writeprobe/states.jsonl) filtered by v2_runtime.is_write (log_verification excluded): a0_wrong -> W_first,
else R_first. The A-stage sample (candidate_score.states(), 89/49) is reported alongside. A state is the message holding that call; "fires" = the condition holds just before the call
(same State and pred_ok code as the compiled workspace; fire budgets ignored).
Run with the tau2-bench venv (candidate_score imports need it).
"""
import argparse
import copy
import json
import math
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v2_runtime as R  # noqa: E402
import v2_replay as V  # noqa: E402

HE = HERE.parents[1]
OUT = HE / "experiments/tau3-v2/predicate_scan.json"
KB_DIR = Path("/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau2-bench/data/tau2/domains/banking_knowledge")
N_BOOT, N_PERM, SEED = 5000, 10000, 20261119
MIN_FIRED = 5

# NLTK english stopword list (only words of length >= 4 matter after the length filter)
STOP = set("""i me my myself we our ours ourselves you your yours yourself yourselves he him his himself she her hers
herself it its itself they them their theirs themselves what which who whom this that these those am is are was were be
been being have has had having do does did doing a an the and but if or because as until while of at by for with about
against between into through during before after above below to from up down in out on off over under again further then
once here there when where why how all any both each few more most other some such no nor not only own same so than too
very s t can will just don should now d ll m o re ve y ain aren couldn didn doesn hadn hasn haven isn ma mightn mustn
needn shan shouldn wasn weren won wouldn""".split())


# ---------------------------------------------------------------------------------------------------------------
# states and per-state runtime snapshots
# ---------------------------------------------------------------------------------------------------------------
def write_snapshots(traj):
    """{(msg index, call position): (State copy just before the call, name, args)} for every agent write call."""
    s = V._sim(traj)
    st, calls, out = R.State(), {}, {}
    for i, m in enumerate(s["messages"]):
        role = m.get("role")
        if role == "user":
            if m.get("content"):
                st.on_user(m["content"])
        elif role == "tool":
            if m.get("requestor", "assistant") == "assistant" and m.get("id") in calls:
                n, a = calls.pop(m["id"])
                st.on_tool_result(n, a, m.get("content") or "")
        elif role == "assistant":
            for j, tc in enumerate(m.get("tool_calls") or []):
                if tc.get("requestor", "assistant") != "assistant":
                    continue
                n, a = tc.get("name"), tc.get("arguments") or {}
                if R.is_write(n, a):
                    snap = copy.copy(st)
                    snap.user_texts, snap.calls = list(st.user_texts), dict(st.calls)
                    out[(i, j)] = (snap, n, a)
                st.on_tool_call(n, a)
                calls[tc.get("id")] = (n, a)
    return out


def _same(a, n, args):
    return a["name"] == n and json.dumps(a.get("arguments") or {}, sort_keys=True) == json.dumps(args, sort_keys=True)


DB_LABELS = HE / "experiments/tau3-v2/db_effect_labels.json"


def main_states(pool="full", label="db"):
    """pool=full: every first-of-key write state of write_probe.collect (no prep filter, no sampling) = main analysis;
    pool=A: the A-stage sample candidate_score.states() (prep filter + random right sample) = additional report."""
    if pool == "A":
        import candidate_score as C
        ss, _ = C.states()
    else:
        import write_probe4d as D4
        ss = D4.states()
    import annotate_failures as AF
    import write_probe3 as P3
    gold_t = {t["id"]: (t.get("evaluation_criteria") or {}).get("actions") or []
              for t in json.load(open(KB_DIR / "tasks.json"))}
    rows, miss = [], 0
    for x in ss:
        a = x["a0"]
        if not R.is_write(a["name"], a.get("arguments") or {}):
            continue
        relab = not x["gold"]   # max_steps trajectories have no action_checks: gold from tasks.json (= action_checks
        if relab:               # on all 123 scored trajectories, checked 11-19)
            x = dict(x, gold=gold_t[x["task"]])
            x["a0_wrong"] = not AF.matches_gold(a, x["gold"])
        snaps = write_snapshots(x["sim"])
        key = R.tool_key(a["name"], a.get("arguments") or {})
        # first call of this tool key in the conversation, and it must be the a0 call
        first = next(((k, v) for k, v in sorted(snaps.items()) if R.tool_key(v[1], v[2]) == key), None)
        if first is None or not _same(a, first[1][1], first[1][2]):
            miss += 1
            continue
        cat = P3.category(x)   # A-stage rule: right / extraneous / args_wrong / substitute_tool
        rows.append({"task": x["task"], "traj": x["sim"], "msg": first[0][0], "pos": first[0][1],
                     "label": "W" if x["a0_wrong"] else "R", "snap": first[1], "cat": cat,
                     # sensitivity (prereg addenda): extraneous = wrong write after all gold agent actions were done
                     "extraneous": cat == "extraneous", "relabelled": relab})
    if label == "db" and pool == "full":
        # single source of truth (tau3_labels.py, final DB vs gold DB, rows attributed to calls; prereg revision 11-19):
        # W iff the call touched a row that differs from the gold DB; action-basis tasks: never W (extra calls do not
        # change their reward)
        L = {r["traj"]: r for r in json.load(open(HE / "experiments/tau3-v2/labels_E1v2-h0-diag.json"))}
        for r in rows:
            t = L[r["traj"]]
            cs = [c for c in t["calls"] if c["msg"] == r["msg"] and c["name"] != "KB_search"]
            r["strict_label"] = r["label"]
            r["label"] = "W" if any(c["label"] == "WRONG" for c in cs) else "R"
            r["extraneous"] = r["extraneous"] and r["label"] == "W"
    return rows, miss


def any_states(pairs):
    """(traj, msg index) lists from v2_replay.state_sets -> snapshots of the first write call in that message."""
    rows = []
    for traj, i in pairs:
        snaps = write_snapshots(traj)
        k = min((k for k in snaps if k[0] == i), default=None)
        if k is not None:
            rows.append({"task": V._sim(traj)["task_id"], "traj": traj, "msg": i, "snap": snaps[k]})
    return rows


# ---------------------------------------------------------------------------------------------------------------
# enumeration (prereg: fixed before the scan)
# ---------------------------------------------------------------------------------------------------------------
def all_sims():
    for d in sorted(V.ORIG.glob("task_*")):
        if (d / "agent/tau2_simulation.json").exists():
            yield V._sim(d.name)


def tool_keys():
    w, r = Counter(), Counter()
    for s in all_sims():
        for m in s["messages"]:
            if m.get("role") != "assistant":
                continue
            for tc in m.get("tool_calls") or []:
                if tc.get("requestor", "assistant") != "assistant":
                    continue
                n, a = tc.get("name"), tc.get("arguments") or {}
                k = R.tool_key(n, a)
                if R.is_write(n, a):
                    w[k] += 1
                elif n == "KB_search" or n.startswith(R.READ_PREFIXES) or (
                        n == "call_discoverable_agent_tool" and R.inner_tool(n, a).startswith(R.READ_PREFIXES)):
                    r[k] += 1
    return sorted(w), sorted(r)


def vocab(n=40, min_df=3):
    df = Counter()
    for p in sorted((KB_DIR / "documents").glob("*.json")):
        t = (json.load(open(p)).get("title") or "").lower()
        df.update({w for w in re.findall(r"[a-z]+", t) if len(w) >= 4 and w not in STOP})
    words = sorted((w for w, c in df.items() if c >= min_df), key=lambda w: (-df[w], w))
    return words[:n], {w: df[w] for w in words[:n]}


def _spec(k):
    n, _, i = k.partition(":")
    return {"tool": n, **({"inner_tool": i} if i else {})}


def conditions(wkeys, rkeys, words):
    preds = [("kb_searched_since_user", {"kb_searched_since_user": True}),
             ("verified", {"verified": True})]
    preds += [(f"called_before({k})", {"called_before": _spec(k)}) for k in rkeys]
    preds += [(f"n_calls(KB_search)>={k}", {"n_calls": {"tool": "KB_search", "op": ">=", "k": k}}) for k in (1, 3, 5, 10)]
    preds += [(f"user_text_matches[{sc}]({w})", {"user_text_matches": {"scope": sc, "regex": rf"\b{w}\b"}})
              for sc in ("last", "any") for w in words]
    conds = [{"name": f"tool={k}", "tool": k, "pred": None, "neg": False} for k in wkeys]  # tool only
    for tool in [None] + wkeys:
        for nm, p in preds:
            for neg in (False, True):
                conds.append({"name": ("" if tool is None else f"tool={tool} & ") + ("NOT " if neg else "") + nm,
                              "tool": tool, "pred": p, "neg": neg})
    return conds


def fires(c, row):
    st, n, a = row["snap"]
    if c["tool"] is not None and R.tool_key(n, a) != c["tool"]:
        return False
    if c["pred"] is None:
        return True
    return R.pred_ok(c["pred"], st) != c["neg"]


# ---------------------------------------------------------------------------------------------------------------
# statistics
# ---------------------------------------------------------------------------------------------------------------
class Cluster:
    """Task-cluster bootstrap with shared draws: per task counts of W/R states and fired W/R."""

    def __init__(self, rows, seed):
        self.tasks = sorted({r["task"] for r in rows})
        ti = {t: i for i, t in enumerate(self.tasks)}
        self.ti = np.array([ti[r["task"]] for r in rows])
        self.isw = np.array([r["label"] == "W" for r in rows])
        T = len(self.tasks)
        self.nW = np.bincount(self.ti, weights=self.isw, minlength=T)
        self.nR = np.bincount(self.ti, weights=~self.isw, minlength=T)
        rng = np.random.default_rng(seed)
        C = np.stack([np.bincount(rng.integers(0, T, T), minlength=T) for _ in range(N_BOOT)]).astype(float)
        bW, bR = C @ self.nW, C @ self.nR
        self.ok = (bW > 0) & (bR > 0)   # draws without both labels are dropped (reported)
        self.C, self.bW, self.bR = C[self.ok], bW[self.ok], bR[self.ok]
        self.rows = rows

    def stats(self, f):
        f = np.asarray(f, dtype=float)
        fW = np.bincount(self.ti, weights=f * self.isw, minlength=len(self.tasks))
        fR = np.bincount(self.ti, weights=f * ~self.isw, minlength=len(self.tasks))
        pW, pR = fW.sum() / self.nW.sum(), fR.sum() / self.nR.sum()
        d = pW - pR
        bd = (self.C @ fW) / self.bW - (self.C @ fR) / self.bR
        se_boot = float(bd.std(ddof=1))
        # variance floor (prereg revision 11-19 night): the null SE of a difference of proportions with the pooled
        # rate; the task bootstrap alone collapses when one side never fires (null simulation: 14 false Holm hits)
        nW_, nR_ = self.nW.sum(), self.nR.sum()
        pp = (fW.sum() + fR.sum()) / (nW_ + nR_)
        se_pool = math.sqrt(pp * (1 - pp) * (1 / nW_ + 1 / nR_))
        se = max(se_boot, se_pool)
        z = d / se if se > 0 else (math.inf if d else 0.0)
        p2 = math.erfc(abs(z) / math.sqrt(2)) if math.isfinite(z) else (0.0 if d else 1.0)
        tail = float(np.mean(np.abs(bd - d) >= abs(d)))
        return {"pW": round(pW, 3), "pR": round(pR, 3), "fW": int(fW.sum()), "fR": int(fR.sum()),
                "nW": int(self.nW.sum()), "nR": int(self.nR.sum()), "d": round(d, 3), "se": round(se, 4), "se_boot": round(se_boot, 4), "se_pool": round(se_pool, 4),
                "z": round(z, 3) if math.isfinite(z) else None, "p": p2, "p_one_sided": 0.5 * math.erfc(z / math.sqrt(2))
                if math.isfinite(z) else (0.0 if d > 0 else 1.0),
                "ci": [round(float(np.percentile(bd, 2.5)), 3), round(float(np.percentile(bd, 97.5)), 3)],
                "tail_prop": tail, "tasks_fired_W": int((fW > 0).sum()), "tasks_fired_R": int((fR > 0).sum()),
                "tasks_fired": int(((fW + fR) > 0).sum())}


def strat_perm(rows, f, seed, n=N_PERM):
    """Within-task permutation of W/R labels (task strata); two-sided p on d = pW - pR (marginal)."""
    rng = np.random.default_rng(seed)
    f = np.asarray(f, dtype=float)
    lab = np.array([r["label"] == "W" for r in rows])
    by = defaultdict(list)
    for i, r in enumerate(rows):
        by[r["task"]].append(i)
    nW, nR = lab.sum(), (~lab).sum()
    d0 = f[lab].sum() / nW - f[~lab].sum() / nR
    mixed = [np.array(ix) for ix in by.values() if 0 < lab[ix].sum() < len(ix)]
    fixedW = sum(f[ix][lab[ix]].sum() for t, ix in ((t, np.array(v)) for t, v in by.items())
                 if lab[ix].all() or not lab[ix].any())
    cnt = 0
    for _ in range(n):
        sW = fixedW
        for ix in mixed:
            k = int(lab[ix].sum())
            sW += f[rng.permutation(ix)[:k]].sum()
        d = sW / nW - (f.sum() - sW) / nR
        cnt += abs(d) >= abs(d0) - 1e-12
    return {"d": round(float(d0), 3), "p": (cnt + 1) / (n + 1), "mixed_tasks": len(mixed)}


def holm(ps):
    m = len(ps)
    order = sorted(range(m), key=lambda i: ps[i])
    adj, run = [0.0] * m, 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (m - r) * ps[i]))
        adj[i] = run
    return adj


# ---------------------------------------------------------------------------------------------------------------
def build():
    rows, miss = main_states()
    wkeys, rkeys = tool_keys()
    words, df = vocab()
    conds = conditions(wkeys, rkeys, words)
    tasks = sorted({r["task"] for r in rows})
    disc = set(tasks[0::2])
    D = [r for r in rows if r["task"] in disc]
    Cf = [r for r in rows if r["task"] not in disc]
    return rows, miss, wkeys, rkeys, words, df, conds, D, Cf


def _shape(rs):
    by = defaultdict(Counter)
    for r in rs:
        by[r["task"]][r["label"]] += 1
    return {"cats_of_W": dict(Counter(r.get("cat") for r in rs if r["label"] == "W")),
            "strict_W_now_R": sum(1 for r in rs if r.get("strict_label") == "W" and r["label"] == "R"), "relabelled": sum(bool(r.get("relabelled")) for r in rs),
            "W": sum(c["W"] for c in by.values()), "R": sum(c["R"] for c in by.values()), "tasks": len(by),
            "mixed_tasks": sum(1 for c in by.values() if c["W"] and c["R"])}


def dry(_a):
    rows, miss, wkeys, rkeys, words, df, conds, D, Cf = build()
    n_test = sum(1 for c in conds if sum(fires(c, r) for r in D) >= MIN_FIRED)
    rowsA, missA = main_states("A")
    print(json.dumps({"states": _shape(rows), "unmatched_states": miss, "A_sample": _shape(rowsA), "A_unmatched": missA, "discovery": _shape(D), "confirmation": _shape(Cf),
                      "write_keys": wkeys, "read_keys": rkeys, "vocab": df, "n_conditions": len(conds),
                      "n_tested_discovery(>=5 fired)": n_test}, indent=1))


def run(a):
    rows, miss, wkeys, rkeys, words, df, conds, D, Cf = build()
    cD, cC = Cluster(D, SEED), Cluster(Cf, SEED + 1)
    res, skipped = [], 0
    for c in conds:
        fD = [fires(c, r) for r in D]
        if sum(fD) < MIN_FIRED:
            skipped += 1
            continue
        res.append({"cond": c["name"], "disc": cD.stats(fD)})
    adj = holm([r["disc"]["p"] for r in res])
    for r, q in zip(res, adj):
        r["disc"]["p_holm"] = q
    res.sort(key=lambda r: r["disc"]["p"])
    sel = [r for r in res if r["disc"]["p_holm"] < 0.05 and r["disc"]["d"] > 0]
    tag = "holm"
    if not sel:
        sel, tag = [r for r in res if r["disc"]["d"] > 0][:5], "候选（未通过校正）"
    by_name = {c["name"]: c for c in conds}
    alpha = 0.05 / max(1, len(sel))
    # additional state sets (report only)
    sets = V.state_sets(a.tests)
    extra = {k: any_states(sets[k]) for k in ("W_A2", "R_A2", "W_D1", "R_succ")}
    rowsA, _ = main_states("A")
    extra["W_firstA"] = [r for r in rowsA if r["label"] == "W"]
    extra["R_firstA"] = [r for r in rowsA if r["label"] == "R"]
    for r in sel:
        c = by_name[r["cond"]]
        fC = [fires(c, x) for x in Cf]
        r["conf"] = cC.stats(fC)
        r["conf"]["alpha"] = alpha
        r["confirmed"] = bool(r["conf"]["p_one_sided"] < alpha and r["conf"]["d"] > 0)
        r["within_task_perm"] = {"disc": strat_perm(D, [fires(c, x) for x in D], SEED + 2),
                                 "conf": strat_perm(Cf, fC, SEED + 3),
                                 "all": strat_perm(rows, [fires(c, x) for x in rows], SEED + 4)}
        r["task_specific_suspect"] = r["disc"]["tasks_fired"] <= 2
        # sensitivity: drop extraneous wrong writes (all 48; and only the 18 the A-stage prep filter removed)
        full = Cluster(rows, SEED + 6).stats([fires(c, x) for x in rows])
        sens = {"all_states": full}
        for nm, flag in (("excl_extraneous", "extraneous"),):
            keep = [x for x in rows if not x[flag]]
            sens[nm] = {"all": Cluster(keep, SEED + 7).stats([fires(c, x) for x in keep]),
                        "disc": Cluster([x for x in D if not x[flag]], SEED + 8).stats([fires(c, x) for x in D if not x[flag]]),
                        "conf": Cluster([x for x in Cf if not x[flag]], SEED + 9).stats([fires(c, x) for x in Cf if not x[flag]])}
        # by wrong-write category (prereg addendum 3): each W category vs all R, all tasks + halves; report only
        for k in ("extraneous", "args_wrong", "substitute_tool"):
            sub = lambda rs: [x for x in rs if x["label"] == "R" or x["cat"] == k]
            sens[f"only_{k}"] = {h: Cluster(sub(rs_), SEED + 10).stats([fires(c, x) for x in sub(rs_)])
                                 for h, rs_ in (("all", rows), ("disc", D), ("conf", Cf))}
        ex = sens["excl_extraneous"]["all"]
        sens["mainly_flags_extraneous"] = bool(ex["ci"][0] <= 0 <= ex["ci"][1] and ex["d"] < full["d"] / 2)
        strict_rows = [dict(x, label=x.get("strict_label", x["label"])) for x in rows]
        sens["strict_label_all"] = Cluster(strict_rows, SEED + 11).stats([fires(c, x) for x in strict_rows])
        r["sensitivity"] = sens
        r["extra"] = {f"{w} vs {q}": [sum(fires(c, x) for x in extra[w]), len(extra[w]),
                                      sum(fires(c, x) for x in extra[q]), len(extra[q])]
                      for w, q in (("W_firstA", "R_firstA"), ("W_A2", "R_A2"), ("W_D1", "R_succ"))}
    refs = {}
    for nm, c in (("old write_gate (every first write)", {"name": "ref_gate", "tool": None, "pred": None, "neg": False}),
                  ("NOT kb_searched_since_user", {"name": "ref_nokb", "tool": None, "pred": {"kb_searched_since_user": True}, "neg": True})):
        refs[nm] = {"W_first/R_first all": Cluster(rows, SEED + 5).stats([fires(c, x) for x in rows]),
                    "W_A2 vs R_A2": [sum(fires(c, x) for x in extra["W_A2"]), len(extra["W_A2"]),
                                     sum(fires(c, x) for x in extra["R_A2"]), len(extra["R_A2"])]}
    out = {"prereg": "docs/tau3_predicate_scan_prereg.md", "tests": a.tests, "states": _shape(rows),
           "unmatched_states": miss, "discovery": _shape(D), "confirmation": _shape(Cf),
           "boot_draws_used": {"disc": int(cD.ok.sum()), "conf": int(cC.ok.sum())},
           "n_conditions": len(conds), "n_tested": len(res), "n_skipped_lt5": skipped,
           "n_holm_sig_pos": sum(1 for r in res if r["disc"]["p_holm"] < 0.05 and r["disc"]["d"] > 0),
           "n_holm_sig_any": sum(1 for r in res if r["disc"]["p_holm"] < 0.05),
           "selection": tag, "selected": sel, "top10": res[:10], "references": refs,
           "vocab": df, "write_keys": wkeys, "read_keys": rkeys, "all_tested": res}
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in out.items() if k not in ("all_tested", "top10", "selected")}, indent=1,
                     ensure_ascii=False))
    for r in sel:
        print(r["cond"], r["disc"]["d"], r["disc"]["ci"], r["disc"]["p_holm"], "| conf", r["conf"]["d"],
              r["conf"]["p_one_sided"], "confirmed" if r["confirmed"] else "-", "| perm", r["within_task_perm"])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["dry", "run"])
    ap.add_argument("--tests", default="tests_fixed.json")
    a = ap.parse_args()
    {"dry": dry, "run": run}[a.cmd](a)

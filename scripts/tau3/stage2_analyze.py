"""Stage 2 frozen analysis (docs/stage2_form_prereg.md, frozen 11-21 17:08). CPU, $0.
Outcome per sample: the open_bank call the agent sends after the arm text, compared with ANY gold open_bank action
(all gold fields equal; the DB effect of open_bank is a new account with these fields). No call = not correct.
    .venv/bin/python scripts/tau3/stage2_analyze.py -> experiments/tau3-S2/stage2_analysis.json
"""
import glob, json, random, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
HE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HE / "scripts/tau3"))
import ob_error_taxonomy as O

RUNS = Path("/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau3-runs")
SEL = json.load(open(HE / "experiments/tau3-DQ/stage2_states.json"))["selection"]
GROUP = {s: "wrong" for s in SEL["wrong"]} | {s: "right" for s in SEL["right_F"] + SEL["right_S"]}
CAT = {}  # stage-1 manual categories (docs/ob_error_taxonomy_prereg.md section 2)
for s in SEL["wrong"]:
    t = s.split("__")[0]
    CAT[s] = {"task_070": "A_promo", "task_071": "A_promo", "task_075": "B_fee", "task_062": "E_filter",
              "task_059": "C_combo", "task_067": "C_combo"}.get(t)
for s in ("task_068__1132d7bd__ob", "task_068__f0d7a91f__ob"):
    CAT[s] = "D_naming"
for s in ("task_068__70c04b53__ob", "task_068__204e7184__ob"):
    CAT[s] = "C_combo"
ARMS = (0, 1, 2, 3)
NB, SEED = 20000, 20261121


def correct(call, task):
    if not call:
        return 0
    return int(any(O.same(call, g) for g in O.ob_gold_args(task)))


def review_ok(rv, task):
    """review conclusions carry only account_type / account_class (no user_id); '...' placeholders = no conclusion"""
    if not rv or str(rv.get("account_class", "")).strip() in ("", "...", "\u2026"):
        return None
    return int(any(str(g.get("account_class")) == str(rv.get("account_class")) and str(g.get("account_type")) == str(rv.get("account_type"))
                   for g in O.ob_gold_args(task)))


def load():
    recs = {}
    for l in open(RUNS / "s2form-S2.argrep.jsonl"):
        r = json.loads(l)
        if "outcome" in r:
            recs.setdefault(r["task_id"], []).append(r)
    term = {}
    for p in glob.glob(str(RUNS / "s2form-S2/*/tau2/results.json")):
        for s in json.load(open(p))["simulations"]:
            term[s["task_id"]] = str(s.get("termination_reason"))
    return recs, term


def boot(by_task, f, nb=NB, seed=SEED):
    """by_task: task -> list of per-state values (already averaged over samples). Two-level clustered bootstrap."""
    tasks = sorted(by_task); rng = random.Random(seed); B = []
    pt = float(np.mean([v for t in tasks for v in by_task[t]]))
    for _ in range(nb):
        xs = []
        for _ in tasks:
            it = by_task[tasks[rng.randrange(len(tasks))]]
            xs += [it[rng.randrange(len(it))] for _ in it]
        B.append(np.mean(xs))
    return {"pt_pp": round(100 * pt, 1), "ci95_pp": [round(100 * float(np.percentile(B, 2.5)), 1), round(100 * float(np.percentile(B, 97.5)), 1)],
            "n_states": sum(len(v) for v in by_task.values()), "n_tasks": len(tasks)}


def main():
    recs, term = load()
    bt = [t["id"] for t in json.load(open(HE / "experiments/tau3-S2/bt_S2.json"))]
    # ---- consistency ----
    cons = {"n_planned": len(bt), "n_logged": sum(1 for i in bt if i in recs), "n_dup_log": sum(1 for i in bt if len(recs.get(i, [])) > 1),
            "n_tau2": sum(1 for i in bt if i in term), "termination": dict(Counter(term.get(i, "missing") for i in bt)),
            "log_without_tau2": [i for i in bt if i in recs and i not in term][:10], "tau2_without_log": [i for i in bt if i in term and i not in recs][:10]}
    S = defaultdict(lambda: defaultdict(list))   # state -> arm -> [correct per sample]
    out_types = defaultdict(Counter); rows = []
    for i in bt:
        if i not in recs:
            continue
        r = recs[i][-1]; st, arm = r["state"], r["arm"]; task = st.split("__")[0]
        c = correct(r.get("call"), task) if r["outcome"] == "call" else 0
        S[st][arm].append(c); out_types[(GROUP[st], arm)][r["outcome"]] += 1
        rv = next((e for e in r["events"] if e.get("stage") == "start"), {})
        rows.append({"task_id": i, "state": st, "group": GROUP[st], "arm": arm, "outcome": r["outcome"], "call": r.get("call"),
                     "a0_call": rv.get("a0_call"), "correct": c, "n_actions": r["n_actions"],
                     "review_derived": rv.get("review_derived"), "review_correct": review_ok(rv.get("review_derived"), task) if arm == 3 else None,
                     "review_same_as_a0": (None if review_ok(rv.get("review_derived"), task) is None else
                                           int((rv.get("review_derived") or {}).get("account_class") == (rv.get("a0_call") or {}).get("account_class"))) if arm == 3 else None})
    complete = [s for s in GROUP if all(len(S[s][a]) >= (2 if GROUP[s] == "wrong" else 1) for a in ARMS)]
    res = {"consistency": cons, "n_complete_states": len(complete),
           "outcome_types": {f"{g}|arm{a}": dict(v) for (g, a), v in sorted(out_types.items())}}
    for g in ("wrong", "right"):
        sts = [s for s in complete if GROUP[s] == g]
        per = {}
        for a in ARMS:
            by = defaultdict(list)
            for s in sts:
                by[s.split("__")[0]].append(float(np.mean(S[s][a])))
            per[f"arm{a}_rate"] = boot(by, None)
        for a in (1, 2, 3):
            by = defaultdict(list)
            for s in sts:
                by[s.split("__")[0]].append(float(np.mean(S[s][a]) - np.mean(S[s][0])))
            per[f"arm{a}_minus_arm0"] = boot(by, None)
        per["by_task"] = {t: {f"arm{a}": round(float(np.mean([np.mean(S[s][a]) for s in sts if s.startswith(t)])), 3) for a in ARMS}
                          | {"n_states": sum(s.startswith(t) for s in sts)} for t in sorted({s.split("__")[0] for s in sts})}
        if g == "wrong":
            per["by_category"] = {c: {f"arm{a}": round(float(np.mean([np.mean(S[s][a]) for s in sts if CAT[s] == c])), 3) for a in ARMS}
                                  | {"n_states": sum(CAT[s] == c for s in sts)} for c in sorted({CAT[s] for s in sts})}
        res[g] = per
    # ---- frozen verdicts ----
    V = {}
    for a in (1, 2, 3):
        fix, keep = res["wrong"][f"arm{a}_minus_arm0"], res["right"][f"arm{a}_minus_arm0"]
        if fix["ci95_pp"][0] > 0 and keep["ci95_pp"][0] > -10:
            V[f"arm{a}"] = "明显有效"
        elif fix["ci95_pp"][1] < 15:
            V[f"arm{a}"] = "无效"
        else:
            V[f"arm{a}"] = "不可判"
    res["verdicts"] = V
    # ---- arm 3 review: derived correct vs adopted (descriptive) ----
    r3 = [x for x in rows if x["arm"] == 3]
    res["arm3_review"] = {g: {"n": sum(x["group"] == g for x in r3), "review_json": sum(x["group"] == g and x["review_derived"] is not None for x in r3),
                              "review_placeholder_or_none": sum(x["group"] == g and x["review_correct"] is None for x in r3),
                              "review_same_as_a0": sum(x["group"] == g and bool(x["review_same_as_a0"]) for x in r3),
                              "review_correct": sum(x["group"] == g and bool(x["review_correct"]) for x in r3),
                              "final_correct": sum(x["group"] == g and x["correct"] for x in r3),
                              "review_correct_and_final_correct": sum(x["group"] == g and bool(x["review_correct"]) and x["correct"] for x in r3),
                              "review_wrong_and_final_correct": sum(x["group"] == g and x["review_correct"] == 0 and x["correct"] for x in r3),
                              "review_wrong_and_final_wrong": sum(x["group"] == g and x["review_correct"] == 0 and not x["correct"] for x in r3)}
                         for g in ("wrong", "right")}
    # ---- changed the call at all (vs A0's own call) ----
    res["changed_vs_a0_call"] = {f"{g}|arm{a}": sum(1 for x in rows if x["group"] == g and x["arm"] == a and x["outcome"] == "call" and x["call"] != x["a0_call"])
                                 for g in ("wrong", "right") for a in ARMS}
    res["audit10"] = random.Random(SEED).sample(rows, min(10, len(rows)))
    res["rows"] = rows
    json.dump(res, open(HE / "experiments/tau3-S2/stage2_analysis.json", "w"), indent=1, ensure_ascii=False, default=str)
    print(json.dumps({k: v for k, v in res.items() if k not in ("rows", "audit10")}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()

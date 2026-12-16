"""Budget flow of the real AHE loop on tau3 (docs/problem_layer_budget_prereg.md, part 2). Descriptive, $0.

Layers per round: eval failures -> debugger-analysed failing tasks -> proposer predicted slots -> verdict / kept.
Task label class from experiments/tau3-v2/label_audit/final.json (有效 / 效度存疑; not in the file = 未审).
"never passed": 0 passes over every finished eval of the loop (it1..it3 = h0..h2, 2 runs each; the it4/h3 eval never finished) plus the s301 h0 rerun (2 runs).
"""
import json
import re
from collections import Counter, defaultdict
from pathlib import Path

HE = Path(__file__).resolve().parents[2]
LOOP = HE / "experiments/he-tau3-e2e-loop/runs"
FINAL = json.load(open(HE / "experiments/tau3-v2/label_audit/final.json"))["final"]


def cls(t):
    return FINAL[t]["label"] if t in FINAL else "未审"


def evals():
    out = {}
    for i in (1, 2, 3):  # it4 (h3 eval) never finished: finished_at null, no trials
        (job,) = sorted((LOOP / f"iteration_00{i}/input/benchmark").glob("*/result.json"))
        g = defaultdict(list)
        for tr in json.load(open(job))["trials"]:
            if tr.get("exception"):
                continue
            g[tr["task"]].append(1 if (tr.get("reward") or 0) >= 1 else 0)
        out[i] = dict(g)
    return out


def main():
    E = evals()
    s301 = defaultdict(list)
    for r in json.load(open(HE / "experiments/tau3-v2/labels_h0-evo-s301.json")):
        if "infrastructure" not in str(r.get("termination") or ""):
            s301[r["task"]].append(1 if (r.get("reward") or 0) >= 1 else 0)
    tasks = sorted(set().union(*[set(v) for v in E.values()]))
    allruns = {t: sum((E[i].get(t, []) for i in E), []) + s301.get(t, []) for t in tasks}
    never = {t for t, x in allruns.items() if x and sum(x) == 0}
    tag = {t: cls(t) for t in tasks}
    res = dict(task_classes=dict(Counter(tag.values())), never_passed=sorted(never),
               never_passed_by_class=dict(Counter(tag[t] for t in never)), rounds={})
    man = {i: json.load(open(LOOP / f"iteration_00{i}/evolve/change_manifest.json"))["changes"] for i in (1, 2, 3)}
    ev = {}
    for i in (2, 3):
        for c in json.load(open(LOOP / f"iteration_00{i}/input/change_evaluation.json"))["change_evaluations"]:
            ev[c["change_id"]] = c
    for i in (1, 2, 3):
        fails = Counter(); fails_never = 0; n_fail = 0
        for t, x in E[i].items():
            f = len(x) - sum(x)
            fails[tag[t]] += f; n_fail += f
            fails_never += f if t in never else 0
        row = dict(eval_runs=sum(len(x) for x in E[i].values()), fail_runs=n_fail, fail_runs_by_class=dict(fails),
                   fail_runs_on_never_passed=fails_never)
        if i <= 3:
            ov = (LOOP / f"iteration_00{i}/input/analysis/overview.md").read_text()
            dbg = sorted(set(re.findall(r"\*\*(task_\d+)\*\* \(\d/\d pass\)", ov)))
            row["debugger_tasks"] = len(dbg)
            row["debugger_tasks_by_class"] = dict(Counter(tag.get(t, cls(t)) for t in dbg))
            row["debugger_tasks_never_passed"] = sum(t in never for t in dbg)
            ch = []
            for c in man[i]:
                pf = c.get("predicted_fixes") or []
                e = ev.get(c["id"], {})
                ch.append(dict(id=c["id"], n_pred=len(pf), pred_by_class=dict(Counter(tag.get(t, cls(t)) for t in pf)),
                               pred_never_passed=sum(t in never for t in pf), verdict=e.get("verdict"),
                               actually_fixed=e.get("actually_fixed"), risk_realized=e.get("risk_realized")))
            row["changes"] = ch
        res["rounds"][f"it{i}"] = row
    slots = [t for i in (1, 2, 3) for c in man[i] for t in (c.get("predicted_fixes") or [])]
    res["predicted_slots"] = dict(n=len(slots), distinct=len(set(slots)), by_class=dict(Counter(tag.get(t, cls(t)) for t in slots)),
                                  on_never_passed=sum(t in never for t in slots),
                                  on_questionable_or_never=sum(1 for t in slots if tag.get(t, cls(t)) == "效度存疑" or t in never))
    o = HE / "experiments/problem-layer/budget_flow.json"
    o.parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(o, "w"), indent=1, ensure_ascii=False)
    print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()

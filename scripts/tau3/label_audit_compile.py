"""Compile the label audit (docs/label_audit_all_prereg.md §6). CPU, $0."""
import json, glob
from collections import Counter, defaultdict
from pathlib import Path
HE = Path(__file__).resolve().parents[2]
A = HE / "experiments/tau3-v2/label_audit"
C = json.load(open(HE / "experiments/tau3-v2/label_audit_clusters.json"))
OB = {"task_059": "有效", "task_062": "有效", "task_067": "有效", "task_068": "效度存疑", "task_070": "效度存疑", "task_071": "效度存疑", "task_075": "效度存疑"}
GH753 = {"task_068": "已报告（#5、#11 命名）", "task_061": "相关（#15 关闭原因自由文本，不在失败步）", "task_062": "相关（#15）",
         "task_088": "相关（#9 转人工不计分，非我们的决定项）", "task_092": "相关（#9）", "task_101": "#753 写明未确认缺陷",
         "task_053": "相关（#8 只谈 053 的比对口径；漏记客户调用为新发现）"}
final = {}
for f in sorted(glob.glob(str(A / "out/*.json"))):
    o = json.load(open(f)); t = o["task"]; rv = A / f"review/{t}.json"
    if rv.exists():
        r = json.load(open(rv)); lab = r["label_after_review"]
        dec = [i for i in r["items"] if i["on_failure_step"] == "yes" and i["class_review"] != "V"]
        final[t] = {"label": lab, "first_pass": o["label"], "decisive": [{"i": i["chain_index"], "class": i["class_review"], "reason": i["reason"]} for i in dec],
                    "note": r.get("note_zh"), "strict_answer": o.get("strict_answer"), "failure_step": o.get("failure_step")}
    else:
        final[t] = {"label": o["label"], "first_pass": o["label"], "decisive": [], "note": o.get("summary_zh"), "strict_answer": o.get("strict_answer"), "failure_step": o.get("failure_step")}
for t, l in OB.items():
    final.setdefault(t, {"label": l, "first_pass": l, "decisive": [], "note": "开户簇审计（docs/ob_label_audit.md）", "strict_answer": None, "failure_step": "open_bank_account"})
for t in final:
    final[t]["gh753"] = GH753.get(t, "未报告（新发现）" if final[t]["label"] == "效度存疑" else "—")
rows = C["rows"]
def lab(t):
    return final[t]["label"] if t in final else "未审"
comp = {}
for s in ("diagnostic", "evolution", "all"):
    R = [x for x in rows if s == "all" or x["split"] == s]
    n = len(R); c = Counter()
    for x in R:
        if x["kind"] in ("no_write", "other"):
            c["无写操作失败" if x["kind"] == "no_write" else "其他"] += 1
        else:
            c["写错·" + lab(x["task"])] += 1
    comp[s] = {"n_fail": n, **{k: f"{v} ({100 * v / n:.1f}%)" for k, v in c.most_common()}}
valid_clusters = defaultdict(lambda: {"tasks": set(), "runs": 0})
for x in rows:
    if x["kind"] in ("param", "extra", "missing") and lab(x["task"]) == "有效":
        k = (x["tool"], x["kind"]); valid_clusters[k]["tasks"].add(x["task"]); valid_clusters[k]["runs"] += 1
vc = sorted(({"tool": k[0], "kind": k[1], "n_tasks": len(v["tasks"]), "tasks": sorted(v["tasks"]), "n_runs": v["runs"]} for k, v in valid_clusters.items()), key=lambda d: -d["n_runs"])
# impact: debugger-cited failures (pain_P4) and held-out lost tasks (pain_judge P2)
P4 = json.load(open(HE / "experiments/he-tau3-e2e-loop/pain_P4.json"))
cited = Counter(); 
for it, v in P4.items():
    for t, k2, h0, luck in v["tasks"]:
        nf = int(k2.split("/")[1]) - int(k2.split("/")[0])
        cited[lab(t)] += nf
lost = list(json.load(open(HE / "experiments/he-tau3-e2e-loop/pain_judge.json"))["P2"]["lost"])
out = {"final": final, "composition": comp, "valid_write_clusters": vc, "debugger_cited_failed_trials_by_label": dict(cited),
       "heldout_lost8": {t: lab(t) for t in lost}}
json.dump(out, open(A / "final.json", "w"), indent=1, ensure_ascii=False)
print(json.dumps({k: v for k, v in out.items() if k != "final"}, indent=1, ensure_ascii=False))
print({t: (v["label"], v["first_pass"]) for t, v in sorted(final.items())})

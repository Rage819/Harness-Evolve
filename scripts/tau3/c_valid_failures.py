"""Baseline problem C on label-valid failures (docs/C_valid_failures_prereg.md). CPU, $0.
Per valid task in the loop's evolution split: first-failing-step (label-audit classify) in h0 (it1 + s301), h1 (it2), h2 (it3).
    python3 scripts/tau3/c_valid_failures.py -> experiments/entryA/c_valid_failures.json"""
import json, sys
from collections import Counter
from pathlib import Path
HE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HE / "scripts/tau3"))
from label_audit_clusters import classify  # noqa: E402

FINAL = json.load(open(HE / "experiments/tau3-v2/label_audit/final.json"))["final"]
SPLIT = json.load(open(HE / "experiments/tau3-split/split.json"))
ARMS = {"h0a": "labels_loop-it1", "h0b": "labels_h0-evo-s301", "h1": "labels_loop-it2", "h2": "labels_loop-it3"}
MAN = {i: json.load(open(HE / f"experiments/he-tau3-e2e-loop/runs/iteration_00{i}/evolve/change_manifest.json"))["changes"] for i in (1, 2, 3)}


def step(r):
    if r["reward"]:
        return "PASS"
    if "infrastructure" in str(r["termination"]):
        return "INFRA"
    k, t, _ = classify(r)
    return f"{k}:{t}" if t else k


def main():
    evo = set(SPLIT["evolution"])
    valid = sorted(t for t, v in FINAL.items() if v["label"] == "有效" and t in evo)
    rows = {a: {} for a in ARMS}
    for a, f in ARMS.items():
        for r in json.load(open(HE / f"experiments/tau3-v2/{f}.json")):
            rows[a].setdefault(r["task"], []).append(step(r))
    pred = {}
    for i, ch in MAN.items():
        for c in ch:
            for t in c.get("predicted_fixes") or []:
                pred.setdefault(t, []).append(c["id"])
    out = {}
    for t in valid:
        out[t] = {"pred_by": pred.get(t, []), **{a: rows[a].get(t, []) for a in ARMS}}
    json.dump({"valid_evolution_tasks": valid, "per_task": out}, open(HE / "experiments/entryA/c_valid_failures.json", "w"), indent=1, ensure_ascii=False)
    for t, v in out.items():
        print(t, "pred:", ",".join(v["pred_by"]) or "-")
        for a in ARMS:
            print("   ", a, Counter(v[a]).most_common())


if __name__ == "__main__":
    main()

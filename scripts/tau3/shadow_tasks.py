"""docs/shadow_ahe_loop_prereg.md §1.3: frozen task-selection rules.

  informative  -> experiments/he-tau3-shadow/shadow/informative.txt (run once, after h0rep, before the loop starts)
  round R      -> experiments/he-tau3-shadow/shadow/rR/tasks.txt   (after round R's proposer, before shadow job R)
"""
import argparse
import glob
import json
import random
import re
from pathlib import Path

HE = Path(__file__).resolve().parents[2]
EXP = HE / "experiments/he-tau3-shadow"
QUESTIONABLE = {"task_040", "task_053", "task_068", "task_070", "task_077", "task_088"}
CAP, TARGET_CAP = 10, 7


def informative(new_only=False):
    """Pooled h0 pass rate (old it1 + s301, 4 runs; orion h0rep, 8 runs) in [0.2, 0.8], label-valid, closest to 0.5 first."""
    runs = {}
    for f in ([] if new_only else (HE / f"experiments/tau3-v2/labels_{r}.json" for r in ("loop-it1", "h0-evo-s301"))):
        for r in json.load(open(f)):
            runs.setdefault(r["task"], []).append(int((r.get("reward") or 0) >= 1))
    for d in glob.glob(str(HE / "experiments/h0-orion-rep/s*")):
        if ".partial" in d or not Path(d, "done").exists():
            continue
        for f in glob.glob(d + "/jobs/*/task_*__*/result.json"):
            x = json.load(open(f))
            rw = (x.get("verifier_result") or {}).get("rewards") or {}
            runs.setdefault(x["task_name"], []).append(int((rw.get("reward") or 0) >= 1))
    rate = {t: sum(v) / len(v) for t, v in runs.items()}
    keep = sorted((t for t, p in rate.items() if 0.2 <= p <= 0.8 and t not in QUESTIONABLE),
                  key=lambda t: (abs(rate[t] - 0.5), t))
    (EXP / "shadow").mkdir(parents=True, exist_ok=True)
    (EXP / "shadow/informative.txt").write_text("\n".join(keep) + "\n")
    json.dump({t: [sum(runs[t]), len(runs[t])] for t in sorted(runs)}, open(EXP / "shadow/informative_rates.json", "w"), indent=1)
    print("informative:", [(t, f"{sum(runs[t])}/{len(runs[t])}") for t in keep])


def round_tasks(R, allow_no_credits=False):
    man = {i: json.load(open(f)) for i in range(1, R + 1)
           if (f := EXP / f"runs/iteration_{i:03d}/evolve/change_manifest.json").exists()}
    allc = {c["id"]: c for m in man.values() for c in m["changes"]}
    targets = []
    for c in man[R]["changes"]:
        if c.get("type") == "rollback":
            for cid in re.findall(r"chg-\d+", c["description"])[:1]:
                targets += allc.get(cid, {}).get("predicted_fixes", [])
        else:
            targets += c.get("predicted_fixes", [])
    targets = list(dict.fromkeys(targets))
    # §7 amendment: AHE's credited tasks for these changes (actually_fixed + risk_realized in
    # iteration_{R+1}/input/change_evaluation.json) come first, so every credit event is measured.
    ce = EXP / f"runs/iteration_{R + 1:03d}/input/change_evaluation.json"
    if not ce.exists() and not allow_no_credits:
        raise SystemExit(f"{ce} not written yet: wait for the main loop's eval of C_{R + 1}")
    credited = [] if not ce.exists() else list(dict.fromkeys(t for e in json.load(open(ce))["change_evaluations"]
                                  for t in e.get("actually_fixed", []) + e.get("risk_realized", [])))
    if len(credited) > CAP:
        credited = sorted(random.Random(2000 + R).sample(credited, CAP))
    rest = [t for t in targets if t not in credited]
    if len(rest) > TARGET_CAP:
        rest = sorted(random.Random(1000 + R).sample(rest, TARGET_CAP))
    targets = (credited + rest)[:CAP]
    inf = [t for t in (EXP / "shadow/informative.txt").read_text().split() if t not in targets]
    tasks = targets + inf[: CAP - len(targets)]
    d = EXP / f"shadow/r{R}"; d.mkdir(parents=True, exist_ok=True)
    (d / "tasks.txt").write_text(" ".join(tasks) + "\n")
    json.dump({"credited": credited, "targets": targets, "fill": tasks[len(targets):], "changes": [c["id"] for c in man[R]["changes"]]},
              open(d / "selection.json", "w"), indent=1)
    print(f"r{R}: targets {targets} + fill {tasks[len(targets):]}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["informative", "round"])
    ap.add_argument("--round", type=int)
    ap.add_argument("--allow-no-credits", action="store_true", help="final round only, if eval 4 wrote no change_evaluation")
    ap.add_argument("--new-only", action="store_true", help="h0rep judged single-task inconsistent: use orion runs only")
    a = ap.parse_args()
    informative(a.new_only) if a.what == "informative" else round_tasks(a.round, a.allow_no_credits)

"""Remaining branch tasks after a walltime kill (DQ2-2 top-up). $0, CPU.

  python3 branch_remaining.py <branch_tasks.json> <old run dir, e.g. tau3-runs/dq22-A0> <out.json>

Keeps the original order; drops every id that has a finished simulation in <old run dir>/*/tau2/results.json.
Branches that were in flight when the job was killed have no saved simulation, so they are re-run from scratch.
"""
import glob, json, sys

bt, old, out = sys.argv[1:4]
tasks = json.load(open(bt))
done = set()
for f in glob.glob(f"{old}/*/tau2/results.json"):
    done |= {s["task_id"] for s in json.load(open(f)).get("simulations", [])}
rem = [t for t in tasks if t["id"] not in done]
json.dump(rem, open(out, "w"), indent=1, ensure_ascii=False)
print(f"{bt}: {len(tasks)} total, {len(tasks) - len(rem)} done in {old}, {len(rem)} remaining -> {out}")

import json, sys
from collections import defaultdict
from pathlib import Path
HE = Path("/scratch/users/astar/cfar/yux/tangxj/Harness-Evolve")
sys.path.insert(0, str(HE / "scripts/tau3"))
import link_classify as LC
FF = HE / "experiments/tau3-forkfix"
def arm(names):
    out = {}
    for n in names:
        for l in open(FF / f"{n}.jsonl"):
            r = json.loads(l); out[r["task_id"].rsplit("__k", 1)[0]] = float(r["new"] >= 1)
    return out
S = json.load(open(HE / "experiments/tau3-H4/b/states.json"))
ST = {s["state"]: s for s in S["states"] if s["set"] == "ob"}
A0 = arm(["dq22-A0", "dq22b-A0"]); EP = arm(["dq22-Ep", "dq22b-Ep"])
lab = lambda t: LC.FINAL[t]["label"] if t in LC.FINAL else "未审"
pt = defaultdict(lambda: [0, 0, 0]); agg = defaultdict(lambda: [0, 0, 0])
for k, s in ST.items():
    if s["ok"] or k not in EP or k not in A0: continue
    t = s["task"]; L = lab(t)
    for d in (pt[(t, L)], agg[L]):
        d[0] += 1; d[1] += EP[k]; d[2] += A0[k]
print("F states: n, E+ ok, A0 ok")
for L, v in agg.items(): print(" ", L, v, "net", v[1]-v[2])
for (t, L), v in sorted(pt.items()): print(" ", t, L, v, "net", v[1]-v[2])

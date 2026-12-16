"""Share of FID deviations that are naming variants only (e.g. 'Silver Plus Saver' vs 'Silver Plus Saver Account').
CPU only, from experiments/tau3-v2/fid_census.json + tasks.json gold. For each class-(a) failure, compare the FID call's
arguments with the same-tool gold action of largest overlap, field by field:
  same | naming (equal after lower-casing, dropping punctuation/spaces and the words account/card/the, or one string
  contains the other) | numeric_format (equal as numbers) | substantive.  A FID with no same-tool gold = extra action.
    python3 scripts/tau3/naming_deviation.py  -> experiments/tau3-v2/naming_deviation.json
"""
import json, re, sys
from collections import Counter
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v2_runtime as R
HE = HERE.parents[1]
K = Path("/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau2-bench/data/tau2/domains/banking_knowledge/tasks.json")
T = {t["id"]: t for t in json.load(open(K))}
STOP = {"account", "card", "the"}

def inner(name, a):
    a = a or {}
    if name in ("call_discoverable_agent_tool", "call_discoverable_user_tool"):
        x = a.get("arguments")
        if isinstance(x, str):
            try: x = json.loads(x)
            except Exception: x = {}
        return x if isinstance(x, dict) else {}
    return a

def norm(v):
    s = re.sub(r"[^a-z0-9 ]", " ", str(v).lower())
    return " ".join(w for w in s.split() if w not in STOP)

def kind(a, g):
    if json.dumps(a, sort_keys=True) == json.dumps(g, sort_keys=True): return "same"
    try:
        if float(a) == float(g): return "numeric_format"
    except Exception: pass
    if isinstance(a, str) and isinstance(g, str):
        na, ng = norm(a), norm(g)
        if na == ng or (na and ng and (na in ng or ng in na)): return "naming"
    return "substantive"

rows = json.load(open(HE / "experiments/tau3-v2/fid_census.json"))
res, per = Counter(), []
for r in rows:
    if r.get("class") != "a_fid": continue
    f = r["fid"]; name, args = f["name"], f["args"]
    tool = R.inner_tool(name, args) or name
    gold = [g for g in (T[r["task"]].get("evaluation_criteria") or {}).get("actions") or []
            if g["name"] == name and (R.inner_tool(g["name"], g.get("arguments") or {}) or g["name"]) == tool]
    mine = inner(name, args)
    if not gold:
        res["extra_action (no same-tool gold)"] += 1; per.append({"traj": r["traj"], "tool": tool, "type": "extra_action"}); continue
    best = max(gold, key=lambda g: sum(1 for k, v in inner(g["name"], g.get("arguments")).items() if mine.get(k) == v))
    gi = inner(best["name"], best.get("arguments"))
    kinds = {k: kind(mine.get(k), v) for k, v in gi.items()}
    diff = {k: x for k, x in kinds.items() if x != "same"}
    if not diff: t = "args_match_gold (deviation elsewhere: order/duplicate/other row)"
    elif all(x == "naming" for x in diff.values()): t = "naming_only"
    elif all(x in ("naming", "numeric_format") for x in diff.values()): t = "format_only"
    else: t = "substantive"
    res[t] += 1
    per.append({"traj": r["traj"], "tool": tool, "type": t, "fields": {k: [mine.get(k), gi[k], diff[k]] for k in diff}})
out = {"n_fid": sum(res.values()), "counts": dict(res), "items": per}
(HE / "experiments/tau3-v2/naming_deviation.json").write_text(json.dumps(out, indent=1, default=str))
print(json.dumps(out["counts"], indent=1))
for p in per:
    if p["type"] in ("naming_only", "format_only"): print(p["traj"], p["tool"], p["fields"])

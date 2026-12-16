"""T1 analysis (docs/tau3_T1_prereg.md).
  python scripts/tau3/t1_analyze.py [--prefix T1] [--arms h0 K0 K5] [--boot 2000]
-> experiments/tau3-T1/analysis_<prefix>.json"""
import argparse
import json
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import forkfix as FF  # noqa: E402
import annotate_failures as AF  # noqa: E402

HE = HERE.parents[1]
RUNS = Path("/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau3-runs")
OUT = HE / "experiments/tau3-T1"
GATED = {"call_discoverable_agent_tool", "change_user_email", "give_discoverable_user_tool", "transfer_to_human_agents"}


def key(name, a):
    inner = a.get("agent_tool_name") or a.get("discoverable_tool_name") or ""
    return name + (":" + inner if inner else "")


def trace_calls(tr):
    out = []

    def walk(x):
        if isinstance(x, dict):
            for tc in x.get("tool_calls") or []:
                if isinstance(tc, dict) and tc.get("name"):
                    p = (tc.get("input") or {}).get("parameters") or {}
                    o = tc.get("output")
                    out.append((re.sub(r"^Tool: ", "", tc["name"]), json.dumps(p, sort_keys=True),
                                o if isinstance(o, str) else json.dumps(o), float(tc.get("startTime") or 0)))
            for v in x.values():
                if isinstance(v, (dict, list)):
                    walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
    walk(tr)
    seen, res = set(), []
    for n, p, o, t in sorted(out, key=lambda z: z[3]):
        if (n, p, t) not in seen:
            seen.add((n, p, t))
            res.append({"name": n, "arguments": json.loads(p), "out": o})
    return res


def is_gated(c):
    return c["name"] in GATED and not AF.is_read_call(c)


def episode(d, gold):
    calls = trace_calls(json.loads((d / "agent/nexau_in_memory_tracer.cleaned.json").read_text()))
    ok = (d / "verifier/reward.txt").read_text().strip() in ("1", "1.0")
    g = [c for c in calls if is_gated(c)]
    e = {"ok": ok, "n_calls": len(calls), "first": None}
    if not g:
        return e
    f = g[0]
    intercepted = "[Not executed yet]" in f["out"]
    e["first"] = {"key": key(f["name"], f["arguments"]), "correct": AF.matches_gold(f, gold), "intercepted": intercepted}
    if not intercepted:
        return e
    nxt = g[1] if len(g) > 1 else None
    if nxt is None:
        r = "none"
    elif key(nxt["name"], nxt["arguments"]) == e["first"]["key"]:
        r = "resend" if nxt["arguments"] == f["arguments"] else "modified"
    else:
        r = "transfer" if nxt["name"] == "transfer_to_human_agents" else "switch"
    e["first"]["response"] = r
    e["first"]["next_correct"] = AF.matches_gold(nxt, gold) if nxt else None
    e["locked"] = sum("[Locked]" in c["out"] for c in calls)
    return e


def p_r(e):
    f = e.get("first")
    if not f or not f.get("intercepted") or f["response"] not in ("switch", "transfer"):
        return 0
    if not f["correct"] and f["next_correct"]:
        return 1
    if f["correct"] and not f["next_correct"]:
        return -1
    return 0


def load(prefix, arm, meta):
    res = {}
    for d in sorted((RUNS / f"{prefix}-{arm}").glob("2026-*/task_*")):
        bid = "__".join(d.name.split("__")[:2])
        if bid in meta and (d / "verifier/reward.txt").exists() and (d / "agent/nexau_in_memory_tracer.cleaned.json").exists():
            res[bid] = episode(d, meta[bid]["gold"])
            fx = [v for (t, _), v in FF.table(f"{prefix}-{arm}").items() if t == bid]
            if fx and os.environ.get("FORKFIX", "1") != "0":
                res[bid]["ok_stored"] = res[bid]["ok"]
                res[bid]["ok"] = fx[0] >= 1.0
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prefix", nargs="+", default=["T1"], help="run-name prefixes to merge (e.g. T1 T1b)")
    ap.add_argument("--arms", nargs="+", default=["h0", "K0", "K5"])
    ap.add_argument("--boot", type=int, default=2000)
    a = ap.parse_args()
    meta = {m["branch_id"]: m for m in json.load(open(OUT / "branch_meta.json"))}
    E = {}
    for arm in a.arms:
        E[arm] = {}
        for pf in a.prefix:
            for b, e in load(pf, arm, meta).items():
                E[arm].setdefault(b, e)
    common = sorted(set.intersection(*[set(v) for v in E.values()]))
    tasks = sorted({meta[b]["task"] for b in common})
    by_task = defaultdict(list)
    for i, b in enumerate(common):
        by_task[meta[b]["task"]].append(i)
    J = {arm: np.array([E[arm][b]["ok"] for b in common], float) for arm in a.arms}
    out = {"n_branches": len(common), "n_tasks": len(tasks), "J": {k: float(v.mean()) for k, v in J.items()}}
    rng = np.random.default_rng(0)

    def boot(f):
        v = []
        for _ in range(a.boot):
            idx = np.concatenate([by_task[t] for t in rng.choice(tasks, len(tasks), replace=True)])
            v.append(f(idx))
        return [float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))]
    for x, y, name in (("K5", "K0", "delta_R"), ("K0", "h0", "delta_G"), ("K5", "h0", "delta_K5_h0")):
        if x in J and y in J:
            out[name] = float((J[x] - J[y]).mean() * 100)
            out[name + "_ci"] = [c * 100 for c in boot(lambda idx: (J[x][idx] - J[y][idx]).mean())]
    resp = {}
    for arm in a.arms:
        rows = [E[arm][b] for b in common]
        firsts = [r["first"] for r in rows if r["first"]]
        cc = Counter()
        for f in firsts:
            if f.get("intercepted"):
                cc[("correct" if f["correct"] else "wrong", f["response"])] += 1
        okc = Counter()
        for r in rows:
            f = r["first"]
            if f and f.get("intercepted"):
                okc[("correct" if f["correct"] else "wrong", f["response"])] += r["ok"]
        n_c = sum(v for (c, _), v in cc.items() if c == "correct")
        sw_c = sum(v for (c, r), v in cc.items() if c == "correct" and r in ("switch", "transfer"))
        resp[arm] = {"n_with_gated_write": len(firsts), "first_correct_rate": float(np.mean([f["correct"] for f in firsts])) if firsts else None,
                     "responses": {f"{c}/{r}": f"{v} ({okc[(c, r)]} ok)" for (c, r), v in sorted(cc.items())},
                     "switch_rate_when_correct": sw_c / n_c if n_c else None,
                     "P_R_pp": float(np.mean([p_r(r) for r in rows]) * 100),
                     "P_F_pp": float(np.mean([(not meta[b]["h0_ok"]) and E[arm][b]["ok"] for b in common]) * 100),
                     "mean_locked": float(np.mean([r.get("locked", 0) for r in rows]))}
    out["responses"] = resp
    (OUT / f"analysis_{'+'.join(a.prefix)}.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

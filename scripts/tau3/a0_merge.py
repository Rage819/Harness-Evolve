"""A0 verdict on the native rebuild (docs/tau3_core1_prereg.md 补充八): merge nsfix-A0 (job 26310772, preferred) with
nsfixr-A0, forkfix-rescored; fork effect = A0 success - original success on right-write states, state bootstrap;
long-prefix group (> 600,000 chars) reported apart with its context-overflow share.
  python a0_merge.py   -> experiments/tau3-A2bridge/A0_native_merged.json"""
import glob
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import forkfix as FF  # noqa: E402

HE = HERE.parents[1]
RUNS = Path("/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau3-runs")
OUT = HE / "experiments/tau3-A2bridge"
OVF = ("maximum context length", "max_model_len", "prompt is too long", "context length")


def sims(run):
    seen = {}
    for p in sorted(glob.glob(str(RUNS / run / "*/tau2/results.json"))):
        for s in json.load(open(p)).get("simulations", []):
            if s["task_id"] not in seen:
                seen[s["task_id"]] = FF.apply(s, run)
    return seen


def overflow(s, run):
    tr = str(s.get("termination_reason") or "")
    if tr in ("user_stop", "agent_stop", "transfer"):
        return False
    txt = json.dumps(s.get("messages", [])[-3:])[-4000:].lower()
    hit = any(k in txt for k in OVF)
    for d in glob.glob(str(RUNS / run / f"*/{s['task_id']}__*/agent/nexau.txt")):
        try:
            t = open(d, errors="ignore").read()[-200000:].lower()
            hit = hit or any(k in t for k in OVF)
        except OSError:
            pass
    return hit


def boot(x, rng, R=5000):
    x = np.asarray(x, float)
    b = x[rng.integers(0, len(x), (R, len(x)))].mean(1)
    return [round(100 * float(np.percentile(b, 2.5)), 1), round(100 * float(np.percentile(b, 97.5)), 1)]


def verdict(pt, ci):
    return "分叉改变结局" if (ci[0] > 0 or ci[1] < 0) else ("分叉不改变结局" if abs(pt) <= 10 else "不确定（功效不足）")


def main():
    rng = np.random.default_rng(0)
    meta = {m["branch_id"]: m for m in json.load(open(OUT / "meta.json"))}
    bt = {t["id"]: t for t in json.load(open(HE / "experiments/tau3-nativeseed/run/bt_A0.json"))}
    plen = {i: len(json.dumps(t["initial_state"]["message_history"])) for i, t in bt.items()}
    a, b = sims("nsfix-A0"), sims("nsfixr-A0")
    merged = {}
    for i in bt:
        if i in a:
            merged[i] = (a[i], "nsfix-A0")
        elif i in b:
            merged[i] = (b[i], "nsfixr-A0")
    by = defaultdict(list)
    rows = []
    for i, (s, run) in merged.items():
        st = i.rsplit("__", 1)[0]
        ok = float((s.get("reward_info") or {}).get("reward") or 0) >= 1.0
        ov = overflow(s, run)
        by[st].append(ok)
        rows.append({"branch": i, "state": st, "ok": ok, "overflow": ov, "prefix_chars": plen[i], "run": run,
                     "term": s.get("termination_reason")})
    states = sorted(st for st in by if not meta[st]["a0_wrong"])
    orig = {st: float(FF.orig_ok("__".join(st.split("__")[:2]), meta[st]["orig_ok"])) for st in states}
    long_states = {st for st in states if max(plen[r["branch"]] for r in rows if r["state"] == st) > 600_000}
    res = {"n_branches": len(merged), "from_nsfix": sum(1 for v in merged.values() if v[1] == "nsfix-A0"),
           "n_states": len(states), "a0_wrong_states_excluded": sorted(st for st in by if meta[st]["a0_wrong"])}
    for nm, S in (("all", states), ("main", [s for s in states if s not in long_states]),
                  ("long", [s for s in states if s in long_states])):
        if not S:
            res[nm] = {"n_states": 0}
            continue
        d = [float(np.mean(by[s])) - orig[s] for s in S]
        pt = 100 * float(np.mean(d))
        ci = boot(d, rng)
        br = [r for r in rows if r["state"] in S]
        res[nm] = {"n_states": len(S), "n_branches": len(br),
                   "A0_success": round(100 * float(np.mean([np.mean(by[s]) for s in S])), 1),
                   "orig_success": round(100 * float(np.mean([orig[s] for s in S])), 1),
                   "fork_effect_pp": round(pt, 1), "ci": ci, "verdict": verdict(pt, ci),
                   "overflow_share": round(sum(r["overflow"] for r in br) / len(br), 3),
                   "terminations": dict(__import__("collections").Counter(r["term"] for r in br))}
    long_br = [r for r in rows if r["state"] in long_states]
    res["long_low_info"] = bool(long_br) and sum(r["overflow"] for r in long_br) / len(long_br) >= 0.8
    res["primary"] = "main" if res["long_low_info"] else "all"
    (OUT / "A0_native_merged.json").write_text(json.dumps({"summary": res, "rows": rows}, indent=1, ensure_ascii=False))
    print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()

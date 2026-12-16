"""τ³ commit-point precheck (docs/tau3_commitpoint_precheck_prereg.md): zero-cost analysis of the E1 v2 h0 runs.
-> experiments/tau3-commitpoint/precheck.json"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import annotate_failures as AF  # noqa: E402

JOB = Path("/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau3-runs/E1v2-h0-diag/2026-11-12__23-01-46")
OUT = HERE.parents[1] / "experiments/tau3-commitpoint"
USER_WRITES = {"apply_for_credit_card", "submit_referral", "submit_transaction", "call_discoverable_user_tool",
               "request_human_agent_transfer"}


def tool_key(c):
    """Tool identity: discoverable tools by their inner name (suffix _NNNN stripped)."""
    a = c.get("arguments") or {}
    if isinstance(a, str):
        try:
            a = json.loads(a)
        except Exception:
            a = {}
    inner = a.get("agent_tool_name") or a.get("discoverable_tool_name")
    return c["name"] + (":" + AF._base(inner) if inner else "")


def is_write(role, c):
    if role == "assistant":
        return c.get("name") in AF.LOCKING_WRITES and not AF.is_read_call(c)
    return c.get("name") in USER_WRITES


sims = []
for d in sorted(JOB.glob("task_*")):
    p = d / "agent/tau2_simulation.json"
    if not p.exists():
        continue
    s = json.loads(p.read_text())
    ri = s.get("reward_info") or {}
    gold = [x["action"] for x in (ri.get("action_checks") or [])]
    gold_w = [g for g in gold if any(x["action"] is g and x.get("tool_type") == "write" for x in ri["action_checks"])]
    calls = []  # (msg index, role, call)
    for i, m in enumerate(s["messages"]):
        if m.get("role") in ("assistant", "user"):
            for c in AF._calls(m):
                calls.append((i, m["role"], c))
    sims.append({"task": s["task_id"], "trial": s["trial"], "ok": (ri.get("reward") or 0) >= 1.0, "gold": gold,
                 "gold_w": gold_w, "calls": calls, "n_msgs": len(s["messages"]), "basis": ri.get("reward_basis")})
print("sims", len(sims), "pass", sum(x["ok"] for x in sims))

out = {"n": len(sims), "n_pass": sum(x["ok"] for x in sims)}
# ---- T1 / T2 / T3 / T5
T1, T2, first_is_first, rev = Counter(), Counter(), Counter(), Counter()
succ_distinct, fail_rows = [], []
for x in sims:
    writes = [(i, r, c) for i, r, c in x["calls"] if is_write(r, c)]
    wrong = [(i, r, c) for i, r, c in writes if not AF.matches_gold(c, x["gold"])]
    missing = [g for g in x["gold_w"] if not any(AF.matches_gold(c, [g]) for _, r, c in x["calls"]
                                                 if r == g.get("requestor", "assistant"))]
    if x["ok"]:
        succ_distinct.append(len({tool_key(c) for _, r, c in writes if r == "assistant"}))
        continue
    cat = "wrong_write" if wrong else ("omission_only" if missing else "neither")
    T1[cat] += 1
    row = {"task": x["task"], "trial": x["trial"], "cat": cat, "n_wrong": len(wrong), "n_missing": len(missing)}
    if wrong:
        i0, r0, c0 = wrong[0]
        T2[r0] += 1
        prior = [c for i, r, c in writes if i < i0 and r == r0 and tool_key(c) == tool_key(c0)]
        first_is_first["first_of_its_tool" if not prior else "repeat_tool"] += 1
        later = [c for i, r, c in writes if i > i0 and tool_key(c) == tool_key(c0)]
        rev["later_same_tool_write" if later else "none"] += 1
        row.update(first_wrong_by=r0, first_wrong_tool=tool_key(c0), pos=round(i0 / x["n_msgs"], 2),
                   reversible=AF.is_reversible(c0))
    fail_rows.append(row)
n_f = sum(T1.values())
out["T1"] = {k: [v, round(v / n_f, 3)] for k, v in T1.items()}
out["T2_first_wrong_by"] = dict(T2)
out["T3_success_distinct_agent_writes_mean"] = round(float(np.mean(succ_distinct)), 2)
out["T3_success_distinct_agent_writes_dist"] = dict(Counter(succ_distinct))
out["T3_first_wrong_is_first_of_tool"] = dict(first_is_first)
out["T5_wrong_then_same_tool_again"] = dict(rev)
out["first_wrong_tools"] = Counter(r.get("first_wrong_tool") for r in fail_rows if r.get("first_wrong_tool")).most_common(12)
out["first_wrong_pos_median"] = float(np.median([r["pos"] for r in fail_rows if "pos" in r])) if fail_rows else None
out["first_wrong_reversible"] = Counter(r.get("reversible") for r in fail_rows if "pos" in r)
# ---- T4: gold-free outcome sensitivity per tool, within mixed tasks
by_task = defaultdict(list)
for x in sims:
    by_task[x["task"]].append(x)
mixed = {t: xs for t, xs in by_task.items() if 0 < sum(x["ok"] for x in xs) < len(xs)}
out["mixed_tasks"] = len(mixed)
sens = defaultdict(lambda: [0, 0, 0, 0])  # tool -> [fail&diff, diff, fail&same, same]
kind = {}
for t, xs in mixed.items():
    oks = [x for x in xs if x["ok"]]
    tools = set()
    for x in xs:
        for _, r, c in x["calls"]:
            if c.get("name") == "KB_search":
                continue
            k = (r, tool_key(c))
            tools.add(k)
            kind[k] = "write" if is_write(r, c) else "read/other"
    for k in tools:
        def sig(x):
            return sorted(json.dumps(AF._canon(c.get("arguments") or {}), sort_keys=True)
                          for _, r, c in x["calls"] if (r, tool_key(c)) == k)
        ok_sigs = [sig(x) for x in oks]
        for x in xs:
            if x["ok"]:
                others = [sig(y) for y in oks if y is not x]
                if not others:
                    continue
                diff = sig(x) not in others
            else:
                diff = sig(x) not in ok_sigs
            s = sens[k]
            if diff:
                s[1] += 1
                s[0] += not x["ok"]
            else:
                s[3] += 1
                s[2] += not x["ok"]
rows = []
for k, (fd, d, fs, s) in sens.items():
    if d >= 3 and s >= 3:
        rows.append({"tool": f"{k[0]}:{k[1]}", "kind": kind[k], "fail_if_diff": round(fd / d, 3),
                     "fail_if_same": round(fs / s, 3), "sens": round(fd / d - fs / s, 3), "n_diff": d, "n_same": s})
rows.sort(key=lambda r: -r["sens"])
out["T4_rows"] = rows
for kd in ("write", "read/other"):
    v = [r["sens"] for r in rows if r["kind"] == kd]
    out[f"T4_mean_sens_{kd}"] = round(float(np.mean(v)), 3) if v else None
out["T4_top3_kinds"] = [r["kind"] for r in rows[:3]]
# ---- verdicts
wrong_share = T1["wrong_write"] / n_f
agent_share = T2["assistant"] / max(1, sum(T2.values()))
out["verdict_commit_point"] = (
    "gateable_commit_points" if wrong_share >= 0.5 and agent_share >= 0.5 and out["T3_success_distinct_agent_writes_mean"] <= 3
    else "commit_at_recommendation" if wrong_share >= 0.5 and agent_share < 0.5
    else "omission_dominant" if T1["omission_only"] / n_f >= 0.5 else "other")
w, r_ = out["T4_mean_sens_write"], out["T4_mean_sens_read/other"]
out["verdict_T4"] = ("auto_discoverable" if w is not None and r_ is not None and w > r_ and out["T4_top3_kinds"].count("write") >= 2
                     else "descriptive_only")
out["fail_rows"] = fail_rows
OUT.mkdir(parents=True, exist_ok=True)
(OUT / "precheck.json").write_text(json.dumps(out, indent=1, default=str))
print(json.dumps({k: v for k, v in out.items() if k not in ("fail_rows",)}, indent=1, default=str))

"""Write-error census of the E1v2-h0 failures (descriptive, $0, deterministic; asked by the plan session 11-19).

  python write_error_census.py   -> experiments/tau3-v2/write_error_census.json   (tau2-bench venv)

Per failed trajectory (reward < 1; reward basis = DB):
  missing_agent   gold agent action never matched by any agent call (AF.matches_gold)
  missing_user    gold customer action never done by the customer
  wrong writes    agent write calls (v2_runtime.is_write; log_verification excluded) that match no gold action,
                  classified with the A-stage rule (write_probe3.category) against the gold agent actions still pending
                  just before the call: none pending -> extraneous; a pending one with the same tool key -> args_wrong;
                  else substitute_tool.
  dup_right       repeat of a write that already matched a gold action earlier (same tool key)
Counts per state (all wrong writes, and first-of-key only = the A-stage / scan states) and per trajectory / per task.
"Extraneous is the only error": failed trajectory with no missing gold (agent and customer), no args_wrong /
substitute_tool, and >= 1 extraneous write.
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import annotate_failures as AF  # noqa: E402
import v2_runtime as R  # noqa: E402

ORIG = Path("/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau3-runs/E1v2-h0-diag/2026-11-12__23-01-46")
OUT = HERE.parents[1] / "experiments/tau3-v2/write_error_census.json"
KB_DIR = Path("/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau2-bench/data/tau2/domains/banking_knowledge")
# gold from tasks.json: identical to reward_info.action_checks on all 123 scored trajectories (checked 11-19); the 17
# max_steps trajectories have no action_checks at all (unscored, reward 0)
GOLD = {t["id"]: (t.get("evaluation_criteria") or {}).get("actions") or [] for t in json.load(open(KB_DIR / "tasks.json"))}


def calls_of(s, who):
    for i, m in enumerate(s["messages"]):
        if m.get("role") not in ("assistant", "user"):
            continue
        for tc in m.get("tool_calls") or []:
            if tc.get("requestor", m["role"]) == who:
                yield i, {"name": tc.get("name"), "arguments": tc.get("arguments") or {}}


def census_one(s):
    ri = s.get("reward_info") or {}
    gold = GOLD[s["task_id"]]
    g_agent = [g for g in gold if g.get("requestor", "assistant") == "assistant"]
    g_user = [g for g in gold if g.get("requestor") == "user"]
    ag = list(calls_of(s, "assistant"))
    us = [c for _, c in calls_of(s, "user")]
    done, keys_seen, writes = [], set(), []
    for i, c in ag:
        n, a = c["name"], c["arguments"]
        if R.is_write(n, a):
            k = R.tool_key(n, a)
            first = k not in keys_seen
            keys_seen.add(k)
            pend = [g for g in g_agent if not any(AF.matches_gold(d, [g]) for d in done)]
            if any(AF.matches_gold(c, [g]) for g in g_agent):
                cat = "right" if any(AF.matches_gold(c, [g]) for g in pend) else "dup_right"
            elif not pend:
                cat = "extraneous"
            elif any(R.tool_key(g["name"], g.get("arguments") or {}) == k for g in pend):
                cat = "args_wrong"
            else:
                cat = "substitute_tool"
            writes.append({"msg": i, "tool": k, "first_of_key": first, "cat": cat})
        done.append(c)
    miss_a = [g for g in g_agent if not any(AF.matches_gold(c, [g]) for _, c in ag)]
    miss_u = [g for g in g_user if not any(AF.matches_gold(c, [g]) for c in us)]
    return {"task": s["task_id"], "trial": s.get("trial", 0), "ok": (ri.get("reward") or 0) >= 1.0,
            "max_steps": s.get("termination_reason") == "max_steps",
            "n_gold_agent": len(g_agent), "n_gold_user": len(g_user),
            "missing_agent": [R.tool_key(g["name"], g.get("arguments") or {}) for g in miss_a],
            "missing_user": [g["name"] for g in miss_u], "writes": writes}


def main():
    rows = []
    for d in sorted(ORIG.glob("task_*")):
        f = d / "agent/tau2_simulation.json"
        if f.exists():
            r = census_one(json.load(open(f)))
            r["traj"] = d.name
            rows.append(r)
    fail = [r for r in rows if not r["ok"]]
    WRONG = ("extraneous", "args_wrong", "substitute_tool")

    def cats(r, first_only=False):
        return Counter(w["cat"] for w in r["writes"] if (w["first_of_key"] or not first_only))

    def kinds(r):
        c = cats(r)
        k = {x for x in WRONG if c[x]}
        if r["missing_agent"]:
            k.add("missing_agent")
        if r["missing_user"]:
            k.add("missing_user")
        if c["dup_right"]:
            k.add("dup_right")
        if r["max_steps"]:
            k.add("max_steps")
        return k

    out = {"n_traj": len(rows), "n_fail": len(fail), "n_tasks": len({r["task"] for r in rows}),
           "n_fail_tasks_any": len({r["task"] for r in fail})}
    # per state
    for nm, fo in (("states_all_writes", False), ("states_first_of_key", True)):
        out[nm] = {"failed_traj": dict(sum((cats(r, fo) for r in fail), Counter())),
                   "successful_traj": dict(sum((cats(r, fo) for r in rows if r["ok"]), Counter()))}
    out["missing_gold_actions_in_failed"] = {"agent": sum(len(r["missing_agent"]) for r in fail),
                                             "user": sum(len(r["missing_user"]) for r in fail)}
    # per failed trajectory: which error kinds are present; and exclusive patterns
    kc, pat = Counter(), Counter()
    for r in fail:
        k = kinds(r)
        kc.update(k)
        pat[" + ".join(sorted(k)) or "(none found)"] += 1
    out["failed_traj_with_kind"] = dict(kc)
    out["failed_traj_patterns"] = dict(pat.most_common())
    # per task (task counted once if any of its failed trials has the kind)
    tk = defaultdict(set)
    for r in fail:
        for k in kinds(r):
            tk[k].add(r["task"])
    out["failed_tasks_with_kind"] = {k: len(v) for k, v in tk.items()}
    # extraneous as the only error
    out["n_fail_max_steps"] = sum(r["max_steps"] for r in fail)
    only_ext = [r for r in fail if kinds(r) <= {"extraneous", "dup_right"} and "extraneous" in kinds(r)]
    only_ext_strict = [r for r in fail if kinds(r) == {"extraneous"}]
    ext_first = [(r, w) for r in rows for w in r["writes"] if w["first_of_key"] and w["cat"] == "extraneous"]
    out["extraneous_first_of_key"] = {
        "n": len(ext_first),
        "in_failed_traj": sum(1 for r, _ in ext_first if not r["ok"]),
        "in_successful_traj": sum(1 for r, _ in ext_first if r["ok"]),
        "in_traj_where_extraneous_is_only_error": sum(1 for r, _ in ext_first if r in only_ext_strict),
        "in_traj_where_only_extraneous_or_dup_right": sum(1 for r, _ in ext_first if r in only_ext),
        "tools": dict(Counter(w["tool"] for _, w in ext_first).most_common())}
    out["failed_traj_extraneous_only_error"] = {"n_traj": len(only_ext_strict),
                                                "n_tasks": len({r["task"] for r in only_ext_strict}),
                                                "traj": [r["traj"] for r in only_ext_strict]}
    out["failed_traj_no_error_found"] = [r["traj"] for r in fail if not kinds(r)]
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps({"summary": out, "rows": rows}, indent=1, ensure_ascii=False))
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()

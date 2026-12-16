"""Analysis B (Z1, plan session 11-20): first irreversible deviation (FID) and omission-type failure census on E1v2-h0.
CPU only. Same DB replay as tau3_labels (final predicted DB vs gold DB, row by row).

    $TAU/.venv/bin/python scripts/tau3/fid_census.py   -> experiments/tau3-v2/fid_census.json

Definitions (fixed before looking at the results):
  bad rows   = rows where final predicted DB != gold DB (extra: only in predicted; missing: only in gold; mismatch: both)
  responsible call of a bad row = the LAST call that touched it (later calls overwrite earlier effects)
  FID        = the earliest responsible call (a persistent effect that is absent from / wrong in the gold DB)
  classes of a failed run: (a) has an FID; (b) no FID, bad rows untouched by any call (pure omission);
             (c) no FID, max_steps (search loop) with no wrong persistent effect; (x) none of these (label/reward
             inconsistency, e.g. task_080__6b733e57); ACTION-basis tasks (014/033/034) reported apart.
  artifact   = an FID whose bad rows are all in the discoverable-tool tables (extra unlock / give / call records);
             the "no-artifact" variant ignores those rows when picking the FID.
  first wrong write = earliest call that is a gated write (v2_runtime.is_write) and touches a bad row.
  cluster    = (inner tool of the FID, deviation type) for (a); ("omission", first omitted gold tool) for (b);
             ("max_steps", "-") for (c). r_c = share of the 140 runs that call the cluster tool at least once (for
             omissions: share of runs whose task's gold actions use that tool).
"""
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tau3_labels as L  # noqa: E402
import v2_runtime as R  # noqa: E402

HE = HERE.parents[1]
RUN = Path("/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau3-runs/E1v2-h0-diag/2026-11-12__23-01-46")
TOOL_TABLES = {"agent_discoverable_tools", "user_discoverable_tools", "user_discoverable_tool_calls"}


def tool_of(name, args):
    return R.inner_tool(name, args) or name


def analyze(s, task, env_c, ignore_tool_tables=False):
    gold = (task.get("evaluation_criteria") or {}).get("actions") or []
    genv = L._env(task, env_c)
    g_touch = []
    for g in gold:
        b = L.dbdump(genv)
        L._apply(genv, g["name"], g.get("arguments") or {}, g.get("requestor", "assistant"))
        g_touch.append(L.diff(b, L.dbdump(genv)))
    G = L.dbdump(genv)
    env = L._env(task, env_c)
    calls = []
    for i, m in enumerate(s["messages"]):
        if m.get("role") not in ("assistant", "user"):
            continue
        for tc in m.get("tool_calls") or []:
            name, args, req = tc["name"], tc.get("arguments") or {}, tc.get("requestor", m["role"])
            if name == "KB_search":
                continue
            b = L.dbdump(env)
            L._apply(env, name, args, req)
            calls.append({"msg": i, "name": name, "tool": tool_of(name, args), "args": args, "req": req,
                          "write": R.is_write(name, args), "touch": L.diff(b, L.dbdump(env))})
    P = L.dbdump(env)
    bad = L.diff(P, G)
    if ignore_tool_tables:
        bad = {r for r in bad if r[1] not in TOOL_TABLES}
    last = {}
    for j, c in enumerate(calls):
        for r in c["touch"]:
            last[r] = j
    resp = defaultdict(list)
    for r in bad:
        if r in last:
            resp[last[r]].append(r)
    untouched = [r for r in bad if r not in last]

    def dev(r):
        return "extra" if (r in P and r not in G) else ("missing" if (r in G and r not in P) else "mismatch")
    fid = None
    if resp:
        j = min(resp)
        rows = resp[j]
        fid = {"call_idx": j, "msg": calls[j]["msg"], "tool": calls[j]["tool"], "name": calls[j]["name"],
               "args": calls[j]["args"], "is_write": calls[j]["write"],
               "rows": [list(r) for r in rows], "dev": sorted({dev(r) for r in rows}),
               "artifact": all(r[1] in TOOL_TABLES for r in rows)}
    fww = next((j for j, c in enumerate(calls) if c["write"] and set(c["touch"]) & set(bad)), None)
    om = []
    for i, g in enumerate(gold):
        miss = [r for r in g_touch[i] if r in untouched]
        if miss:
            om.append({"gold": i, "tool": tool_of(g["name"], g.get("arguments") or {}), "rows": [list(r) for r in miss]})
    return {"n_bad": len(bad), "fid": fid, "first_wrong_write_idx": fww,
            "first_wrong_write_msg": calls[fww]["msg"] if fww is not None else None,
            "n_untouched_bad": len(untouched), "omissions": om, "n_calls": len(calls),
            "tools_called": sorted({c["tool"] for c in calls})}


def main():
    from tau2.registry import registry
    env_c = registry.get_env_constructor("banking_knowledge")
    tasks = {t["id"]: t for t in json.load(open(L.KB_DIR / "tasks.json"))}
    ov = json.load(open(HE / "experiments/tau3-forkfix/E1v2-h0-orig_override.json"))
    rows = []
    for d in sorted(RUN.glob("task_*")):
        f = d / "agent/tau2_simulation.json"
        if not f.exists():
            continue
        s = json.load(open(f))
        s = s["simulations"][0] if "simulations" in s else s
        t = tasks[s["task_id"]]
        reward = (s.get("reward_info") or {}).get("reward") or 0
        ok = bool(ov.get(d.name, reward >= 1)) if isinstance(ov.get(d.name), (bool, int, float)) else reward >= 1
        basis = (t.get("evaluation_criteria") or {}).get("reward_basis")
        rec = {"traj": d.name, "task": s["task_id"], "ok": ok, "basis": basis, "term": s.get("termination_reason")}
        if basis == ["ACTION"]:
            rec["class"] = "action_basis" if not ok else "success"
            rec["gold_tools"] = sorted({tool_of(g["name"], g.get("arguments") or {})
                                        for g in t["evaluation_criteria"].get("actions") or []})
            rows.append(rec)
            continue
        a = analyze(s, t, env_c)
        b = analyze(s, t, env_c, ignore_tool_tables=True)
        rec.update(a)
        rec["fid_no_artifact"] = b["fid"]
        rec["gold_tools"] = sorted({tool_of(g["name"], g.get("arguments") or {})
                                    for g in t["evaluation_criteria"].get("actions") or []})
        if ok:
            rec["class"] = "success"
        elif a["fid"]:
            rec["class"] = "a_fid"
        elif rec["term"] == "max_steps":
            rec["class"] = "c_maxsteps"
        elif a["n_untouched_bad"] > 0:
            rec["class"] = "b_omission"
        else:
            rec["class"] = "x_inconsistent"
        rows.append(rec)
        print(d.name, ok, rec["class"], (a["fid"] or {}).get("tool"), (a["fid"] or {}).get("dev"), flush=True)
    out = HE / "experiments/tau3-v2/fid_census.json"
    out.write_text(json.dumps(rows, indent=1, default=str))

    F = [r for r in rows if not r["ok"]]
    n = len(F)
    res = {"n_runs": len(rows), "n_failed": n, "classes": dict(Counter(r["class"] for r in F))}
    A = [r for r in F if r["class"] == "a_fid"]
    res["fid_artifact"] = sum(r["fid"]["artifact"] for r in A)
    res["fid_before_first_wrong_write"] = sum(
        1 for r in A if r["first_wrong_write_idx"] is None or r["fid"]["call_idx"] < r["first_wrong_write_idx"])
    res["fid_is_first_wrong_write"] = sum(1 for r in A if r["first_wrong_write_idx"] == r["fid"]["call_idx"])
    res["fid_is_write"] = sum(r["fid"]["is_write"] for r in A)

    def cluster(r, noart=False):
        if r["class"] == "a_fid":
            fid = r["fid_no_artifact"] if noart else r["fid"]
            if fid is None:
                return ("omission", r["omissions"][0]["tool"]) if r.get("omissions") else ("no_fid_after_artifact", "-")
            return (fid["tool"], "+".join(fid["dev"]) + ("[tool-table]" if fid["artifact"] else ""))
        if r["class"] == "b_omission":
            return ("omission", r["omissions"][0]["tool"] if r["omissions"] else "?")
        if r["class"] == "c_maxsteps":
            return ("max_steps", "-")
        return (r["class"], "-")

    def r_c(c):
        if c[0] == "omission":
            return sum(1 for r in rows if c[1] in r.get("gold_tools", [])) / len(rows)
        if c[0] in ("max_steps", "action_basis", "x_inconsistent", "no_fid_after_artifact"):
            return None
        return sum(1 for r in rows if c[0] in r.get("tools_called", [])) / len(rows)
    for tag, noart in (("clusters", False), ("clusters_no_artifact", True)):
        cc = Counter(cluster(r, noart) for r in F)
        top = cc.most_common(5)
        res[tag] = {"top5": [{"cluster": list(k), "n": v, "share": round(v / n, 3),
                              "r_c": None if r_c(k) is None else round(r_c(k), 3)} for k, v in top],
                    "top5_share": round(sum(v for _, v in top) / n, 3), "n_clusters": len(cc)}
    (HE / "experiments/tau3-v2/fid_census_summary.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

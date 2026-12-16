"""Oracle decision-point probe analysis (docs/tau3_oracle_probe_prereg.md). Run after fork_rescore.py on orc-OE, orc-OA.

    $TAU/.venv/bin/python scripts/tau3/oracle_analyze.py [--name orc]   -> experiments/tau3-oracle/analysis.json

Δ_F = mean over failed states of (OE − OA) success; Δ_S = mean over success states of (OE − reused nsfix A0).
CI: two-level bootstrap (tasks, then states), 5000 draws; 95% and 90%.
Adoption (mediator, DB-effect): replay the branch prefix; the first post-fork call that changes an account table
(agent/user discoverable-tool tables excluded) is "adopted" if it matches one of the remaining gold actions at the call
level (same tool, gold arguments equal after normalisation; order-insensitive). Fixed 11-20 before any oracle branch
ran, after a check on existing nsfix A0 branches showed (i) agents legitimately do the remaining actions in another
order and (ii) row-level DB comparison fails on generated ids that depend on earlier calls. If the hint lists no
remaining action: adopted iff no post-fork call changes an account table.
"""
import argparse
import glob
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import forkfix as FF  # noqa: E402
import tau3_labels as L  # noqa: E402

HE = HERE.parents[1]
RUNS = Path("/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau3-runs")
OR = HE / "experiments/tau3-oracle"
SKIP_T = {"agent_discoverable_tools", "user_discoverable_tools"}


def sims(run):
    seen = {}
    for p in sorted(glob.glob(str(RUNS / run / "*/tau2/results.json"))):
        for s in json.load(open(p)).get("simulations", []):
            seen.setdefault(s["task_id"], FF.apply(s, run))
    return seen


def ok(s):
    return float((s.get("reward_info") or {}).get("reward") or 0) >= 1


def acct(d):
    return {r for r in d if r[1] not in SKIP_T}


def _prefix_env(task, env_c, calls, n_prefix):
    env = L._env(task, env_c)
    for i, tc, req in calls:
        if i >= n_prefix:
            break
        if tc["name"] != "KB_search":
            L._apply(env, tc["name"], tc.get("arguments") or {}, req)
    return env


def adoption(s, n_prefix, task, rem, env_c):
    """(adopted, wrote): the first post-fork call that changes an account table has the same account-table effect
    as one of the remaining gold actions (order-insensitive); with no remaining action, adopted iff no post-fork call
    changes an account table."""
    calls = []
    for i, m in enumerate(s["messages"]):
        if m.get("role") not in ("assistant", "user"):
            continue
        for tc in m.get("tool_calls") or []:
            calls.append((i, tc, tc.get("requestor", m["role"])))
    env = _prefix_env(task, env_c, calls, n_prefix)
    base = L.dbdump(env)
    first = None
    for i, tc, req in calls:
        if i < n_prefix or tc["name"] == "KB_search":
            continue
        b = L.dbdump(env)
        L._apply(env, tc["name"], tc.get("arguments") or {}, req)
        if acct(L.diff(b, L.dbdump(env))):
            first = (tc, req)
            break
    if not rem:
        return first is None, first is not None
    if first is None:
        return False, False
    return any(same_call(first[0], g) for g in rem), True


def _norm(v):
    if isinstance(v, bool) or v is None:
        return v
    if isinstance(v, (int, float)):
        return round(float(v), 6)
    if isinstance(v, str):
        t = v.strip()
        try:
            return round(float(t), 6)
        except ValueError:
            return t.lower()
    if isinstance(v, dict):
        return {k: _norm(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_norm(x) for x in v]
    return v


def _unwrap(name, args):
    args = args or {}
    if name in ("call_discoverable_agent_tool", "call_discoverable_user_tool"):
        inner = args.get("arguments")
        if isinstance(inner, str):
            try:
                inner = json.loads(inner)
            except Exception:
                inner = {}
        return args.get("agent_tool_name") or args.get("discoverable_tool_name"), inner or {}
    return name, args


def same_call(tc, g):
    """Call-level match (tau2 action semantics): same tool; every gold argument (or gold compare_args, for plain
    tools) equal after normalisation (numbers as floats, strings stripped and lower-cased; discoverable-tool
    wrappers unwrapped). DB rows are not compared, because generated ids depend on earlier calls."""
    n1, a1 = _unwrap(tc["name"], tc.get("arguments"))
    n2, a2 = _unwrap(g["name"], g.get("arguments"))
    if n1 != n2:
        return False
    keys = g.get("compare_args") if g["name"] not in ("call_discoverable_agent_tool", "call_discoverable_user_tool") \
        and g.get("compare_args") else list(a2)
    return all(_norm(a1.get(k)) == _norm(a2.get(k)) for k in keys)


def boot(rows, stat, rng, B=5000):
    by = defaultdict(list)
    for r in rows:
        by[r["task"]].append(r)
    ks = sorted(by)
    out = []
    for _ in range(B):
        v = []
        for k in rng.choice(ks, len(ks)):
            g = by[k]
            v.extend(g[i] for i in rng.integers(0, len(g), len(g)))
        out.append(stat(v))
    return out


def ci(x, lv):
    q = (1 - lv) / 2 * 100
    return [round(float(np.percentile(x, q)) * 100, 1), round(float(np.percentile(x, 100 - q)) * 100, 1)]


def main(a):
    from tau2.registry import registry
    env_c = registry.get_env_constructor("banking_knowledge")
    tasks = {t["id"]: t for t in json.load(open(L.KB_DIR / "tasks.json"))}
    rng = np.random.default_rng(20261120)
    H = {r["state"]: r for r in json.load(open(OR / "hints.json"))}
    st = json.load(open(OR / "states.json"))
    bt = {t["id"]: len(t["initial_state"]["message_history"]) for t in json.load(open(OR / "run/bt_OE.json"))}
    E, A = sims(f"{a.name}-OE"), sims(f"{a.name}-OA")
    mg = defaultdict(list)
    for r in json.load(open(HE / "experiments/tau3-A2bridge/A0_native_merged.json"))["rows"]:
        mg[r["state"]].append(r["ok"])
    rows, adopt = [], []
    for g in ("failed", "success"):
        for s in st[g]:
            ids = [f"{s}__k{j}" for j in range(a.k)]
            e = [ok(E[i]) for i in ids if i in E]
            z = [ok(A[i]) for i in ids if i in A] if g == "failed" else [bool(x) for x in mg[s]]
            if len(e) < a.k or len(z) < a.k:      # truncation rule: only states with all k branches on both arms
                continue
            task = tasks[H[s]["task"]]
            for arm, D in (("OE", E), ("OA", A)):
                for i in ids:
                    if i in D:
                        ad, wrote = adoption(D[i], bt[i], task, H[s]["remaining"], env_c)
                        adopt.append({"state": s, "group": g, "arm": arm, "branch": i, "adopted": ad, "wrote": wrote,
                                      "ok": ok(D[i]), "term": D[i].get("termination_reason")})
            rows.append({"state": s, "task": H[s]["task"], "group": g, "E": float(np.mean(e)), "A0": float(np.mean(z)),
                         "d": float(np.mean(e)) - float(np.mean(z)), "n_remaining": H[s]["n_remaining"]})
    F = [r for r in rows if r["group"] == "failed"]
    S = [r for r in rows if r["group"] == "success"]

    def mean_d(v):
        return float(np.mean([r["d"] for r in v])) if v else 0.0
    bF, bS = boot(F, mean_d, rng), boot(S, mean_d, rng)
    res = {"n_failed": len(F), "n_success": len(S),
           "delta_F_pp": round(100 * mean_d(F), 1), "delta_F_ci95": ci(bF, .95), "delta_F_ci90": ci(bF, .90),
           "E_F": round(100 * float(np.mean([r["E"] for r in F])), 1), "A0_F": round(100 * float(np.mean([r["A0"] for r in F])), 1),
           "delta_S_pp": round(100 * mean_d(S), 1), "delta_S_ci95": ci(bS, .95), "delta_S_ci90": ci(bS, .90),
           "E_S": round(100 * float(np.mean([r["E"] for r in S])), 1), "A0_S": round(100 * float(np.mean([r["A0"] for r in S])), 1)}
    res["verdict"] = ("detectable" if res["delta_F_pp"] >= 20 and res["delta_F_ci95"][0] > 0 else
                      "below_threshold" if res["delta_F_ci90"][1] < 20 else "uncertain")
    res["harm_check_needed"] = res["delta_S_pp"] <= -20
    for g in ("failed", "success"):
        for arm in ("OE", "OA"):
            x = [r for r in adopt if r["group"] == g and r["arm"] == arm]
            if x:
                res[f"adoption_{g}_{arm}"] = [sum(r["adopted"] for r in x), len(x)]
    xo = [r for r in adopt if r["group"] == "failed" and r["arm"] == "OE"]
    res["failed_OE_decomposition"] = {"adopted_ok": sum(r["adopted"] and r["ok"] for r in xo),
                                      "adopted_fail": sum(r["adopted"] and not r["ok"] for r in xo),
                                      "not_adopted_ok": sum(not r["adopted"] and r["ok"] for r in xo),
                                      "not_adopted_fail": sum(not r["adopted"] and not r["ok"] for r in xo)}
    res["states"] = rows
    res["branches"] = adopt
    (OR / "analysis.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in res.items() if k not in ("states", "branches")}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="orc")
    ap.add_argument("--k", type=int, default=2)
    main(ap.parse_args())

"""Offline trigger replay for v2 edits (docs/tau3_edit_space_v2_draft.md): run a rule's trigger logic (same code as the
compiled workspace, scripts/tau3/v2_runtime.py) over recorded tau2 trajectories. No model calls, $0.

  python v2_replay.py EDIT.json [EDIT2.json ...] [--runs E1v2-h0-diag] [--states STATES.json] [--out OUT.json]

Reports per edit: fire rate per conversation and per write state, split by success / failure; the fired states
(traj, message index, event). With two or more edits: pairwise Jaccard of fired write states (F4).
--states: [{"traj": ..., "msg": i}] list of states (e.g. the right-write states of the harm check): which fire.

Approximation: tau2 records every tool call as its own assistant message, so parallel calls of one model turn look like
several turns; before_model rules are evaluated before every assistant message (over-counts parallel batches).
Fire budgets assume the rule's effect does not change the trajectory (a blocked call is treated as executed).
"""
import argparse
import glob
import json
import sys
from itertools import combinations
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import make_v2_ws as B  # noqa: E402
import v2_runtime as R  # noqa: E402

RUNS = Path("/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau3-runs")


def sims(run):
    for p in sorted(glob.glob(str(RUNS / run / "*/tau2/results.json"))):
        for s in json.load(open(p))["simulations"]:
            yield s


def replay(rule, s):
    """Returns fired events [(msg index, on, tool key)] and write states [(msg index, tool key)]."""
    st = R.State()
    trig = rule["trigger"]
    fired, writes, calls = [], [], {}
    for i, m in enumerate(s["messages"]):
        role = m.get("role")
        if role == "user":
            if m.get("content"):
                st.on_user(m["content"])
            continue
        if role == "tool":
            if m.get("requestor", "assistant") != "assistant" or m.get("id") not in calls:
                continue
            n, a = calls.pop(m["id"])
            st.on_tool_result(n, a, m.get("content") or "")
            if R.trigger_ok(trig, st, "after_tool_result", n, a) and R.may_fire(0, trig, st, n, a):
                fired.append((i, "after_tool_result", R.tool_key(n, a)))
            continue
        if role != "assistant":
            continue
        if R.trigger_ok(trig, st, "before_model") and R.may_fire(0, trig, st):
            fired.append((i, "before_model", ""))
        for tc in m.get("tool_calls") or []:
            if tc.get("requestor", "assistant") != "assistant":
                continue
            n, a = tc.get("name"), tc.get("arguments") or {}
            if R.is_write(n, a):
                writes.append((i, R.tool_key(n, a)))
            if R.trigger_ok(trig, st, "before_tool_call", n, a) and R.may_fire(0, trig, st, n, a):
                fired.append((i, "before_tool_call", R.tool_key(n, a)))
            st.on_tool_call(n, a)
            calls[tc.get("id")] = (n, a)
    return fired, writes


def traj_id(s):
    return f"{s['task_id']}__{s.get('trial', 0)}"


def analyze(rule, runs, states=None):
    per = {"success": [0, 0], "failure": [0, 0]}
    wst = {"success": [0, 0], "failure": [0, 0]}
    fired_writes, fired_states, fired_all = set(), set(), []
    st_idx = {(x["traj"], x["msg"]) for x in states or []}
    st_hit = set()
    for run in runs:
        for s in sims(run):
            ok = ((s.get("reward_info") or {}).get("reward") or 0) >= 1.0
            g = "success" if ok else "failure"
            f, w = replay(rule, s)
            t = traj_id(s)
            per[g][0] += bool(f)
            per[g][1] += 1
            fw = {(i, k) for i, on, k in f if on == "before_tool_call"}
            for i, k in w:
                wst[g][1] += 1
                if (i, k) in fw:
                    wst[g][0] += 1
                    fired_writes.add((t, i))
            for i, on, k in f:
                fired_states.add((t, i))
                fired_all.append({"traj": t, "msg": i, "on": on, "tool": k, "success": ok})
                if (t, i) in st_idx:
                    st_hit.add((t, i))
    out = {"conv_fire_rate": {g: (a / b if b else None, a, b) for g, (a, b) in per.items()},
           "write_state_fire_rate": {g: (a / b if b else None, a, b) for g, (a, b) in wst.items()},
           "n_fired_events": len(fired_all), "fired": fired_all}
    if states is not None:
        out["states_fired"] = [len(st_hit), len(st_idx)]
        out["harm_check_applicable"] = bool(st_hit)
    return out, (fired_writes, fired_states)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("edits", nargs="+")
    ap.add_argument("--runs", nargs="+", default=["E1v2-h0-diag"])
    ap.add_argument("--states")
    ap.add_argument("--out")
    a = ap.parse_args()
    states = json.load(open(a.states)) if a.states else None
    res, sets = {}, {}
    for e in a.edits:
        kind, payload = B.normalize(json.load(open(e)))
        if kind != "rule":
            res[e] = {"kind": kind, "note": "no trigger (fires everywhere or nowhere)"}
            continue
        res[e], sets[e] = analyze(payload, a.runs, states)
        r = res[e]
        print(e, "conv:", {g: v[:1] for g, v in r["conv_fire_rate"].items()},
              "writes:", {g: v[:1] for g, v in r["write_state_fire_rate"].items()},
              "states:", r.get("states_fired"))
    jac = {}
    for x, y in combinations(sets, 2):
        jac[f"{Path(x).stem} | {Path(y).stem}"] = {
            name: (len(sets[x][j] & sets[y][j]) / len(sets[x][j] | sets[y][j]) if sets[x][j] | sets[y][j] else None)
            for j, name in ((0, "write_states"), (1, "all_fired_states"))}
    if jac:
        print("Jaccard:", json.dumps(jac, indent=1))
    if a.out:
        Path(a.out).write_text(json.dumps({"per_edit": res, "jaccard": jac}, indent=1, default=str))


def main_select():
    ap = argparse.ArgumentParser()
    ap.add_argument("--select", action="store_true")
    ap.add_argument("edits", nargs="+")
    ap.add_argument("--tests", default="tests.json", help="D test labels in experiments/tau3-core (tests_fixed.json after nsfix)")
    ap.add_argument("--out")
    a = ap.parse_args()
    sets = state_sets(a.tests)
    print("states:", {g: len(v) for g, v in sets.items()})
    res = {}
    for e in a.edits:
        kind, payload = B.normalize(json.load(open(e)))
        if kind != "rule":
            continue
        rate, diffs = selectivity(payload, sets)
        res[e] = {"rate": rate, "diff_ci": diffs}
        print(Path(e).stem, {g: (round(v[0], 3) if v[0] is not None else None, v[1], v[2]) for g, v in rate.items()})
        print("   wrong - right (point, 95% CI):", diffs)
    if a.out:
        Path(a.out).write_text(json.dumps(res, indent=1))



# ---------------------------------------------------------------------------------------------------------------
# selectivity: does a rule fire at wrong writes rather than at right ones?   python v2_replay.py --select EDIT ...
# ---------------------------------------------------------------------------------------------------------------
ORIG = Path("/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau3-runs/E1v2-h0-diag/2026-11-12__23-01-46")
HE = HERE.parents[1]


def _sim(traj, _c={}):
    if traj not in _c:
        _c[traj] = json.load(open(ORIG / traj / "agent/tau2_simulation.json"))
    return _c[traj]


def state_sets(tests="tests.json"):
    """Wrong / right write states as (traj dir, message index of the write).
    W_D1: debugger attributions whose A is a write (all, and the FORCED A/B 'holds' subset, from experiments/tau3-core/<tests>);
    W_A2 / R_A2: A2 bridge first-write states with the original write wrong / right against gold;
    R_A2ok: right writes inside successful conversations.
    All A2 states are the first call of their tool key (by construction of A2); only R.is_write calls are kept."""
    out = {"W_D1": [], "W_D1_holds": [], "W_A2": [], "R_A2": [], "R_A2ok": []}
    tp = HE / "experiments/tau3-core" / tests
    T = json.load(open(tp)) if tp.exists() else {}
    for l in open(HE / "experiments/tau3-core/D_attr.jsonl"):
        r = json.loads(l)
        i = (r.get("parsed") or {}).get("step")
        traj = Path(r["path"]).parents[1].name
        s = _sim(traj)
        if not isinstance(i, int) or i >= len(s["messages"]):
            continue
        tcs = [t for t in s["messages"][i].get("tool_calls") or [] if t.get("requestor", "assistant") == "assistant"]
        if tcs and R.is_write(tcs[0]["name"], tcs[0].get("arguments") or {}):
            out["W_D1"].append((traj, i))
            if (T.get(traj) or {}).get("verdict") == "holds":
                out["W_D1_holds"].append((traj, i))
    for m in json.load(open(HE / "experiments/tau3-A2bridge/meta.json")):
        traj = m["state"].split("#")[0]
        s = _sim(traj)
        hit = next(((j, tc) for j, x in enumerate(s["messages"]) for tc in x.get("tool_calls") or []
                    if tc.get("id") == m["a0_call_id"]), None)
        # same write definition as the gates (A2 also counted log_verification as a write: excluded here)
        if hit is None or not R.is_write(hit[1]["name"], hit[1].get("arguments") or {}):
            continue
        i = hit[0]
        if m["a0_wrong"]:
            out["W_A2"].append((traj, i))
        else:
            out["R_A2"].append((traj, i))
            if m["orig_ok"]:
                out["R_A2ok"].append((traj, i))
    # R_succ: every write call (any position) in the successful h0 conversations: the natural base of right writes
    out["R_succ"] = []
    for d in sorted(ORIG.glob("task_*")):
        f = d / "agent/tau2_simulation.json"
        if not f.exists():
            continue
        s = _sim(d.name)
        if ((s.get("reward_info") or {}).get("reward") or 0) < 1.0:
            continue
        for j, x in enumerate(s["messages"]):
            if any(tc.get("requestor", "assistant") == "assistant" and R.is_write(tc["name"], tc.get("arguments") or {})
                   for tc in x.get("tool_calls") or []):
                out["R_succ"].append((d.name, j))
    return out


def fired_at(rule, traj, i, _c={}):
    """Did the rule fire right at write message i (before that call, or before the model call that produced it)?"""
    key = (json.dumps(rule, sort_keys=True), traj)
    if key not in _c:
        f, _ = replay(rule, _sim(traj))
        _c[key] = {j for j, on, k in f if on in ("before_tool_call", "before_model")}
    return i in _c[key]


# main: W_D1 vs R_succ (both any position); position-matched (first call of the tool key): W_A2 vs R_A2
def selectivity(rule, sets, pairs=(("W_D1", "R_succ"), ("W_D1_holds", "R_succ"), ("W_A2", "R_A2"), ("W_A2", "R_A2ok")),
                n_boot=5000, seed=0):
    import random
    rng = random.Random(seed)
    hits = {g: [fired_at(rule, t, i) for t, i in v] for g, v in sets.items()}
    rate = {g: (sum(h) / len(h) if h else None, sum(h), len(h)) for g, h in hits.items()}
    diffs = {}
    for w, r in pairs:
        a, b = hits[w], hits[r]
        if not a or not b:
            continue
        d = sum(a) / len(a) - sum(b) / len(b)
        bs = sorted(sum(rng.choices(a, k=len(a))) / len(a) - sum(rng.choices(b, k=len(b))) / len(b) for _ in range(n_boot))
        diffs[f"{w} - {r}"] = (round(d, 3), round(bs[int(0.025 * n_boot)], 3), round(bs[int(0.975 * n_boot)], 3))
    return rate, diffs


if __name__ == "__main__":
    main_select() if "--select" in sys.argv else main()

"""Acceptance test for faithful branches (docs/tau3_core1_prereg.md, addendum 2): the first post-branch executor request
must equal the original run's request at the same state, byte for byte (messages incl. system, tools, params).
For forced-B branches, the part before the forced action must be identical and the forced part must be in native form.
    python nseed_check.py RUN_NAME SEEDS_JSON"""
import glob
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import native_seed as N  # noqa: E402

RUNS = Path("/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau3-runs")


def first_request(trace):
    t = json.load(open(trace))
    S = sorted((s for s in N._spans(t, []) if s["type"] == "LLM"), key=lambda s: s["start_time"])
    return S[0]["inputs"] if S else None


def main(run, seeds_path):
    seeds = json.load(open(seeds_path))
    rows = []
    for d in sorted(glob.glob(str(RUNS / run / "*/task_*"))):
        name = Path(d).name
        tid = "__".join(name.split("__")[:-1])
        if tid not in seeds:
            continue
        tr = Path(d) / "agent/nexau_in_memory_tracer.json"
        if not tr.exists():
            print(json.dumps({"task": tid, "no_agent_turn": True}))
            continue
        f = first_request(tr)
        traj = "__".join(tid.split("__")[:2])
        reqs_full = []
        t = json.load(open(N.ORIG / traj / "agent/nexau_in_memory_tracer.json"))
        S = sorted((s for s in N._spans(t, []) if s["type"] == "LLM"), key=lambda s: s["start_time"])
        reqs_full = [s["inputs"] for s in S]
        nat = seeds[tid]["native"]
        fm = f["messages"]
        body = [m for m in fm if m.get("role") != "system"]
        r = {"task": tid, "ends_with_tool": seeds[tid]["ends_with_tool"], "n_msgs": len(fm)}
        # the seed must be the prefix of what the executor saw (a text-ending seed is followed by the new user turn)
        r["seed_is_prefix"] = body[:len(nat)] == nat
        r["no_placeholder"] = not any("no tool result" in str(m.get("content")) for m in fm)
        exact = next((o for o in reqs_full if [m for m in o["messages"] if m.get("role") != "system"] == nat), None)
        if exact is not None and seeds[tid]["ends_with_tool"]:
            r["byte_identical"] = json.dumps(exact, sort_keys=True) == json.dumps(f, sort_keys=True)
            if not r["byte_identical"]:
                r["diff_keys"] = [k for k in set(exact) | set(f) if exact.get(k) != f.get(k)]
        else:
            o = reqs_full[0]
            r["system_tools_params_identical"] = all(o.get(k) == f.get(k) for k in set(o) | set(f) if k != "messages") \
                and o["messages"][0] == fm[0]
        rows.append(r)
    for r in rows:
        print(json.dumps(r))
    return rows


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])

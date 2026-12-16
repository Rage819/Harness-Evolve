"""Fork-point check (plan request 11-20): when a branch starts at the prefix BEFORE the triggering call, how often does
the regenerated continuation's first write still match the original trigger? $0, from existing branch runs.
  python3 rematch_check.py -> experiments/tau3-DQ/rematch_check.json"""
import glob, json, sys
from collections import Counter, defaultdict
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v2_runtime as R  # noqa: E402
HE = HERE.parents[1]
RUNS = Path("/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau3-runs")


def sims(run):
    for p in glob.glob(str(RUNS / run / "*/tau2/results.json")):
        for s in json.load(open(p))["simulations"]:
            yield s


def first_write(msgs, n):
    for m in msgs[n:]:
        if m.get("role") != "assistant":
            continue
        for tc in m.get("tool_calls") or []:
            if tc.get("requestor", "assistant") == "assistant" and R.is_write(tc["name"], tc.get("arguments") or {}):
                return tc
    return None


def inner_args(n, a):
    if n in ("call_discoverable_agent_tool", "call_discoverable_user_tool"):
        x = a.get("arguments")
        if isinstance(x, str):
            try: x = json.loads(x)
            except Exception: x = {}
        return x if isinstance(x, dict) else {}
    return a


def check(run, bt_path, orig_of):
    bt = {t["id"]: len(t["initial_state"]["message_history"]) for t in json.load(open(bt_path))}
    c = Counter(); per_point = defaultdict(Counter)
    for s in sims(run):
        tid = s["task_id"]
        if tid not in bt:
            continue
        o = orig_of(tid)
        if o is None:
            continue
        oname, oargs, point = o
        fw = first_write(s["messages"], bt[tid])
        k = "no_write" if fw is None else (
            "same_tool" if (R.inner_tool(fw["name"], fw.get("arguments") or {}) or fw["name"]) == oname else "other_tool")
        same_args = fw is not None and k == "same_tool" and inner_args(fw["name"], fw.get("arguments") or {}) == oargs
        c[k] += 1; c["same_args"] += same_args; c["n"] += 1
        per_point[point][k] += 1; per_point[point]["n"] += 1; per_point[point]["same_args"] += same_args
    return c, per_point


def main():
    out = {}
    # oracle: first wrong write states; orig_call = {name: inner/plain tool, args: inner args}
    H = {h["state"]: h for h in json.load(open(HE / "experiments/tau3-oracle/hints.json"))}
    def orc(tid):
        h = H.get(tid.rsplit("__k", 1)[0])
        if not h: return None
        pt = "open_bank" if h["orig_call"]["name"] == "open_bank_account_4821" else "other_first_wrong_write"
        return h["orig_call"]["name"], h["orig_call"]["args"], pt
    for run, arm in (("orc-OA", "OA"), ("orc-OE", "OE")):
        if (RUNS / run).exists():
            c, pp = check(run, HE / f"experiments/tau3-oracle/run/bt_{arm}.json", orc)
            out[run] = {"all": dict(c), "by_point": {k: dict(v) for k, v in pp.items()}}
    # nsfix A0: gated-write states (right writes and wrong writes) from the A2 bridge
    M = {m["branch_id"]: m for m in json.load(open(HE / "experiments/tau3-A2bridge/meta.json"))}
    def nsf(tid):
        m = M.get(tid.rsplit("__k", 1)[0])
        if not m: return None
        a0 = m["a0"] if isinstance(m["a0"], dict) else eval(m["a0"])
        nm = R.inner_tool(a0["name"], a0.get("arguments") or {}) or a0["name"]
        pt = ("open_bank" if nm == "open_bank_account_4821" else "gated_write") + ("_orig_success" if m["orig_ok"] else "_orig_fail")
        return nm, inner_args(a0["name"], a0.get("arguments") or {}), pt
    for run in ("nsfix-A0", "nsfixr-A0"):
        if (RUNS / run).exists():
            c, pp = check(run, HE / "experiments/tau3-nativeseed/run/bt_A0.json", nsf)
            out[run] = {"all": dict(c), "by_point": {k: dict(v) for k, v in pp.items()}}
    (HE / "experiments/tau3-DQ/rematch_check.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

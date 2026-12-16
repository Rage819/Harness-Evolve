"""Fork-point check v2: for each existing no-intervention branch (orc-OA, nsfix-A0, nsfixr-A0) and the oracle hint arm
(orc-OE), compare the ORIGINAL run's first write after the cut with the REGENERATED continuation's first write.
Stratum "immediate": the original next assistant message after the cut issues that write (= the DQ2-2/H4b cut).
  python3 rematch_check2.py -> experiments/tau3-DQ/rematch_check2.json"""
import glob, json, sys
from collections import Counter, defaultdict
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v2_runtime as R  # noqa: E402
import rematch_check as RC  # noqa: E402
HE = HERE.parents[1]
ORIG = Path("/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau3-runs/E1v2-h0-diag/2026-11-12__23-01-46")


def key(tc):
    return R.inner_tool(tc["name"], tc.get("arguments") or {}) or tc["name"]


def orig_msgs(traj, _c={}):
    if traj not in _c:
        s = json.load(open(ORIG / traj / "agent/tau2_simulation.json")); s = s["simulations"][0] if "simulations" in s else s
        _c[traj] = s["messages"]
    return _c[traj]


def main():
    out = {}
    for run, bt in (("orc-OA", "experiments/tau3-oracle/run/bt_OA.json"), ("orc-OE", "experiments/tau3-oracle/run/bt_OE.json"),
                    ("nsfix-A0", "experiments/tau3-nativeseed/run/bt_A0.json"), ("nsfixr-A0", "experiments/tau3-nativeseed/run/bt_A0.json")):
        B = {t["id"]: len(t["initial_state"]["message_history"]) for t in json.load(open(HE / bt))}
        agg = defaultdict(Counter)
        for s in RC.sims(run):
            tid = s["task_id"]
            if tid not in B:
                continue
            n = B[tid]; traj = "__".join(tid.split("__")[:2])
            om = orig_msgs(traj)
            ofw = RC.first_write(om, n)
            if ofw is None:
                continue
            nxt = next((m for m in om[n:] if m.get("role") == "assistant"), None)
            immediate = nxt is not None and any(tc.get("id") == ofw.get("id") for tc in nxt.get("tool_calls") or [])
            stratum = "immediate" if immediate else "earlier_cut"
            obank = key(ofw) == "open_bank_account_4821"
            rfw = RC.first_write(s["messages"], n)
            res = "no_write" if rfw is None else ("same_tool" if key(rfw) == key(ofw) else "other_tool")
            same_args = rfw is not None and res == "same_tool" and RC.inner_args(rfw["name"], rfw.get("arguments") or {}) == RC.inner_args(ofw["name"], ofw.get("arguments") or {})
            for g in (stratum, f"{stratum}|{'open_bank' if obank else 'other'}"):
                agg[g][res] += 1; agg[g]["n"] += 1; agg[g]["same_args"] += same_args
        out[run] = {g: dict(v, same_tool_rate=round(v["same_tool"] / v["n"], 3)) for g, v in sorted(agg.items())}
    (HE / "experiments/tau3-DQ/rematch_check2.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

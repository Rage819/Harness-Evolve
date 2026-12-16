"""DQ v2 revision 1: finalize p for E+m on the merged h0 pool (before any branch). $0, tau2 venv.
p = (r_F,low * c_low) / (r_F,high * c_high)
  c_point  = share of FAILED runs (that reach the trigger) whose trigger call's arguments the replacement changes
             (arg_replace.decide on the DB rebuilt by replaying the recorded calls) - all pools incl. DQ2-1;
  r_F,point = share of ALL runs that reach the trigger and fail - representative pools only (E1v2-h0 diag + tau3-AHE
             iteration 1 + h0-evo-s301; DQ2-1 ran only open_bank cluster tasks, so it is excluded from r).
    python p_finalize.py -> experiments/tau3-DQ/p_final.json"""
import json, sys
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import arg_replace as AR  # noqa: E402
import tau3_labels as L  # noqa: E402
import h4b_build as B  # noqa: E402
HE = HERE.parents[1]
POINTS = {"low": {"inner_tool": "open_bank_account_4821"}, "high": {"first_gated_write": True}}


def main():
    from tau2.registry import registry
    env_c = registry.get_env_constructor("banking_knowledge")
    tasks = {t["id"]: t for t in json.load(open(L.KB_DIR / "tasks.json"))}
    test = set(json.load(open(HE / "experiments/tau3-split/split.json"))["test"])
    agg = {pt: {"rep_runs": 0, "rep_reach_fail": 0, "fail_reach": 0, "fail_changed": 0, "succ_reach": 0, "succ_changed": 0}
           for pt in POINTS}
    for d, s, ok in B.runs():
        if s["task_id"] in test:
            continue
        rep = "dq21" not in str(d)
        t = tasks[s["task_id"]]
        for pt, cfg in POINTS.items():
            A = agg[pt]
            A["rep_runs"] += rep
            env = L._env(t, env_c); nw = 0; first = None
            for m in s["messages"]:
                if m.get("role") not in ("assistant", "user") or first is not None:
                    continue
                for tc in m.get("tool_calls") or []:
                    n, a, req = tc["name"], tc.get("arguments") or {}, tc.get("requestor", m["role"])
                    if n == "KB_search":
                        continue
                    if req == "assistant" and AR.triggers(cfg, n, a, nw):
                        _, rec = AR.decide(n, a, L.dbdump(env), t, env_c)
                        first = bool(rec.get("changed"))
                        break
                    if AR.R.is_write(n, a):
                        nw += 1
                    L._apply(env, n, a, req)
            if first is None:
                continue
            if ok:
                A["succ_reach"] += 1; A["succ_changed"] += first
            else:
                A["fail_reach"] += 1; A["fail_changed"] += first; A["rep_reach_fail"] += rep
    out = {}
    for pt, A in agg.items():
        out[pt] = dict(A, c=A["fail_changed"] / max(1, A["fail_reach"]), r_F=A["rep_reach_fail"] / max(1, A["rep_runs"]))
    p = (out["low"]["r_F"] * out["low"]["c"]) / (out["high"]["r_F"] * out["high"]["c"])
    res = {"points": out, "p_Em": round(p, 4), "p_prelim_rev1": 0.437,
           "note": "c over all pools (incl. DQ2-1); r_F over representative pools only; first trigger call per run"}
    (HE / "experiments/tau3-DQ/p_final.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

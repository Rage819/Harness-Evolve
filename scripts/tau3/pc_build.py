"""Branch tasks + native seeds for the positive control (docs/tau3_positive_control_prereg.md); no LLM calls.

  python pc_build.py [--k 4]   -> experiments/tau3-pc/run/{bt,seeds}_{P1,P5}.json + plan.json

Branch point = right before the tau2 assistant message that issues the triggering call (trigger_states.json). If
that prefix is not representable in the executor's native messages (the call sits inside a parallel batch), the cut
moves back to the start of that batch. E and A0 arms use the same tasks and seeds (only the workspace differs), so one
bt / seeds file per candidate serves both arms. Branch ids: <traj>__<cand>__k<j>.
"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import native_seed as N  # noqa: E402

HE = HERE.parents[1]
PC = HE / "experiments/tau3-pc"
KB_DIR = Path("/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau2-bench/data/tau2/domains/banking_knowledge")


def clean(m):
    return {k: v for k, v in m.items() if k not in ("turn_idx", "timestamp")}


def main(a):
    from tau2.data_model.tasks import Task
    tasks = {t["id"]: t for t in json.load(open(KB_DIR / "tasks.json"))}
    ts = json.load(open(PC / "trigger_states.json"))
    out = PC / "run"
    out.mkdir(parents=True, exist_ok=True)
    plan = {}
    for cand, key in (("P1", "P1"), ("P5", "P5_sample")):
        bt, seeds, skipped, moved = [], {}, [], 0
        for st in ts[key]:
            msgs = N.orig_msgs(st["traj"])
            reqs = N.requests(N.ORIG / st["traj"])
            n = st["msg"]
            nat = N.native_prefix(reqs, msgs, n)
            n0 = n
            while nat is None and n > 0 and msgs[n - 1].get("role") in ("assistant", "tool") and n0 - n < 12:
                n -= 1
                nat = N.native_prefix(reqs, msgs, n)
            if nat is None:
                skipped.append(st["traj"])
                continue
            moved += n != n0
            hist = [clean(m) for m in msgs[:n]]
            for j in range(a.k):
                tk = json.loads(json.dumps(tasks[st["task"]]))
                tk["id"] = f"{st['traj']}__{cand}__k{j}"
                tk["initial_state"] = dict(tk.get("initial_state") or {}, message_history=hist)
                Task.model_validate(tk)
                bt.append(tk)
                seeds[tk["id"]] = {"native": nat, "ends_with_tool": bool(hist) and hist[-1]["role"] == "tool"}
        # interleave replicates of different states (avoid k copies of one long state occupying all slots),
        # shortest prefix first
        L = {t["id"]: len(json.dumps(t["initial_state"]["message_history"])) for t in bt}
        bt.sort(key=lambda t: (int(t["id"].rsplit("__k", 1)[1]), L[t["id"]]))
        (out / f"bt_{cand}.json").write_text(json.dumps(bt, ensure_ascii=False))
        (out / f"seeds_{cand}.json").write_text(json.dumps(seeds, ensure_ascii=False))
        plan[cand] = {"states": len(ts[key]) - len(skipped), "branches_per_arm": len(bt), "skipped": skipped,
                      "cut_moved_back": moved,
                      "prefix_chars_median": sorted(L.values())[len(L) // 2] if L else None,
                      "prefix_gt_600k": sum(1 for v in L.values() if v > 600_000) // a.k}
    (out / "plan.json").write_text(json.dumps(plan, indent=1))
    print(json.dumps(plan, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--k", type=int, default=4)
    main(ap.parse_args())

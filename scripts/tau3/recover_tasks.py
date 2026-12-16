"""Recoverable space along luck failures (docs/tau3_recoverable_prereg.md).
For the 20 luck failures (and 6 robust-failure controls) of L1 (experiments/tau3-loopSD/samples.jsonl), branch the
original E1v2-h0 trajectory at a few cuts and continue live (seed harness) k times:
  A1  just after the 1st user message (the agent acts next)
  B1  just before the 2nd user message (the user acts next: the agent's whole first block is kept)
  A2  just after the 2nd user message
  C   just before the first commit (assistant message holding the first agent write other than log_verification);
      no commit in the trajectory -> just after the last user message
Identical cuts are merged (first name kept). Controls get A1 and C only.
Writes experiments/tau3-recover/bt_V.json (tau2 Task dicts, id = <traj>__<cut>__k<i>) and meta.json.
Run with the tau2 venv:  $TAU/.venv/bin/python scripts/tau3/recover_tasks.py"""
import json
import random
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import annotate_failures as AF  # noqa: E402
import write_probe as W  # noqa: E402

HE = HERE.parents[1]
OUT = HE / "experiments/tau3-recover"
K = 3
N_CTRL = 6
SEED = 20261118


def cuts(M):
    """User turns = maximal runs of user messages and the user's own tool results (users have tools in banking).
    A_j cuts just before the first assistant message after user turn j starts, so the agent always acts next and
    a user tool call is never left without its result. B1 cuts at the start of user turn 2."""
    us = [i for i, m in enumerate(M) if m.get("role") == "user"
          and next((p.get("role") for p in reversed(M[:i]) if p.get("role") != "tool"), None) != "user"]
    nxt_a = lambda i: next((j for j in range(i, len(M)) if M[j].get("role") == "assistant"), None)  # noqa: E731
    cw = next((i for i, m in enumerate(M) if m.get("role") == "assistant"
               and any(W.is_agent_write(c) and c.get("name") != "log_verification" for c in AF._calls(m))), None)
    c = {"A1": nxt_a(us[0])}
    if len(us) > 1:
        c["B1"] = us[1]
        c["A2"] = nxt_a(us[1])
    if cw is not None:
        c["C"] = cw
    else:
        # no commit: the agent's last chance before the user leaves (a final user message ends the episode, so
        # cutting after it would score 0 by construction); a max-steps trajectory: the last user turn
        last = us[-2] if M[-1].get("role") == "user" and len(us) > 1 else us[-1]
        c["C"] = nxt_a(last)
    c = {k: v for k, v in c.items() if v is not None}
    out, seen = {}, set()
    for k, v in c.items():
        if v not in seen:
            seen.add(v)
            out[k] = v
    return out, cw, us, c


def main():
    from tau2.registry import registry
    from tau2.data_model.tasks import Task
    tasks = {t.id: t for t in registry.get_tasks_loader("banking_knowledge")()}
    L = [json.loads(l) for l in open(HE / "experiments/tau3-loopSD/samples.jsonl")]
    luck = [x for x in L if x["kind"] == "luck"]
    rob = [x for x in L if x["kind"] == "robust"]
    rng = random.Random(SEED)
    rng.shuffle(rob)
    ctrl, seen_t = [], set()
    for x in rob:
        if x["task"] not in seen_t and len(ctrl) < N_CTRL:
            seen_t.add(x["task"])
            ctrl.append(x)
    OUT.mkdir(parents=True, exist_ok=True)
    bt, meta = [], []
    clean = lambda m: {k: v for k, v in m.items() if k not in ("turn_idx", "timestamp")}  # noqa: E731
    for kind, xs in (("luck", luck), ("robust", ctrl)):
        for x in xs:
            s = json.loads(Path(x["path"]).read_text())
            M = s["messages"]
            cs, cw, us, raw = cuts(M)
            if kind == "robust":
                cs = {k: v for k, v in cs.items() if k in ("A1", "C")}
            traj = Path(x["path"]).parents[1].name
            for name, i in cs.items():
                hist = [clean(m) for m in M[:i]]
                for r in range(K):
                    t = tasks[s["task_id"]].model_dump(mode="json")
                    t["id"] = f"{traj}__{name}__k{r}"
                    t["initial_state"] = dict(t.get("initial_state") or {}, message_history=hist)
                    Task.model_validate(t)
                    bt.append(t)
            meta.append({"traj": traj, "kind": kind, "task": s["task_id"], "trial": s["trial"],
                         "task_success_rate": x["task_success_rate"], "cuts": cs, "cuts_raw": raw, "commit_idx": cw,
                         "user_idx": us, "n_msgs": len(M),
                         "users_between_A2_C": sum(cs.get("A2", 10**9) <= u < cs.get("C", -1) for u in us)})
    (OUT / "bt_V.json").write_text(json.dumps(bt, ensure_ascii=False))
    (OUT / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    from collections import Counter
    print(len(bt), "rollouts;", Counter(m["kind"] for m in meta),
          "cuts", Counter(k for m in meta for k in m["cuts"]),
          "last roles", Counter(json.loads(json.dumps(b["initial_state"]["message_history"][-1]))["role"] for b in bt))


if __name__ == "__main__":
    main()

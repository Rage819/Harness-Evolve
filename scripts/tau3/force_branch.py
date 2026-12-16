"""Forced-action branching for the D test of the research plan (force A vs B at the same state s, then resample).

    forced_history(task_id, messages, i, action) -> message_history (list of dicts) for tau2's
    initial_state.message_history, ending just after the forced action, so the run continues from there.

- `messages`: the original trajectory (tau2 simulation messages, dicts).
- `i`: index of the assistant message at state s (the original action A). The history keeps messages[:i].
- `action`:
    {"orig": True}                        -> A: keep the original assistant message i and its tool results
    {"tool_calls": [{"name", "arguments"}]} -> B: an agent tool call; each result is computed by the real
                                             environment replayed to state s (mutations applied in order)
    {"content": "text"}                   -> B: a text reply to the user (the user acts next)

Tool results for B come from tau2's own environment: set_state() replays the prefix (and checks that the
recorded results of mutating calls match), then get_response() executes the forced call. So the branch's DB
state is exactly what the live environment would hold after B.
Run with the tau2 venv.  Self-test:  $TAU/.venv/bin/python scripts/tau3/force_branch.py --selftest
"""
import json
import sys
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
HE = HERE.parents[1]

_TASKS = None


def _tasks():
    global _TASKS
    if _TASKS is None:
        from tau2.registry import registry
        _TASKS = {t.id: t for t in registry.get_tasks_loader("banking_knowledge")()}
    return _TASKS


def clean(m):
    return {k: v for k, v in m.items() if k not in ("turn_idx", "timestamp")}


def _env_at(task_id, prefix):
    """The banking environment replayed to the end of `prefix` (bm25 retrieval, as in our runs)."""
    from tau2.data_model.tasks import Task
    from tau2.domains.banking_knowledge.environment import get_environment
    t = _tasks()[task_id].model_dump(mode="json")
    t["initial_state"] = dict(t.get("initial_state") or {}, message_history=prefix)
    task = Task.model_validate(t)
    env = get_environment(retrieval_variant="bm25", task=task)
    st = task.initial_state
    env.set_state(st.initialization_data, st.initialization_actions, st.message_history or [])
    return env


def forced_history(task_id, messages, i, action):
    M = [clean(m) for m in messages]
    assert M[i].get("role") == "assistant", f"message {i} is {M[i].get('role')}, not assistant"
    prefix = M[:i]
    if action.get("orig"):
        j = i + 1
        while j < len(M) and M[j].get("role") == "tool":
            j += 1
        return M[:j]
    if "content" in action:
        return prefix + [{"role": "assistant", "content": action["content"]}]
    from tau2.data_model.message import ToolCall
    env = _env_at(task_id, prefix)
    calls, results = [], []
    for c in action["tool_calls"]:
        tc = ToolCall(id=f"forced_{uuid.uuid4().hex[:10]}", name=c["name"], arguments=c.get("arguments") or {},
                      requestor="assistant")
        tm = env.get_response(tc)  # executes and mutates the env, so later forced calls see the effect
        calls.append(tc.model_dump(mode="json"))
        results.append(tm.model_dump(mode="json"))
    return prefix + [{"role": "assistant", "content": None, "tool_calls": calls}] + [clean(r) for r in results]


def validate(task_id, hist):
    """The history must pass tau2's own replay (what a branch run does first)."""
    _env_at(task_id, hist)
    return True


def _selftest():
    """On the 20 L1 luck failures: at the first commit, force A (orig) and force B = the same write with the
    original arguments (must reproduce the recorded tool result) and B = transfer_to_human_agents; validate all."""
    import annotate_failures as AF
    import write_probe as W
    L = [json.loads(l) for l in open(HE / "experiments/tau3-loopSD/samples.jsonl")]
    n_ok = n_same = n = 0
    for x in L:
        if x["kind"] != "luck":
            continue
        s = json.loads(Path(x["path"]).read_text())
        M = s["messages"]
        cw = next((k for k, m in enumerate(M) if m.get("role") == "assistant"
                   and any(W.is_agent_write(c) and c.get("name") != "log_verification" for c in AF._calls(m))), None)
        if cw is None:
            continue
        n += 1
        hA = forced_history(s["task_id"], M, cw, {"orig": True})
        validate(s["task_id"], hA)
        c0 = next(c for c in AF._calls(M[cw]) if W.is_agent_write(c))
        args = c0.get("arguments")
        args = json.loads(args) if isinstance(args, str) else args
        hB = forced_history(s["task_id"], M, cw, {"tool_calls": [{"name": c0["name"], "arguments": args}]})
        validate(s["task_id"], hB)
        orig_res = next((m.get("content") for m in M[cw + 1:] if m.get("role") == "tool"
                         and m.get("id") == c0.get("id")), None)
        n_same += int(orig_res is not None and str(hB[-1]["content"]).strip() == str(orig_res).strip())
        hT = forced_history(s["task_id"], M, cw, {"tool_calls": [{"name": "transfer_to_human_agents",
                                                                  "arguments": {"summary": "forced test"}}]})
        validate(s["task_id"], hT)
        n_ok += 1
    print(f"commit states {n}; A/B/transfer histories valid {n_ok}/{n}; "
          f"re-executed original write reproduces the recorded result {n_same}/{n}")


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        _selftest()

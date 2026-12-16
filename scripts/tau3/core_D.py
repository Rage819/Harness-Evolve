"""Core-hypothesis experiment, D step (docs/tau3_core_design_draft.md): a Haiku debugger gives an EXECUTABLE
attribution for one failed trajectory: the assistant message index s where the agent acted wrongly, what it did
(A) and the concrete alternative B (tool calls or a reply), so force_branch.py can test A vs B.
  python core_D.py attribute --paths <tau2_simulation.json ...> [--out experiments/tau3-core/D_attr.jsonl]
  python core_D.py check     [--out ...]   # does every B build a valid forced history?  (tau2 venv)"""
import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
HE = HERE.parents[1]
OUT = HE / "experiments/tau3-core"

PROMPT = """You are the debugger in an automated harness-evolution loop for a bank customer-service agent
(tau2-bench banking_knowledge). Below is ONE failed conversation of the agent and the evaluator's output.
Messages are numbered [#i].

EVALUATOR OUTPUT
{evalout}

CONVERSATION (tool results truncated)
{conv}

Find the ONE agent decision that caused this failure and say what the agent should have done instead, as a
concrete action that could be executed at that exact point. Answer ONLY with JSON:
{{"root_cause": "<2-3 sentences>",
  "step": <the index i of the ASSISTANT message [#i] holding the wrong decision>,
  "did": "<what the agent did there (A)>",
  "should": {{"tool_calls": [{{"name": "<tool>", "arguments": {{...}}}}]}} OR {{"content": "<reply to the customer>"}},
  "why_should": "<1-2 sentences>",
  "confidence": <0-1>}}"""


def render(s):
    lines = []
    for i, m in enumerate(s["messages"]):
        role = m.get("role")
        c = m.get("content") or ""
        if not isinstance(c, str):
            c = json.dumps(c)
        lim = 800 if role == "tool" else 1500
        if c:
            lines.append(f"[#{i}] [{role}] {c[:lim]}" + (" …" if len(c) > lim else ""))
        for t in m.get("tool_calls") or []:
            lines.append(f"[#{i}] [{role} -> tool] {t.get('name')}("
                         f"{json.dumps(t.get('arguments'), ensure_ascii=False)[:600]})")
    return "\n".join(lines)


def attribute(a):
    from loop_S_to_D import evalout
    from loop_story3 import call
    from loop_story_probe import parse
    OUT.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["path"] for l in open(a.out)} if Path(a.out).exists() else set()
    with open(a.out, "a") as f:
        for p in a.paths:
            if p in done:
                continue
            s = json.loads(Path(p).read_text())
            text, usage = call(PROMPT.format(evalout=evalout(s), conv=render(s)), a.model)
            f.write(json.dumps({"path": p, "task": s["task_id"], "trial": s.get("trial"), "model": a.model,
                                "parsed": parse(text), "raw": text, "usage": usage}, ensure_ascii=False) + "\n")
            f.flush()
            print(p, "ok", flush=True)


def check(a):
    """Build A and B histories for every attribution; report what fails (no rollouts)."""
    import force_branch as FB
    from collections import Counter
    st = Counter()
    for l in open(a.out):
        r = json.loads(l)
        d = r["parsed"]
        if not d or not isinstance(d.get("step"), int) or not isinstance(d.get("should"), dict):
            st["unparsed"] += 1
            continue
        M = json.loads(Path(r["path"]).read_text())["messages"]
        i = d["step"]
        if not (0 <= i < len(M)) or M[i].get("role") != "assistant":
            st["step_not_assistant"] += 1
            continue
        try:
            FB.validate(r["task"], FB.forced_history(r["task"], M, i, {"orig": True}))
            FB.validate(r["task"], FB.forced_history(r["task"], M, i, d["should"]))
            st["ok_" + ("tool" if "tool_calls" in d["should"] else "text")] += 1
        except Exception as e:  # noqa: BLE001
            st["build_error"] += 1
            print(r["path"], repr(e)[:200])
    print(dict(st))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["attribute", "check"])
    ap.add_argument("--paths", nargs="*", default=[])
    ap.add_argument("--model", default="claude-haiku-5-5")
    ap.add_argument("--out", default=str(OUT / "D_attr_smoke.jsonl"))
    a = ap.parse_args()
    {"attribute": attribute, "check": check}[a.cmd](a)

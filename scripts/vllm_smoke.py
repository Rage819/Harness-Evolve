#!/usr/bin/env python3
"""Smoke test of a local vLLM server for the host-side executor (run by pbs/vllm_eval.pbs with SMOKE=1).

    python scripts/vllm_smoke.py --model gpt-oss-20b [--checks responses,chat,speed] [--base http://127.0.0.1:8000/v1]

Checks the request shapes the NexAU executor can use, each with one function tool the model has to
call: chat completions (what the executor uses with vLLM) and, for models that support it, the
Responses API; optionally that thinking_token_budget caps the reasoning. Then measures single-stream
decode speed on a long answer; speed2 runs two such requests at once, prefill times a ~30k-token prompt.
Reads the key from VLLM_API_KEY. Prints one line per check; exits 1 if a
selected check fails.
"""

import argparse
import json
import os
import sys
import time
import urllib.request

TOOL = {"name": "run_shell_command", "description": "Run a bash command and return its output.",
        "parameters": {"type": "object", "properties": {"command": {"type": "string"}}, "required": ["command"]}}
ASK = "List the files in /app using the shell tool. Call the tool; do not answer in prose."


def post(base: str, path: str, body: dict) -> tuple[dict, float]:
    req = urllib.request.Request(base + path, data=json.dumps(body).encode(), method="POST",
                                 headers={"Content-Type": "application/json",
                                          "Authorization": f"Bearer {os.environ['VLLM_API_KEY']}"})
    t = time.time()
    with urllib.request.urlopen(req, timeout=600) as r:
        return json.load(r), time.time() - t


def check_responses(a: argparse.Namespace) -> bool:
    r, dt = post(a.base, "/responses", {"model": a.model, "input": ASK, "reasoning": {"effort": "medium"},
                                        "tools": [{"type": "function", **TOOL}], "max_output_tokens": 2048})
    calls = [o for o in r.get("output", []) if o.get("type") == "function_call"]
    print(f"responses: {len(calls)} function call(s) {[c.get('arguments') for c in calls]} in {dt:.1f}s, "
          f"usage {r.get('usage')}")
    return bool(calls)


def check_chat(a: argparse.Namespace) -> bool:
    r, dt = post(a.base, "/chat/completions", {"model": a.model, "messages": [{"role": "user", "content": ASK}],
                                               "tools": [{"type": "function", "function": TOOL}],
                                               "reasoning_effort": "medium", "max_tokens": a.max_tokens})
    calls = r["choices"][0]["message"].get("tool_calls") or []
    text = r["choices"][0]["message"].get("content") or ""
    if "</think>" in text:
        print(f"chat: reply text keeps the thinking ({len(text.split('</think>')[0])} chars before </think>)")
    print(f"chat: {len(calls)} tool call(s) {[c['function']['arguments'] for c in calls]} in {dt:.1f}s, "
          f"usage {r.get('usage')}")
    return bool(calls)


def check_budget(a: argparse.Namespace) -> bool:
    """thinking_token_budget is accepted and caps the reasoning (needs the server's reasoning parser)."""
    budget = 256
    r, dt = post(a.base, "/chat/completions", {
        "model": a.model, "max_tokens": 4096, "thinking_token_budget": budget,
        "messages": [{"role": "user", "content": "How many positive integers below 10000 have digits that sum to 20? "
                                                 "Reason it through carefully, then give the number."}]})
    used = ((r.get("usage") or {}).get("completion_tokens_details") or {}).get("reasoning_tokens")
    print(f"budget: thinking_token_budget={budget} -> reasoning_tokens={used}, "
          f"completion_tokens={r['usage']['completion_tokens']} in {dt:.1f}s")
    return used is not None and used <= budget + 32


def check_speed(a: argparse.Namespace) -> bool:
    r, dt = post(a.base, "/chat/completions", {"model": a.model, "max_tokens": 2000, "reasoning_effort": "low",
                                               "messages": [{"role": "user", "content":
                                                             "Write a 1500-word explanation of how TCP congestion control works."}]})
    n = r["usage"]["completion_tokens"]
    print(f"speed: {n} tokens in {dt:.1f}s = {n / dt:.0f} tok/s (single stream, includes prefill)")
    return True


def check_thinkclose(a: argparse.Namespace) -> bool:
    """MiniMax append-think: a non-streaming reply with a tool call must keep the closing </think> in its text
    (the streamed path drops it), so the history the model sees separates thinking from the reply."""
    r, dt = post(a.base, "/chat/completions", {"model": a.model, "messages": [{"role": "user", "content": ASK}],
                                               "tools": [{"type": "function", "function": TOOL}],
                                               "max_tokens": a.max_tokens, "stream": False})
    msg = r["choices"][0]["message"]
    text, calls = msg.get("content") or "", msg.get("tool_calls") or []
    ok = text.startswith("<think>") and "</think>" in text and bool(calls)
    print(f"thinkclose: starts <think> {text.startswith('<think>')}, has </think> {'</think>' in text}, "
          f"{len(calls)} tool call(s), reasoning field {bool(msg.get('reasoning') or msg.get('reasoning_content'))} "
          f"in {dt:.1f}s; text head {text[:80]!r}")
    return ok


def check_reasonsplit(a: argparse.Namespace) -> bool:
    """MiniMax with the minimax_m2 reasoning parser: a streamed reply with a tool call has its thinking in the
    reasoning field (not in the text), and a second turn that sends that thinking back as reasoning_content (what
    NexAU does) is accepted."""
    import urllib.request as ur
    body = {"model": a.model, "messages": [{"role": "user", "content": ASK}], "max_tokens": a.max_tokens,
            "tools": [{"type": "function", "function": TOOL}], "stream": True}
    req = ur.Request(a.base + "/chat/completions", data=json.dumps(body).encode(), method="POST",
                     headers={"Content-Type": "application/json", "Authorization": f"Bearer {os.environ['VLLM_API_KEY']}"})
    reasoning, text, args, name = "", "", "", None
    with ur.urlopen(req, timeout=600) as r:
        for line in r:
            line = line.decode().strip()
            if not line.startswith("data: ") or line == "data: [DONE]":
                continue
            ch = json.loads(line[6:])["choices"]
            if not ch:
                continue
            d = ch[0].get("delta") or {}
            reasoning += d.get("reasoning") or d.get("reasoning_content") or ""
            text += d.get("content") or ""
            for tc in d.get("tool_calls") or []:
                name = name or (tc.get("function") or {}).get("name")
                args += (tc.get("function") or {}).get("arguments") or ""
    ok1 = bool(reasoning) and "<think>" not in text and "</think>" not in text and name is not None
    print(f"reasonsplit: streamed reasoning {len(reasoning)} chars, text {text[:60]!r}, tool {name} {args!r}")
    msgs = [{"role": "user", "content": ASK},
            {"role": "assistant", "content": text, "reasoning_content": reasoning,
             "tool_calls": [{"id": "c1", "type": "function", "function": {"name": name or "run_shell_command", "arguments": args or "{}"}}]},
            {"role": "tool", "tool_call_id": "c1", "content": "a.txt\nb.txt"}]
    r2, dt = post(a.base, "/chat/completions", {"model": a.model, "messages": msgs, "max_tokens": a.max_tokens,
                                                "tools": [{"type": "function", "function": TOOL}]})
    m2 = r2["choices"][0]["message"]
    print(f"reasonsplit: second turn with reasoning_content accepted in {dt:.1f}s, reasoning "
          f"{len(m2.get('reasoning') or m2.get('reasoning_content') or '')} chars, text {(m2.get('content') or '')[:60]!r}")
    return ok1


def check_speed2(a: argparse.Namespace) -> bool:
    """Two long answers at once: per-stream and total decode speed, as with two concurrent agents."""
    import concurrent.futures as cf
    body = {"model": a.model, "max_tokens": 2000, "messages": [{"role": "user", "content":
            "Write a 1500-word explanation of how TCP congestion control works."}]}
    t = time.time()
    with cf.ThreadPoolExecutor(2) as ex:
        rs = list(ex.map(lambda _: post(a.base, "/chat/completions", body), range(2)))
    total = sum(r["usage"]["completion_tokens"] for r, _ in rs)
    print(f"speed2: per stream {[round(r['usage']['completion_tokens'] / d) for r, d in rs]} tok/s, "
          f"total {total / (time.time() - t):.0f} tok/s")
    return True


def check_prefill(a: argparse.Namespace) -> bool:
    """Time to first token on a ~30k-token prompt (an agent's history late in a run)."""
    filler = " ".join(f"line {i}: the quick brown fox jumps over the lazy dog." for i in range(2600))
    r, dt = post(a.base, "/chat/completions", {"model": a.model, "max_tokens": 1, "messages": [
        {"role": "user", "content": filler + "\nReply with OK."}]})
    print(f"prefill: {r['usage']['prompt_tokens']} prompt tokens in {dt:.1f}s = "
          f"{r['usage']['prompt_tokens'] / dt:.0f} tok/s")
    return True


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--base", default="http://127.0.0.1:8000/v1")
    ap.add_argument("--checks", default="responses,chat,speed",
                    help="comma-separated: responses, chat, budget, speed, speed2, prefill, thinkclose, reasonsplit")
    ap.add_argument("--max-tokens", type=int, default=2048, help="reply cap for the tool-call checks")
    a = ap.parse_args()
    ok = True
    for name in a.checks.split(","):
        try:
            ok &= {"responses": check_responses, "chat": check_chat, "budget": check_budget,
                   "speed": check_speed, "speed2": check_speed2, "prefill": check_prefill,
                   "thinkclose": check_thinkclose, "reasonsplit": check_reasonsplit}[name](a)
        except Exception as e:  # noqa: BLE001 - report and continue with the next check
            print(f"{name}: FAILED {e!r}")
            ok = False
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()

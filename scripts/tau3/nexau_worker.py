"""Run a harness's NexAU agent for one τ³ episode, in its own interpreter (the nexau-host venv).

Started by scripts/tau3/bridge.py with two pipe fds in TAU3_RPC_READ_FD / TAU3_RPC_WRITE_FD. The workspace is a
per-episode copy, so harness modules (tools/, middleware) never leak between episodes or harness versions.
Each customer turn is one agent.run(); NexAU keeps the history between runs. Tool wrappers in the workspace call
tau3_rpc.invoke, which round-trips to the controller. At exit the InMemoryTracer is written to the trace dir as
nexau_in_memory_tracer.json and nexau_in_memory_tracer.cleaned.json (the format AHE's debugger reads).
Adapted from Life-Harness integrations/ahe-native/ahe_native/nexau_worker.py (no chroot: NSCC has no root).
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def write_json(path, value):
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, default=str))
    tmp.replace(path)


PRE_HISTORY = []  # tau2's opening messages (its greeting) that the first run got as history


def merge_turns(raw, extract, pre_history):
    """One cleaned trace for the whole episode.

    NexAU writes one root span per agent.run() (one per customer turn) and the converter keeps only the first,
    so convert each root span on its own and concatenate in time order: the system prompt once, the opening
    history, then each turn's customer message and the agent's messages.
    """
    spans = raw if isinstance(raw, list) else [raw]
    spans = sorted(spans, key=lambda s: float(s.get("start_time") or 0) if isinstance(s, dict) else 0)
    merged, msgs = None, []
    tokens = 0
    latency = 0.0
    for i, span in enumerate(spans):
        c = extract([span], include_system_prompt_message=True, include_user_message=True,
                    capture_errors=True, jsonable_output=True)
        turn = c.get("messages") or []
        if merged is None:
            merged = c
            sys_msgs = [m for m in turn if m.get("role") == "system"]
            msgs.extend(sys_msgs[:1])
            msgs.extend({"role": m["role"], "content": m.get("content") or "", "tool_calls": [],
                         "note": "opening message from the benchmark (given to the agent as history)"}
                        for m in pre_history if m.get("role") in ("assistant", "user"))
        msgs.extend(m for m in turn if m.get("role") != "system")
        tokens += int(c.get("total_tokens") or 0) if str(c.get("total_tokens") or "0").isdigit() else 0
        try:
            latency += float(c.get("latency") or 0)
        except (TypeError, ValueError):
            pass
    if merged is None:
        return {"messages": []}
    merged["messages"] = msgs
    merged["messages_count"] = len(msgs)
    merged["customer_turns"] = len(spans)
    if tokens:
        merged["total_tokens"] = tokens
    if latency:
        merged["latency"] = latency
    return merged


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workspace", type=Path, required=True)
    ap.add_argument("--trace-dir", type=Path, required=True)
    ap.add_argument("--agent-config", default="code_agent.yaml")
    args = ap.parse_args()
    ws = args.workspace.resolve()
    args.trace_dir.mkdir(parents=True, exist_ok=True)
    os.environ["TAU3_GATE_LOG_DIR"] = str(args.trace_dir.resolve())  # A2 gates write gate_log.json here
    sys.path.insert(0, str(HERE))  # tau3_rpc
    sys.path.insert(0, str(ws))    # tools.*, middleware of this harness
    os.chdir(ws)
    import tau3_rpc

    channel = tau3_rpc.Channel(int(os.environ["TAU3_RPC_READ_FD"]), int(os.environ["TAU3_RPC_WRITE_FD"]))
    tau3_rpc.CHANNEL = channel
    tracer = None
    t0 = time.time()
    flushed = []

    def flush_traces():
        """Write the traces once and tell the controller; safe to call from the stop hook or the finally block."""
        if flushed or tracer is None:
            return
        flushed.append(1)
        sys.path.insert(0, str(ROOT))
        from trace_converter import extract_trace_data_from_inmemory_dump
        raw = tracer.dump_traces()
        write_json(args.trace_dir / "nexau_in_memory_tracer.json", raw)
        write_json(args.trace_dir / "nexau_in_memory_tracer.cleaned.json",
                   merge_turns(raw, extract_trace_data_from_inmemory_dump, PRE_HISTORY))
        try:
            channel.send({"kind": "closed", "nexau_spans": len(raw)})
        except Exception:
            pass

    def on_stop():
        flush_traces()
        print(f"[tau3-worker] stop received t={time.time() - t0:.1f}s; traces flushed", flush=True)
        sys.stdout.flush()
        sys.stderr.flush()
        os._exit(0)  # NexAU may be mid tool call and would otherwise keep calling the LLM

    tau3_rpc.ON_STOP.append(on_stop)
    try:
        from nexau import Agent
        from nexau.archs.tracer.adapters.in_memory import InMemoryTracer

        seed = channel.receive()
        if seed.get("kind") != "init":
            raise RuntimeError("first RPC message must be init")
        agent = Agent.from_yaml(ws / args.agent_config)
        tracer = next((t for t in agent.config.tracers if isinstance(t, InMemoryTracer)), None)
        if tracer is None:
            raise RuntimeError("the harness must keep its InMemoryTracer")
        messages = seed["messages"]
        native = "\n\n".join(m.get("content", "") for m in messages if m["role"] == "system")
        context = {"native_instructions": native, "working_directory": str(ws)}
        first = True
        turn = 0
        while True:
            run_msg = messages[-1].get("content", "")
            if first and messages[-1]["role"] == "tool":
                # faithful branch ending on tool results: the agent continues from them (no user turn, no
                # "no tool result" placeholder); the results are already in the executor's native format
                from nexau.core.adapters.legacy import messages_from_legacy_openai_chat
                i = max(k for k, m in enumerate(messages) if m["role"] != "tool")
                history = [m for m in messages[:i + 1] if m["role"] != "system"]
                run_msg = messages_from_legacy_openai_chat(messages[i + 1:])
            else:
                history = [m for m in messages[:-1] if m["role"] != "system"] if first else None
            if first:
                PRE_HISTORY.extend(history)
            turn += 1
            print(f"[tau3-worker] turn {turn} start t={time.time() - t0:.1f}s", flush=True)
            result = agent.run(message=run_msg, history=history, context=context)
            first = False
            if isinstance(result, tuple):
                result = result[0]
            print(f"[tau3-worker] turn {turn} reply ({len(result or '')} chars) t={time.time() - t0:.1f}s", flush=True)
            channel.send({"kind": "final", "content": result or ""})
            follow = channel.receive()
            if follow.get("kind") != "continue":
                raise RuntimeError("expected a customer turn after a text reply")
            messages = follow["messages"] or [{"role": "user", "content": "Continue."}]
            if len(messages) > 1:  # keep every customer/environment message, not only the last
                messages = [{"role": "user", "content": json.dumps(messages, ensure_ascii=False)}]
    except tau3_rpc.EpisodeFinished:
        pass
    except BaseException as exc:
        import traceback
        traceback.print_exc()
        try:
            channel.send({"kind": "error", "error": f"{type(exc).__name__}: {exc}"})
        except Exception:
            pass
        raise
    finally:
        flush_traces()


if __name__ == "__main__":
    main()

"""Episode-local RPC from the NexAU worker's tool wrappers to the tau2 environment (controller side).

Protocol: one JSON object per line over two pipes.
  worker -> controller: {"kind": "invoke", "id", "name", "arguments"} | {"kind": "final", "content"}
                        | {"kind": "error", "error"} | {"kind": "closed", ...}
  controller -> worker: {"kind": "init", "messages"} | {"kind": "feedback", "messages"} (tool results)
                        | {"kind": "continue", "messages"} (customer turn) | {"kind": "stop"}
Adapted from Life-Harness integrations/ahe-native/ahe_native/environment_rpc.py.
"""
import json
import os
import threading

ON_STOP = []  # callables run when the controller sends stop (the worker registers its trace flush)


class EpisodeFinished(BaseException):
    """The controller ended the episode (stop message or closed pipe)."""


class Channel:
    def __init__(self, read_fd, write_fd):
        self.reader = os.fdopen(read_fd, "r", buffering=1)
        self.writer = os.fdopen(write_fd, "w", buffering=1)
        self.lock = threading.RLock()
        self.counter = 0

    def send(self, message):
        self.writer.write(json.dumps(message, ensure_ascii=False) + "\n")
        self.writer.flush()

    def receive(self):
        line = self.reader.readline()
        if not line:
            raise EpisodeFinished()
        value = json.loads(line)
        if value.get("kind") == "stop":
            # tau2 can end the episode while the worker is inside a tool call (max_steps, user stop after a tool
            # result); NexAU may swallow the exception there and keep generating, so run the stop hooks (trace
            # flush + exit) right here instead of relying on the worker's finally block.
            for fn in ON_STOP:
                fn()
            raise EpisodeFinished()
        return value

    def invoke(self, name, arguments):
        # The tau2 environment is sequential: one tool call at a time, even if NexAU runs tools in parallel.
        with self.lock:
            self.counter += 1
            self.send({"kind": "invoke", "id": f"tau3_{self.counter}", "name": name, "arguments": arguments})
            response = self.receive()
            if response.get("kind") != "feedback":
                raise RuntimeError(f"unexpected controller response: {response.get('kind')}")
            msgs = response["messages"]
            tool_out = [m.get("content", "") for m in msgs if m.get("role") == "tool"]
            other = [m.get("content", "") for m in msgs if m.get("role") != "tool"]
            if other:
                return json.dumps({"tool_results": tool_out, "environment_messages": other}, ensure_ascii=False)
            return "\n".join(str(x) for x in tool_out)


CHANNEL = None


def invoke(name, arguments):
    if CHANNEL is None:
        raise RuntimeError("tau3 environment is not connected")
    return CHANNEL.invoke(name, arguments)

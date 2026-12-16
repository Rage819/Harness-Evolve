"""Freeze the user simulator (docs/tau3_source_prereg.md): patch tau2's user simulator so its reply is a
deterministic function of the conversation. The first time a conversation state is seen, the reply is sampled
as usual; later rollouts reaching the identical state reuse it. Ids, timestamps and costs are left out of the key.
Call install() in the tau2 process before the run starts (run_eval.py --freeze-user)."""
import copy
import hashlib
import json
import re
import threading

_CACHE, _LOCKS, _GUARD = {}, {}, threading.Lock()
STATS = {"hit": 0, "miss": 0}
DROP = {"id", "tool_call_id", "timestamp", "turn_idx", "cost", "usage", "raw_data", "generation_time_seconds"}


TIMING = re.compile(r"\[Timing: [^\]]*\]")  # KB_search appends wall-clock timings


def _norm(x):
    if isinstance(x, str):
        return TIMING.sub("[Timing]", x)
    if isinstance(x, dict):
        return {k: _norm(v) for k, v in sorted(x.items()) if k not in DROP and v is not None}
    if isinstance(x, list):
        return [_norm(v) for v in x]
    return x


def _key(model, messages, tools):
    ms = [_norm(m.model_dump(mode="json")) for m in messages]
    ts = sorted(getattr(t, "name", str(t)) for t in (tools or []))
    return hashlib.sha256(json.dumps({"model": str(model), "m": ms, "t": ts}, ensure_ascii=False,
                                     sort_keys=True).encode()).hexdigest()


def install():
    import tau2.user.user_simulator as US
    orig = US.generate

    def cached_generate(model, messages, tools=None, call_name=None, **kw):
        k = _key(model, messages, tools)
        with _GUARD:
            lock = _LOCKS.setdefault(k, threading.Lock())
        with lock:  # concurrent rollouts reaching the same state wait for one sample
            if k in _CACHE:
                STATS["hit"] += 1
                return copy.deepcopy(_CACHE[k])
            STATS["miss"] += 1
            out = orig(model=model, messages=messages, tools=tools, call_name=call_name, **kw)
            _CACHE[k] = copy.deepcopy(out)
            return out

    US.generate = cached_generate

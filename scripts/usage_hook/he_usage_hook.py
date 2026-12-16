"""Log-only usage recorder for host-side Anthropic calls (proposer and debugger).

Activated per process by zz_he_usage_log.pth in the venv when HE_USAGE_LOG is set (scripts/he_step.sh
sets it for evolve steps). It patches the anthropic SDK lazily, when anthropic is first imported:
  - every messages Stream (sync and async): events pass through unchanged; usage is read from
    message_start / message_delta and one JSON line is appended when the stream ends;
  - non-streaming messages.create: the returned Message's usage is logged.
Neither NexAU nor nexau.txt reports these numbers (the evolve trace has total_tokens N/A and ADB
runs with tracers: []). Every hook body is wrapped in try/except: a logging failure never touches
the API call. Report: scripts/he_usage_report.py.
"""

import importlib.abc
import importlib.machinery
import json
import os
import sys
import threading
import time

_LOCK = threading.Lock()
_PATCHED = set()


def _role() -> str:
    argv = " ".join(sys.argv[:2])
    if os.path.basename(sys.argv[0] if sys.argv else "") == "adb":
        return "debugger"
    if "evolve_ahe.py" in argv:
        return "proposer"
    return os.path.basename(sys.argv[0] if sys.argv else "") or "python"


def _write(rec: dict) -> None:
    path = os.environ.get("HE_USAGE_LOG")
    if not path:
        return
    rec = {"ts": time.strftime("%Y-%m-%dT%H:%M:%S"), "step": os.environ.get("HE_USAGE_STEP", ""),
           "role": _role(), "pid": os.getpid(), **rec}
    line = json.dumps(rec, ensure_ascii=False) + "\n"
    with _LOCK, open(path, "a", encoding="utf-8") as f:
        f.write(line)


def _usage_dict(u) -> dict:
    out = {}
    for k in ("input_tokens", "output_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"):
        v = getattr(u, k, None)
        if isinstance(v, int):
            out[k] = v
    return out


class _Acc:
    """Accumulates usage from one stream's events."""

    def __init__(self):
        self.model = None
        self.usage = {}
        self.stop_reason = None
        self.is_message_stream = False
        self.done = False

    def see(self, ev) -> None:
        t = getattr(ev, "type", None)
        if t == "message_start":
            self.is_message_stream = True
            msg = getattr(ev, "message", None)
            self.model = getattr(msg, "model", None)
            self.usage.update(_usage_dict(getattr(msg, "usage", None)))
        elif t == "message_delta":
            self.usage.update(_usage_dict(getattr(ev, "usage", None)))  # cumulative counts
            self.stop_reason = getattr(getattr(ev, "delta", None), "stop_reason", None) or self.stop_reason

    def flush(self, complete: bool) -> None:
        if self.done or not self.is_message_stream:
            return
        self.done = True
        _write({"kind": "stream", "model": self.model, "stop_reason": self.stop_reason,
                "complete": complete, **self.usage})


def _wrap_sync(it):
    acc = _Acc()
    complete = False
    try:
        for ev in it:
            try:
                acc.see(ev)
            except Exception:
                pass
            yield ev
        complete = True
    finally:
        try:
            acc.flush(complete)
        except Exception:
            pass


async def _wrap_async(it):
    acc = _Acc()
    complete = False
    try:
        async for ev in it:
            try:
                acc.see(ev)
            except Exception:
                pass
            yield ev
        complete = True
    finally:
        try:
            acc.flush(complete)
        except Exception:
            pass


def _patch_streaming(mod) -> None:
    for cls_name, wrap in (("Stream", _wrap_sync), ("AsyncStream", _wrap_async)):
        cls = getattr(mod, cls_name, None)
        if cls is None or (cls_name, "init") in _PATCHED:
            continue
        orig_init = cls.__init__

        def __init__(self, *a, _orig=orig_init, _wrap=wrap, **kw):
            _orig(self, *a, **kw)
            try:
                self._iterator = _wrap(self._iterator)
            except Exception:
                pass

        cls.__init__ = __init__
        _PATCHED.add((cls_name, "init"))


def _patch_create(mod, label: str) -> None:
    cls = getattr(mod, "Messages", None)
    if cls is None or (label, "create") in _PATCHED:
        return
    orig = cls.create

    def create(self, *a, _orig=orig, **kw):
        res = _orig(self, *a, **kw)
        try:
            u = getattr(res, "usage", None)
            if u is not None and getattr(res, "type", None) == "message":
                _write({"kind": "create", "model": getattr(res, "model", None),
                        "stop_reason": getattr(res, "stop_reason", None), "complete": True, **_usage_dict(u)})
        except Exception:
            pass
        return res

    cls.create = create
    _PATCHED.add((label, "create"))


_TARGETS = {
    "anthropic._streaming": _patch_streaming,
    "anthropic.resources.messages.messages": lambda m: _patch_create(m, "messages"),
    "anthropic.resources.beta.messages.messages": lambda m: _patch_create(m, "beta"),
}


class _Loader(importlib.abc.Loader):
    def __init__(self, inner, name):
        self.inner, self.name = inner, name

    def create_module(self, spec):
        return self.inner.create_module(spec)

    def exec_module(self, module):
        self.inner.exec_module(module)
        try:
            _TARGETS[self.name](module)
        except Exception:
            pass


class _Finder(importlib.abc.MetaPathFinder):
    def find_spec(self, name, path, target=None):
        if name not in _TARGETS:
            return None
        spec = importlib.machinery.PathFinder.find_spec(name, path, target)
        if spec is None or spec.loader is None:
            return None
        spec.loader = _Loader(spec.loader, name)
        return spec


def install() -> None:
    if not os.environ.get("HE_USAGE_LOG") or any(isinstance(f, _Finder) for f in sys.meta_path):
        return
    for name, patch in _TARGETS.items():  # already imported (unlikely at .pth time)
        if name in sys.modules:
            try:
                patch(sys.modules[name])
            except Exception:
                pass
    sys.meta_path.insert(0, _Finder())

"""t3-loopbreak-1215 harness middleware (NexAU): break knowledge-base search loops (mechanism P, 15% of h0 failures: KB_search
repeated until max_steps). In after_model: if the model calls KB_search while its last STREAK knowledge-base results returned no
document id it had not already seen, the call is withdrawn and a note is added (up to MAX_VETOES = 3 times per run) (force_continue). At most MAX_VETOES per run.
mode=off logs the same detector without acting (placebo-free control = h0 with detector logging). No model calls, no network.
Any error -> no change. Log: <log_dir>/loopbreak.jsonl"""
from __future__ import annotations
import json, re, time
from pathlib import Path
try:
    from nexau.archs.main_sub.execution.hooks import Middleware, HookResult  # type: ignore
    from nexau.core.messages import Message, Role, TextBlock  # type: ignore
except Exception:  # noqa: BLE001
    Middleware = object  # type: ignore
DOC = re.compile(r'ID: (doc_[A-Za-z0-9_()\-]+)')
NOTE = ("System check: your last {n} knowledge-base searches returned no document you had not already seen, so the information "
        "you can get from the knowledge base is already in this conversation. Do not search again now. Re-read the documents above "
        "and continue with the customer's request: take the action it needs, or reply to the customer.")
def msg_text(m) -> str:
    try:
        t = m.get_text_content() or ''
    except Exception:  # noqa: BLE001
        t = ''
    if 'ID: doc_' not in t:
        try: t += ' ' + ' '.join(str(getattr(b, 'text', '') or getattr(b, 'content', '') or b) for b in (m.content or []))
        except Exception: pass  # noqa: BLE001
    return t
def no_new_streak(msgs) -> int:
    seen, flags = set(), []
    for m in msgs:
        if getattr(m, "role", None) != Role.TOOL: continue   # REVIEW S: only tool results
        ids = DOC.findall(msg_text(m))
        if not ids: continue
        new = set(ids) - seen; seen |= set(ids); flags.append(bool(new))
    n = 0
    for f in reversed(flags):
        if f: break
        n += 1
    return n
class LoopBreakMiddleware(Middleware):  # type: ignore[misc]
    def __init__(self, *, mode: str = "on", streak: int = 4, max_vetoes: int = 3, log_dir: str | None = None):
        self.mode, self.streak, self.max_vetoes, self.vetoes = mode, int(streak), int(max_vetoes), 0
        self.log_path = Path(log_dir) / "loopbreak.jsonl" if log_dir else None
        self._log({"event": "init", "mode": mode, "streak": self.streak, "max_vetoes": self.max_vetoes})
    def _log(self, ev):
        if not self.log_path: return
        try:
            with open(self.log_path, "a") as f: f.write(json.dumps({"t": round(time.time(), 3), **ev}) + "\n")
        except Exception:  # noqa: BLE001
            pass
    def after_model(self, hook_input):
        try:
            pr = hook_input.parsed_response
            calls = list(getattr(pr, "tool_calls", None) or []) if pr is not None else []
            if not any(getattr(c, "tool_name", "") == "KB_search" for c in calls): return HookResult.no_changes()
            msgs = list(hook_input.messages)
            n = no_new_streak(msgs)
            if n < self.streak: return HookResult.no_changes()
            fire = self.mode == "on" and self.vetoes < self.max_vetoes and msgs and msgs[-1].role == Role.ASSISTANT
            self._log({"event": "detect", "step": getattr(hook_input, "current_iteration", None), "streak": n, "acted": bool(fire), "n_vetoes": self.vetoes})
            if not fire: return HookResult.no_changes()
            self.vetoes += 1
            from nexau.archs.main_sub.execution.parse_structures import ParsedResponse  # type: ignore
            empty = ParsedResponse(original_response="", tool_calls=[], sub_agent_calls=[], batch_agent_calls=[])
            note = Message(role=Role.USER, content=[TextBlock(text=NOTE.format(n=n))], metadata={"loopbreak": True})
            return HookResult.with_modifications(messages=msgs[:-1] + [note], parsed_response=empty, force_continue=True)
        except Exception as e:  # noqa: BLE001
            self._log({"event": "error", "error": f"{type(e).__name__}: {str(e)[:200]}"})
            return HookResult.no_changes()

"""t3-memreplay-1215 test-time memory middleware (NexAU). Delivers K memory entries as ONE note right after the customer's first
message, and keeps it in the history for the whole episode. No model calls, no network.
  mode=retrieved : BM25(customer's first message, entry text) top-K among entries none of whose source tasks is this task (strict leave-task-out)
  mode=random    : K entries sampled uniformly (seeded by task) among the same eligible entries (placebo: same format, same length class)
The task id comes from the run's log dir (as the v9 plugin). Any error -> no note (the run continues as h0).
Log: <log_dir>/memnote.jsonl  {event: init|deliver|error, task, mode, ids}"""
from __future__ import annotations
import json, math, random, re, time, hashlib, collections
from pathlib import Path
try:
    from nexau.archs.main_sub.execution.hooks import Middleware, HookResult  # type: ignore
    from nexau.core.messages import Message, Role, TextBlock  # type: ignore
except Exception:  # noqa: BLE001
    Middleware = object  # type: ignore
TAG = "memnote"
_RUN_DIR = re.compile(r"^(.+)__[0-9a-f]{8}$")
tok = lambda s: re.findall(r"[a-z0-9]+", str(s).lower())

def task_from_log_dir(log_dir):
    if not log_dir: return None
    p = Path(str(log_dir))
    for name in (p.name, p.parent.name):
        m = _RUN_DIR.match(name)
        if m: return m.group(1)
    return None

def customer_text(t: str) -> str:
    t = str(t or "")
    if t.lstrip().startswith("["):
        try:
            items = json.loads(t)
            if isinstance(items, list) and all(isinstance(m, dict) and "role" in m for m in items):
                return "\n".join(str(m.get("content") or "") for m in items if m.get("role") == "user")
        except Exception:  # noqa: BLE001
            pass
    return t

def select(entries, task, query, mode, k, seed=1215):
    elig = [e for e in entries if task not in e["source_tasks"]]   # REVIEW B1: strict leave-task-out
    if not elig: return []
    if mode == "random":
        rng = random.Random(int(hashlib.sha256(f"{seed}|{task}".encode()).hexdigest()[:8], 16))
        return rng.sample(elig, min(k, len(elig)))
    docs = [tok(e["match_text"]) for e in elig]; N = len(docs); avg = sum(map(len, docs)) / N
    df = collections.Counter(w for d in docs for w in set(d)); q = set(tok(query))
    def bm(d):
        tf = collections.Counter(d); s = 0.0
        for w in q:
            if w in tf:
                idf = math.log(1 + (N - df[w] + .5) / (df[w] + .5)); s += idf * tf[w] * 2.2 / (tf[w] + 1.2 * (.25 + .75 * len(d) / avg))
        return s
    sc = [bm(d) for d in docs]
    order = sorted(range(N), key=lambda i: (-sc[i], elig[i]["id"]))
    return [elig[i] for i in order[:k]]

NOTE_HEAD = "Notes from past cases at this bank."
def render(sel) -> str:
    lines = [NOTE_HEAD + " Each note may or may not apply to this customer: check its conditions against "
             "this customer's facts before using it, and ignore it if it does not apply."]
    for i, e in enumerate(sel, 1):
        lines.append(f"{i}. Fact: {e['fact']}\n   What to do: {e['do']}" + (f"\n   Applies when: {e['when']}" if e.get('when') else "")
                     + (f"\n   Not when: {e['not_when']}" if e.get('not_when') else ""))
    return "\n".join(lines)

class MemNoteMiddleware(Middleware):  # type: ignore[misc]
    def __init__(self, *, data_path: str, mode: str = "retrieved", k: int = 2, log_dir: str | None = None, task_id: str | None = None):
        self.log_path = Path(log_dir) / "memnote.jsonl" if log_dir else None
        self.task = task_id or task_from_log_dir(log_dir); self.mode = mode; self.k = int(k); self.note = None
        try: self.entries = json.loads(Path(data_path).read_text())
        except Exception as e:  # noqa: BLE001
            self.entries = []; self._log({"event": "error", "where": "init", "error": str(e)[:200]})
        self._log({"event": "init", "task": self.task, "mode": mode, "k": self.k, "n_entries": len(self.entries)})
    def _log(self, ev):
        if not self.log_path: return
        try:
            with open(self.log_path, "a") as f: f.write(json.dumps({"t": round(time.time(), 3), **ev}) + "\n")
        except Exception:  # noqa: BLE001
            pass
    def before_agent(self, hook_input):
        try:
            if self.mode not in ("retrieved", "random") or not self.task: return HookResult.no_changes()
            msgs = list(hook_input.messages)
            if any((getattr(m, "metadata", None) or {}).get(TAG) or m.get_text_content().startswith(NOTE_HEAD) for m in msgs):
                return HookResult.no_changes()   # already in the history (metadata may be lost when history is serialised)
            first = next((i for i, m in enumerate(msgs) if m.role == Role.USER and not m.get_text_content().startswith("Tool execution results:")
                          and customer_text(m.get_text_content()).strip()), None)
            if first is None: return HookResult.no_changes()
            if self.note is None:
                q = customer_text(msgs[first].get_text_content())
                sel = select(self.entries, self.task, q, self.mode, self.k)
                if not sel: return HookResult.no_changes()
                self.note = render(sel); self._log({"event": "deliver", "task": self.task, "mode": self.mode, "ids": [e["id"] for e in sel], "query": q[:300]})
            note = Message(role=Role.USER, content=[TextBlock(text=self.note)], metadata={TAG: True})
            return HookResult.with_modifications(messages=msgs[:first + 1] + [note] + msgs[first + 1:])
        except Exception as e:  # noqa: BLE001
            self._log({"event": "error", "where": "before_agent", "error": f"{type(e).__name__}: {str(e)[:200]}"})
            return HookResult.no_changes()

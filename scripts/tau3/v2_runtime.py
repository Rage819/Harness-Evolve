"""v2 executable edit format, runtime part (docs/tau3_edit_space_v2_draft.md).

One rule = trigger + action + delivery. This file is copied verbatim into a compiled workspace as tools/v2rule.py and
is also imported by the offline trigger replay (scripts/tau3/v2_replay.py), so both use the same predicate logic.
Pure Python, no nexau / tau2 imports. One worker process per conversation, so module state = conversation state.

Batch 1 (implemented): triggers before_tool_call / after_tool_result / before_model, all state predicates,
actions block / note / inject (static text). Added 11-19 for the positive control: predicate n_calls_since_user,
trigger field args_has, action derive (same-executor policy check, blocks only on a majority "does not comply").
Batch 2 (retrieve / extract / transform_result) raises.
"""
import fnmatch
import json
import re
import sys

WRITE_TOOLS = {"call_discoverable_agent_tool", "change_user_email", "give_discoverable_user_tool",
               "transfer_to_human_agents"}
READ_PREFIXES = ("get_", "list_", "check_")
NOTE_HEAD = "[Harness note — not from the customer]"
MAX_N = 3
MAX_INJECT_CHARS = 1500       # per injection
MAX_TOTAL_CHARS = 16000       # per conversation (~4k tokens)
BATCH2 = {"retrieve", "extract", "transform_result"}


def inner_tool(name, args):
    args = args or {}
    return args.get("agent_tool_name") or args.get("discoverable_tool_name") or ""


def tool_key(name, args):
    i = inner_tool(name, args)
    return name + (":" + i if i else "")


def is_write(name, args):
    if name not in WRITE_TOOLS:
        return False
    return not (name == "call_discoverable_agent_tool" and inner_tool(name, args).startswith(READ_PREFIXES))


def call_fields(name, args):
    """Argument dict of the effective call (discoverable agent tools carry theirs as a JSON string)."""
    args = args or {}
    if name == "call_discoverable_agent_tool":
        a = args.get("arguments")
        if isinstance(a, str):
            try:
                a = json.loads(a)
            except Exception:
                a = {}
        return a if isinstance(a, dict) else {}
    return args


_DOC_RE = re.compile(r"(?m)^\s*ID: (\S+)")


class State:
    """What the executor has seen so far (only things visible at runtime)."""

    def __init__(self):
        self.user_texts = []           # customer messages, in order
        self.kb_since_user = False     # KB_search called after the last customer message
        self.calls = {}                # tool key -> count ; also bare tool name -> count
        self.calls_since_user = {}     # same, reset at every customer message
        self.last_result = {}          # tool key and bare name -> last result text
        self.docs_seen = set()
        self.verified = False
        self.fired = {}                # (rule index, scope key) -> fire count
        self.injected_chars = 0
        self.log = []                  # fire events (for traces / replay)

    # ---- event updates ----
    def on_user(self, text):
        self.user_texts.append(text or "")
        self.kb_since_user = False
        self.calls_since_user = {}

    def on_tool_call(self, name, args):
        for k in {name, tool_key(name, args)}:
            self.calls[k] = self.calls.get(k, 0) + 1
            self.calls_since_user[k] = self.calls_since_user.get(k, 0) + 1
        if name == "KB_search":
            self.kb_since_user = True

    def on_tool_result(self, name, args, text):
        text = text if isinstance(text, str) else json.dumps(text, ensure_ascii=False)
        for k in {name, tool_key(name, args)}:
            self.last_result[k] = text
        if name == "KB_search":
            self.docs_seen.update(_DOC_RE.findall(text))
        if name == "log_verification" and "error" not in text.lower()[:200]:
            self.verified = True


def _key(spec):
    t = spec.get("tool") or ""
    i = spec.get("inner_tool") or ""
    return t + (":" + i if i else "")


def _cmp(a, op, b):
    return {">=": a >= b, ">": a > b, "==": a == b, "<=": a <= b, "<": a < b, "!=": a != b}[op]


def pred_ok(p, st):
    """One state predicate (dict with a single key)."""
    (k, v), = p.items()
    if k == "kb_searched_since_user":
        return st.kb_since_user == bool(v)
    if k == "n_calls":
        return _cmp(st.calls.get(_key(v), 0), v.get("op", ">="), int(v.get("k", 1)))
    if k == "n_calls_since_user":
        return _cmp(st.calls_since_user.get(_key(v), 0), v.get("op", ">="), int(v.get("k", 1)))
    if k == "called_before":
        return st.calls.get(_key(v), 0) > 0
    if k == "not_called_before":
        return st.calls.get(_key(v), 0) == 0
    if k == "user_text_matches":
        texts = st.user_texts[-1:] if v.get("scope", "last") == "last" else st.user_texts
        return any(re.search(v["regex"], t, re.I) for t in texts)
    if k == "result_matches":
        return bool(re.search(v["regex"], st.last_result.get(_key(v), ""), re.I))
    if k == "doc_seen":
        return v in st.docs_seen
    if k == "doc_not_seen":
        return v not in st.docs_seen
    if k == "verified":
        return st.verified == bool(v)
    raise ValueError(f"unknown predicate {k}")


def trigger_ok(trig, st, on, name=None, args=None):
    if trig.get("on") != on:
        return False
    if on in ("before_tool_call", "after_tool_result"):
        if trig.get("tool") and not fnmatch.fnmatch(name, trig["tool"]):
            return False
        if trig.get("inner_tool") and not fnmatch.fnmatch(inner_tool(name, args), trig["inner_tool"]):
            return False
        cls = trig.get("tool_class", "any")
        if cls == "write" and not is_write(name, args):
            return False
        if cls == "read" and is_write(name, args):
            return False
        if trig.get("args_has") and not any(f in call_fields(name, args) for f in trig["args_has"]):
            return False
        for ak, rx in (trig.get("args_match") or {}).items():
            if not re.search(rx, json.dumps((args or {}).get(ak, ""), ensure_ascii=False), re.I):
                return False
    return all(pred_ok(p, st) for p in trig.get("state") or [])


def may_fire(i, trig, st, name=None, args=None):
    """Fire budget. fire: once | every_time | max_n (<= MAX_N); scope: rule | tool_key (old write_gate = once per key)."""
    scope = tool_key(name, args) if (trig.get("fire_scope") == "tool_key" and name) else ""
    k = (i, scope)
    n = st.fired.get(k, 0)
    lim = {"once": 1, "every_time": MAX_N, "max_n": min(int(trig.get("max_n", MAX_N)), MAX_N)}[trig.get("fire", "once")]
    if n >= lim:
        return False
    st.fired[k] = n + 1
    return True


def render(tmpl, name=None, args=None):
    out = (tmpl or "").replace("{tool}", name or "").replace("{inner_tool}", inner_tool(name, args) if name else "")
    return out


def clip(st, text):
    """Per-injection and per-conversation caps; truncation is logged."""
    t = text[:MAX_INJECT_CHARS]
    room = max(0, MAX_TOTAL_CHARS - st.injected_chars)
    t2 = t[:room]
    if len(t2) < len(text):
        st.log.append({"truncated": True, "from": len(text), "to": len(t2)})
    st.injected_chars += len(t2)
    return t2


# ---------------------------------------------------------------------------------------------------------------
# runtime glue (used inside the compiled workspace)
# ---------------------------------------------------------------------------------------------------------------
RULES = []          # filled by set_rules()
STATE = State()
PENDING = []        # harness notes waiting for the next model call


def set_rules(rules):
    """The compiled workspace calls this with the rules embedded as a literal (no file reads: he_hostexec_guard)."""
    RULES[:] = rules
    for r in RULES:
        if r["action"]["type"] in BATCH2:
            raise NotImplementedError(f"action {r['action']['type']} is batch 2 (not implemented yet)")


# ---- derive (same-executor policy check) ----
LLM = {}            # filled by the middleware on the first model call: client, model, messages (legacy format)
DERIVE_PROMPT = """[Harness check, not from the customer] The assistant is about to make this call:
{call}

Check these argument fields: {fields}.
For each field:
(1) quote, word for word, the bank policy or fee text that appears earlier in this conversation and determines the value of this field; write NONE if no such text appears;
(2) decide whether the current value complies with that text.
Rule: policy and fee rules take precedence over what the customer said or prefers; a customer preference counts only within what the policy allows. A field with no determining policy text complies.
Answer with JSON only, no other text:
{{"fields": [{{"name": "<field>", "quote": "<verbatim policy text or NONE>", "complies": true or false, "issue": "<one sentence if it does not comply>"}}]}}"""
BLOCK_HEAD = "[Not executed yet] A policy check of this call found a mismatch."
BLOCK_TAIL = ("Policy and fee rules take precedence over customer preferences; a preference counts only within what the "
              "policy allows. Correct the call if needed and send it again.")


def derive_messages(convo, name, args, fields):
    call = json.dumps({"tool": name, "arguments": call_fields(name, args) if name == "call_discoverable_agent_tool"
                       else args, "inner_tool": inner_tool(name, args) or None}, ensure_ascii=False)
    q = DERIVE_PROMPT.format(call=call, fields=", ".join(fields))
    msgs = [m for m in convo if m.get("role") in ("system", "user", "assistant", "tool")]
    return msgs + [{"role": "user", "content": q}]


def _norm(t):
    return re.sub(r"\s+", " ", (t or "")).strip().lower()


def parse_derive(text, convo_text):
    """-> (mismatch: bool | None if unparsable, findings). A 'does not comply' counts only with a policy quote that
    really appears in the conversation (normalised whitespace, >= 12 chars)."""
    t = re.sub(r"(?s)<think>.*?</think>", "", text or "")
    m = re.search(r"(?s)\{.*\}", t)
    if not m:
        return None, []
    try:
        d = json.loads(m.group(0))
    except Exception:
        return None, []
    out = []
    for f in d.get("fields") or []:
        if not isinstance(f, dict):
            continue
        q = str(f.get("quote") or "")
        ok_q = q.upper() != "NONE" and len(_norm(q)) >= 12 and _norm(q) in convo_text
        if f.get("complies") is False and ok_q:
            out.append({"name": f.get("name"), "quote": q[:400], "issue": str(f.get("issue") or "")[:300]})
    return bool(out), out


def _convo_text(convo):
    """Conversation text for the quote check. Native tool results are json.dumps({"result": text}): unwrap them, so a
    quoted policy line with real newlines matches (fixed 11-19 after the first derive_sel run: escaped newlines made
    every quote of a tool result fail)."""
    parts = []
    for m in convo:
        c = _text(m.get("content"))
        if m.get("role") == "tool":
            try:
                d = json.loads(c)
                if isinstance(d, dict) and isinstance(d.get("result"), str):
                    c = d["result"]
            except Exception:
                pass
        parts.append(c)
    return _norm("\n".join(parts))


def derive_check(name, args, act):
    """Majority over n samples of the same executor. Returns the block text or None (pass, no trace)."""
    fields = [f for f in (act.get("fields") or []) if f in call_fields(name, args)]
    cli, model, convo = LLM.get("client"), LLM.get("model"), LLM.get("messages") or []
    if not fields or cli is None:
        _emit({"derive": "skipped", "why": "no fields" if not fields else "no client"})
        return None
    n = max(1, min(int(act.get("n_samples", 3)), 5))
    ct = _convo_text(convo)
    try:
        rsp = cli.chat.completions.create(model=model, messages=derive_messages(convo, name, args, fields), n=n,
                                          max_tokens=int(act.get("max_tokens", 6000)))
        texts = [(c.message.content or "") for c in rsp.choices]
    except Exception as e:  # noqa: BLE001
        _emit({"derive": "error", "err": repr(e)[:200]})
        return None
    votes = [parse_derive(t, ct) for t in texts]
    n_bad = sum(1 for v, _ in votes if v is None)
    n_mis = sum(1 for v, _ in votes if v)
    _emit({"derive": "done", "tool": tool_key(name, args), "fields": fields, "n": n, "mismatch": n_mis,
           "unparsable": n_bad})
    if n_mis * 2 <= n:
        return None
    find = next(f for v, f in votes if v)
    lines = [f'- {x["name"]}: {x["issue"]} Policy text: "{x["quote"]}"' for x in find]
    return BLOCK_HEAD + "\n" + "\n".join(lines) + "\n" + BLOCK_TAIL


def _emit(ev):
    STATE.log.append(ev)
    try:
        sys.stderr.write("[tau3-v2] " + json.dumps(ev, ensure_ascii=False) + "\n")
        sys.stderr.flush()
    except Exception:
        pass


def _append(out, text):
    if isinstance(out, str):
        return out + "\n\n" + text
    if isinstance(out, dict) and isinstance(out.get("result"), str):
        return dict(out, result=out["result"] + "\n\n" + text)
    return out


def wrap(name, fn):
    """Tool wrapper: before_tool_call / after_tool_result rules."""
    def wrapped(**arguments):
        st = STATE
        post = []
        for i, r in enumerate(RULES):
            trig, act = r["trigger"], r["action"]
            if trigger_ok(trig, st, "before_tool_call", name, arguments) and may_fire(i, trig, st, name, arguments):
                if act["type"] == "derive":
                    _emit({"rule": i, "on": "before_tool_call", "tool": tool_key(name, arguments), "action": "derive"})
                    blk = derive_check(name, arguments, act)
                    if blk is not None:
                        st.on_tool_call(name, arguments)
                        return clip(st, blk)
                    continue
                msg = clip(st, render(act.get("message") or act.get("text"), name, arguments))
                _emit({"rule": i, "on": "before_tool_call", "tool": tool_key(name, arguments), "action": act["type"]})
                if act["type"] == "block":
                    st.on_tool_call(name, arguments)   # the attempt counts as a call (as in the T1 gate)
                    return msg
                if act["type"] == "note" or (act["type"] == "inject" and r.get("delivery") == "tool_result"):
                    post.append(msg)
                elif act["type"] == "inject":          # harness_note: delivered before the next model call
                    PENDING.append(msg)
        st.on_tool_call(name, arguments)
        out = fn(**arguments)
        st.on_tool_result(name, arguments, out if isinstance(out, str) else (out or {}).get("result", out))
        for i, r in enumerate(RULES):
            trig, act = r["trigger"], r["action"]
            if trigger_ok(trig, st, "after_tool_result", name, arguments) and may_fire(i, trig, st, name, arguments):
                msg = clip(st, render(act.get("message") or act.get("text"), name, arguments))
                _emit({"rule": i, "on": "after_tool_result", "tool": tool_key(name, arguments), "action": act["type"]})
                if r.get("delivery") == "harness_note" and act["type"] == "inject":
                    PENDING.append(msg)
                else:
                    post.append(msg)
        for m in post:
            out = _append(out, m)
        return out
    wrapped.__name__ = fn.__name__
    wrapped.__doc__ = fn.__doc__
    return wrapped


def _text(c):
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        return "".join(b.get("text", "") for b in c if isinstance(b, dict))
    return "" if c is None else str(c)


def replay_prefix(st, legacy):
    """Rebuild tool-call state from an existing history (branches start mid-conversation; the wrappers never saw
    those calls). Fire budgets of rules inside the prefix are not reconstructed."""
    pending = {}
    for m in legacy:
        if m.get("role") == "assistant":
            for tc in m.get("tool_calls") or []:
                f = tc.get("function") or {}
                try:
                    a = json.loads(f.get("arguments") or "{}")
                except Exception:
                    a = {}
                st.on_tool_call(f.get("name"), a)
                pending[tc.get("id")] = (f.get("name"), a)
        elif m.get("role") == "tool" and m.get("tool_call_id") in pending:
            n, a = pending.pop(m["tool_call_id"])
            t = _text(m.get("content"))
            try:  # native wrapping {"result": text}
                t = json.loads(t).get("result", t)
            except Exception:
                pass
            st.on_tool_result(n, a, t)
        elif m.get("role") == "user" and not _text(m.get("content")).startswith(NOTE_HEAD):
            st.on_user(_text(m.get("content")))


_INIT = [False]


def before_model(legacy):
    """Called by the middleware with the request messages (legacy OpenAI chat format); returns notes to append."""
    st = STATE
    if not _INIT[0]:
        _INIT[0] = True
        replay_prefix(st, legacy)
    else:
        users = [_text(m.get("content")) for m in legacy if m.get("role") == "user"
                 and not _text(m.get("content")).startswith(NOTE_HEAD)]
        for t in users[len(st.user_texts):]:
            st.on_user(t)
    for i, r in enumerate(RULES):
        trig, act = r["trigger"], r["action"]
        if trigger_ok(trig, st, "before_model") and may_fire(i, trig, st):
            _emit({"rule": i, "on": "before_model", "action": act["type"]})
            if act["type"] == "inject":
                PENDING.append(clip(st, act.get("text") or ""))
    notes = [f"{NOTE_HEAD} {m}" for m in PENDING if m]
    PENDING.clear()
    return notes

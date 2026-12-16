"""[v8.3 FINAL4 2026-12-11: situational (@always) note lines carry an instantiation sentence with this run's own data
(inst_sentence); the class rule text itself comes from the loop (situ.py: rendered causal relation). Rest unchanged.]
v6 test-time plugin for AppWorld code actions (experiments/causal-evolve-v6; design
mainline/method_contrast_layer_draft_2026-12-07.md §6; README_appworld.md).

FIXED framework code, the AppWorld counterpart of middleware/v6_plugin.py (τ³). Each workspace gets a byte copy plus
the data file written by the loop ({"spec", "rules", "max_vetoes"}, same format as v6_plugin.json). No network, no
model calls.

This one file holds
  1. the CORE, a BYTE COPY of middleware/v6_plugin.py's core section (values, tool classification, RunGraph with
     provenance / arg_sources / predicates, hint_line, note_text, match_rules). tests/test_appworld_adapter.py checks
     at loop time that the copy is identical; adapters/appworld.py:sync_core() re-copies it after v6_plugin.py changes;
  2. the AppWorld part:
       graph_from_log  the run graph from AppWorld's OWN API call log (logs/api_calls.jsonl + logs/api_responses.jsonl:
                       method, url, data, status, response text), one call event per API request. Read / write from
                       each API's HTTP method in the API docs (spec tool_ops), auth (login / logout) neither, supervisor
                       and api_docs reads only, supervisor.complete_task the terminal write (its `answer` is a value).
                       adapters/appworld.py builds the offline graphs with this same function, so the training graphs
                       and the plugin's runtime graph are built by identical code from identical input;
       AWRunGraph      [12-10] field-level provenance: a written value's source is a response in which it appears as a
                       JSON FIELD VALUE (exact; numbers by value), not a substring of the response text; context
                       predicates ctx_question / ctx_operation (task_context: from the task text) on every node and
                       episode predicates answer_given / no_write_yet / last_exec_error / target_app_unwritten at the
                       complete_task node ("end the episode now");
       CallGuard       [12-10] the DEFAULT test-time check, at the moment of the API call: the middleware puts a
                       ONE-line prelude before the first code block that parses; it execs this file's core + AppWorld
                       graph + CallGuard source (compiled as "<v6guard>") in its own namespace inside AppWorld's REPL
                       and wraps every apis.<app>.<api> function in place. At each WRITE call: pending node = the run
                       graph from the REPL's request tracker (= the API log) + the call's REAL argument values; if a
                       delivered rule holds (aw_match_rules: also honours a rule's except_wtypes), the call is not made
                       and Exception(note) is raised, so the model sees the note in the Output (code before the call
                       in the block ran, code after it did not). Each rule at most once per run, at most max_vetoes
                       per run, any internal error lets the call through. The middleware shifts traceback line numbers
                       of that first block back by one, logs vetoes (rules recovered from the note) and writes
                       <log_dir>/v6_state.json (the previous output was an error) for last_exec_error;
       code_calls      FALLBACK only (data "call_guard": false, or the prelude cannot be built): static parse
                       (Python ast) of one proposed code block, literal arguments only; the middleware then withholds
                       the whole block before execution (the earlier contract).
Any error -> no change (the run goes on as without the plugin). Log: <log_dir>/v6_plugin.jsonl
  init {task, data_sha, n_rules, api_log, mode}; install {ok}; veto {mode: call | ast, rules, tool, wtype, hint};
  refresh_failed {error}; error {where, error}.
Nothing from other tasks is ever shown: the note has only this run's values / API names and type-level rates.
"""
from __future__ import annotations

import ast
import hashlib
import json
import re
import threading
import time
from pathlib import Path
from typing import Any

try:   # the core must import without NexAU (adapters/appworld.py, tests)
    from nexau.archs.main_sub.execution.hooks import HookResult, Middleware  # type: ignore
    from nexau.core.messages import Role  # type: ignore
    HAVE_NEXAU = True
except Exception:  # noqa: BLE001
    Middleware = object  # type: ignore
    HAVE_NEXAU = False

TAG = "v6_plugin"

# ------------------------------------------------------------------ core: values
NUM = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def parse_json(v):
    if isinstance(v, str) and v.strip()[:1] in "{[":
        try:
            return parse_json(json.loads(v))
        except Exception:  # noqa: BLE001
            return v
    if isinstance(v, dict):
        return {k: parse_json(x) for k, x in v.items()}
    if isinstance(v, list):
        return [parse_json(x) for x in v]
    return v


def _num(s):
    try:
        return float(str(s).replace(",", ""))
    except ValueError:
        return None


def leaf_values(args, max_words: int = 8, max_len: int = 80) -> list[str]:
    """Non-trivial leaf values of a call's arguments (strings, numbers); JSON strings are parsed. Skipped: None,
    booleans, the numbers 0 and 1, strings shorter than 3 chars, and free text (> max_words words or > max_len chars:
    composed by the agent, not copied)."""
    out = []

    def walk(v):
        if isinstance(v, dict):
            for x in v.values():
                walk(x)
        elif isinstance(v, list):
            for x in v:
                walk(x)
        elif isinstance(v, bool) or v is None:
            return
        elif isinstance(v, (int, float)):
            if v not in (0, 1):
                out.append(str(v))
        else:
            s = str(v).strip()
            if len(s) < 3 or len(s) > max_len or len(s.split()) > max_words:
                return
            out.append(s)
    walk(parse_json(args))
    return list(dict.fromkeys(out))


def numbers_in(text: str) -> set:
    return {f for f in (_num(m) for m in NUM.findall(text or "")) if f is not None}


def value_in(v: str, text: str, nums: set | None = None) -> bool:
    """v found in text: numbers by value (150 == 150.00 == 1,50.0 never), anything else as a case-insensitive
    substring."""
    f = _num(v)
    if f is not None and NUM.fullmatch(str(v).strip()):
        return f in (nums if nums is not None else numbers_in(text))
    return str(v).strip().lower() in (text or "").lower()


# ------------------------------------------------------------------ core: tool classification (spec = benchmark data)
def strip_suffix(name: str, spec: dict) -> str:
    r = spec.get("suffix_re")
    return re.sub(r, "", name) if r else name


def effective(tool: str, args: dict, spec: dict) -> dict:
    """(name, wtype, op, obj, args) of a call: a wrapper call (e.g. τ³ call_discoverable_agent_tool) is replaced by
    the tool it runs and that tool's own arguments; op = read | write from the tool's schema type (spec tool_ops;
    default_op otherwise); obj = object type from spec obj_rules (first regex that matches the write type)."""
    args = parse_json(dict(args or {})) if isinstance(args, (dict, str)) else {}
    if not isinstance(args, dict):
        args = {}
    name, eargs = tool, args
    disc = (spec.get("wrappers") or {}).get(tool)
    if disc and args.get(disc["name_arg"]):
        name = str(args.get(disc["name_arg"]))
        a = args.get(disc.get("args_arg", "arguments"))
        eargs = a if isinstance(a, dict) else {}
    wtype = strip_suffix(name, spec)
    ops = spec.get("tool_ops") or {}
    op = ops.get(name) or ops.get(wtype) or spec.get("default_op", "write")
    obj = "other"
    for pat, o in spec.get("obj_rules") or []:
        if re.search(pat, wtype, re.I):
            obj = o
            break
    return {"name": name, "wtype": wtype, "op": op, "obj": obj, "args": eargs, "tool": tool}


# ------------------------------------------------------------------ core: the run graph and the predicates
RUNTIME_PREDS = ["no_provenance", "customer_only_value", "no_read_target", "no_policy_since_turn",
                 "repeated_failing", "incomplete_listing"]
SLOT_PREDS = ["missing", "unwanted"]   # need grading: offline only, never checkable at test time


def runtime_preds(spec: dict) -> list[str]:
    return RUNTIME_PREDS + [f"no_read_{o}" for o in spec.get("read_objs") or []]


# [discover 12-10] helpers for the typed-provenance features (discover.py learns which ones matter)
ID_LIKE = re.compile(r"(?:^|[_-])?[A-Za-z]{0,6}[_-]?\d{3,}|^[0-9a-f]{8,}$", re.I)


def flat_args(args, prefix: str = "") -> dict:
    """{dotted key: value string} of the non-trivial leaf arguments (same filter as leaf_values)."""
    out = {}
    a = parse_json(args) if isinstance(args, str) else args
    if isinstance(a, dict):
        for k, v in a.items():
            kk = f"{prefix}.{k}" if prefix else str(k)
            if isinstance(v, (dict, list)):
                out.update(flat_args(v, kk))
            else:
                lv = leaf_values({"x": v})
                if lv:
                    out[kk] = lv[0]
    elif isinstance(a, list):
        for j, v in enumerate(a):
            out.update(flat_args(v, f"{prefix}[{j}]" if prefix else f"[{j}]"))
    return out


def lacks_name(key: str, label: str) -> str:
    return f"lacks:{key}:{label}"


def label_has(labels: list, label: str) -> bool:
    """"any_result" = any lookup result (not only the customer's words); otherwise the exact label."""
    if label == "any_result":
        return any(x != "customer" for x in labels)
    return label in labels


def label_text(label: str) -> str:
    if label == "any_result":
        return "a record you looked up"
    if label == "customer":
        return "something the customer said"
    if label.endswith("=same"):
        return f"the result of a {label[:-5]} lookup for the same record"
    return f"the result of a {label} lookup"


class RunGraph:
    """Incremental run graph of one run: events in order. A customer event {type: customer, text, turn}; a call event
    {type: call, actor, tool, name, wtype, op, obj, args, values, result, error, turn, i}. Edges are implicit and
    computed on demand: provenance (a write's value -> the earlier customer turns / tool results that contain it),
    order (event index), same object (obj)."""

    def __init__(self, spec: dict):
        self.spec = spec
        self.events: list[dict] = []
        self.turn = 0
        self.err = re.compile(spec.get("error_re") or r"^\s*error\b", re.I)
        self.listing = re.compile(spec.get("listing_re") or r"(?!x)x", re.I)

    def add_customer(self, text: str) -> None:
        self.turn += 1
        self.events.append({"type": "customer", "text": str(text or ""), "turn": self.turn, "i": len(self.events)})

    def add_call(self, tool: str, args, result, actor: str = "agent", error: bool | None = None) -> dict:
        e = effective(tool, args if isinstance(args, dict) else parse_json(args) if isinstance(args, str) else {},
                      self.spec)
        res = result if isinstance(result, str) else json.dumps(result, ensure_ascii=False, default=str)
        ev = {"type": "call", "actor": actor, **e, "values": leaf_values(e["args"]), "result": res or "",
              "error": bool(error) if error is not None else bool(self.err.search(res or "")),
              "turn": self.turn, "i": len(self.events)}
        self.events.append(ev)
        return ev

    def pending(self, tool: str, args, actor: str = "agent") -> dict:
        """A proposed (not executed) call as a write node at the end of the graph."""
        e = effective(tool, args if isinstance(args, dict) else parse_json(args) if isinstance(args, str) else {},
                      self.spec)
        return {"type": "call", "actor": actor, **e, "values": leaf_values(e["args"]), "result": "", "error": False,
                "turn": self.turn, "i": len(self.events)}

    # --- provenance edges of one write node
    def provenance(self, w: dict) -> dict:
        """value -> sources among the events before w: "customer" (a customer turn contains it), "result:<wtype>" (a
        tool result contains it). [] = no provenance edge."""
        prior = self.events[:w["i"]]
        cust = [e["text"] for e in prior if e["type"] == "customer"]
        res = [(e["wtype"], e["result"]) for e in prior if e["type"] == "call"]
        out = {}
        for v in w.get("values") or []:
            src = []
            if any(value_in(v, t) for t in cust):
                src.append("customer")
            src += [f"result:{wt}" for wt, r in res if value_in(v, r)]
            out[v] = list(dict.fromkeys(src))
        return out

    # --- [discover 12-10] typed provenance of each argument of one write node (success/failure contrast features)
    def arg_sources(self, w: dict) -> dict:
        """argkey -> sorted labels of where its value came from, among the events before w:
        "customer" (a customer turn contains it), "<R>" (the result of an earlier read of write-type/tool R contains it),
        "<R>=same" (additionally that read's arguments share an id-like value with w's other arguments: same entity).
        [] = no source. Keys whose value is trivial or free text (leaf_values filter) are omitted."""
        if w.get("missing"):
            return {}
        flat = flat_args(w.get("args") or {})
        if not flat:
            return {}
        prior = self.events[:w["i"]]
        cust = [e["text"] for e in prior if e["type"] == "customer"]
        reads = [e for e in prior if e["type"] == "call" and e["op"] == "read" and not e.get("error")]
        out = {}
        for k, v in flat.items():
            ids_other = {x for kk, x in flat.items() if kk != k and ID_LIKE.search(x)}
            lab = set()
            if any(value_in(v, t) for t in cust):
                lab.add("customer")
            for r in reads:
                if value_in(v, r["result"]):
                    lab.add(r["wtype"])
                    rv = set(flat_args(r.get("args") or {}).values())
                    if ids_other & rv:
                        lab.add(r["wtype"] + "=same")
            out[k] = sorted(lab)
        return out

    def predicates(self, w: dict) -> dict:
        """Structural predicates of write node w (True = the structure is present). None = not applicable."""
        prior = self.events[:w["i"]]
        calls = [e for e in prior if e["type"] == "call"]
        reads = [e for e in calls if e["op"] == "read"]
        p = {}
        if w.get("missing"):
            p["no_provenance"] = p["customer_only_value"] = None
        else:
            prov = self.provenance(w)
            p["no_provenance"] = any(not s for s in prov.values())
            p["customer_only_value"] = any(s == ["customer"] for s in prov.values())
        p["no_read_target"] = None if w.get("obj", "other") == "other" else not any(r["obj"] == w["obj"] for r in reads)
        pol = self.spec.get("policy_read")
        if pol:
            last_c = max([e["i"] for e in prior if e["type"] == "customer"] or [-1])
            p["no_policy_since_turn"] = not any(r["wtype"] == pol and r["i"] > last_c for r in reads)
        else:
            p["no_policy_since_turn"] = None
        errs = [e for e in calls if e["error"]]
        p["repeated_failing"] = len(errs) >= 2 or any(e["wtype"] == w["wtype"] for e in errs)
        inc = False
        for r in reads:
            if r["obj"] == w.get("obj") and self.listing.search(r["result"] or ""):
                if not any(x["wtype"] == r["wtype"] and x["i"] > r["i"] for x in reads):
                    inc = True
        p["incomplete_listing"] = inc
        for o in self.spec.get("read_objs") or []:
            p[f"no_read_{o}"] = not any(r["obj"] == o for r in reads)
        feats = [f for f in self.spec.get("src_feats") or [] if f.get("wtype") == w.get("wtype")]
        if feats:
            src = self.arg_sources(w)
            for f in feats:
                labs = src.get(f["key"])
                p[lacks_name(f["key"], f["label"])] = None if labs is None else not label_has(labs, f["label"])
        return p


# ------------------------------------------------------------------ core: the note (this run's data only)
def hint_line(pred: str, w: dict, g: RunGraph) -> str:
    tool = w["name"]
    if pred.startswith("lacks:"):
        _, key, label = pred.split(":", 2)
        val = flat_args(w.get("args") or {}).get(key)
        now = g.arg_sources(w).get(key) or []
        have = ("came from nowhere you have seen in this conversation" if not now else
                "came only from " + " and ".join(label_text(x) for x in now if not x.endswith("=same")))
        return (f"in runs where this kind of {tool} call succeeded, its '{key}' value came from {label_text(label)}; "
                f"here '{key}' = {val!r} {have}")
    if pred in ("no_provenance", "customer_only_value"):
        prov = g.provenance(w)
        if pred == "no_provenance":
            vals = [v for v, s in prov.items() if not s][:4]
            return (f"the value(s) {', '.join(repr(v) for v in vals)} in this {tool} call do not appear in anything the "
                    f"customer said or any tool result so far in this conversation")
        vals = [v for v, s in prov.items() if s == ["customer"]][:4]
        return (f"the value(s) {', '.join(repr(v) for v in vals)} in this {tool} call come only from the customer's "
                f"words; no record you looked up in this conversation contains them")
    if pred == "no_read_target":
        return f"you have not looked up any {w['obj']} record in this conversation before this {tool} call"
    if pred == "no_policy_since_turn":
        return (f"you have not consulted the policy source ({g.spec.get('policy_read')}) since the customer's last "
                f"message, before this {tool} call")
    if pred == "repeated_failing":
        n = sum(1 for e in g.events if e["type"] == "call" and e["error"])
        return f"{n} earlier tool call(s) in this conversation returned errors, and this {tool} call follows them"
    if pred == "incomplete_listing":
        return f"a {w['obj']} listing you read in this conversation looked incomplete and was not continued"
    if pred.startswith("no_read_"):
        return f"you have not looked up any {pred[len('no_read_'):]} information in this conversation before this {tool} call"
    return f"structure '{pred}' holds for this {tool} call"


def note_text(items: list) -> str:
    """items: [(rule, line)]. One note for one withdrawn turn."""
    s = ["[Check before this action] Your call was not executed yet. A check on this conversation found:"]
    for r, line in items:
        st = r.get("stats") or {}
        rate = ""
        if st.get("fail_true") is not None and st.get("fail_false") is not None:
            rate = (f" (in earlier runs, this kind of call failed its check {st['fail_true']:.0%} of the time when this "
                    f"held, {st['fail_false']:.0%} otherwise)")
        extra = f" {r['extra'].strip()}" if r.get("extra") else ""
        line, _sep, inst = line.partition("\x1f")   # [v8.3 FINAL4] instantiation sentence after the rule text
        inst = f" {inst.strip().rstrip('.')}." if inst.strip() else ""
        s.append(f"- {line[0].upper() + line[1:]}{rate}.{extra}{inst}")
    s.append("If something is missing, get it first (look it up or ask the customer); then make the call again, "
             "changed if needed. If the call is already right, make it again unchanged.")
    return "\n".join(s)


def match_rules(rules: list, w: dict, preds: dict, fired: set) -> list:
    """Delivered rules whose write type matches w and whose predicate holds, not fired yet in this run."""
    out = []
    for r in rules:
        if r.get("rid") in fired or r.get("pred") not in preds:
            continue
        if r.get("wtype") not in ("*", w["wtype"]):
            continue
        if preds.get(r["pred"]) is True:
            out.append(r)
    return out


# ------------------------------------------------------------------ appworld: run graph from AppWorld's own API call log
COMPLETE = "supervisor.complete_task"
FULL_PAGE = "[page full: more results may exist]"   # appended to a paged read that returned a full page (listing_re)
LISTING_RE = r"\[page full: more results may exist\]"


class Routes:
    """API routes from spec["aw_routes"]: rows [METHOD, path template, "app.api", [param names], page_limit default]."""

    def __init__(self, rows):
        self.by_method: dict = {}
        self.by_name: dict = {}
        for m, path, name, params, pld in rows or []:
            segs = path.strip("/").split("/")
            rec = {"method": m.lower(), "path": path, "name": name, "params": list(params or []),
                   "page_limit": pld, "paged": "page_index" in (params or []),
                   "res": "/".join(s for s in segs[1:] if not s.startswith("{")) or segs[0]}
            self.by_method.setdefault(m.lower(), []).append((segs, rec))
            self.by_name[name] = rec

    def match(self, method: str, url: str):
        """-> (route or None, path params, path). Literal segments must match, '{x}' matches anything; the route with
        the most literal segments wins (e.g. /spotify/songs/library before /spotify/songs/{song_id})."""
        path = re.sub(r"^[a-z]+://[^/]+", "", str(url or "")).split("?")[0]
        segs = path.strip("/").split("/")
        best, best_lit, best_pp = None, -1, {}
        for tsegs, rec in self.by_method.get(str(method or "").lower(), []):
            if len(tsegs) != len(segs):
                continue
            lit, pp, ok = 0, {}, True
            for t, s in zip(tsegs, segs):
                if t.startswith("{") and t.endswith("}"):
                    pp[t[1:-1]] = s
                elif t == s:
                    lit += 1
                else:
                    ok = False
                    break
            if ok and lit > best_lit:
                best, best_lit, best_pp = rec, lit, pp
        return best, best_pp, path


def _path_value(s: str):
    return int(s) if re.fullmatch(r"-?\d+", str(s)) else s


def clean_args(name: str, args: dict, spec: dict) -> dict:
    """Arguments that are not decisions of the agent are dropped: access_token everywhere, complete_task's status."""
    d = spec.get("drop_args") or {}
    drop = set(d.get("*") or []) | set(d.get(name) or [])
    return {k: v for k, v in (args or {}).items() if k not in drop}


def full_page(text: str, data: dict, route: dict) -> bool:
    try:
        o = json.loads(text)
    except Exception:  # noqa: BLE001
        return False
    if not isinstance(o, list):
        return False
    pl = data.get("page_limit", route.get("page_limit")) if isinstance(data, dict) else route.get("page_limit")
    try:
        return pl is not None and len(o) == int(pl) and len(o) > 0
    except (TypeError, ValueError):
        return False


# [aw 12-10 #5] field-level provenance (AppWorld only): API responses are JSON, so a written value's source is a
# response in which it appears as a FIELD VALUE (exact, case-insensitive after trimming; numbers by value), not as a
# substring of the whole response text. The task text (natural language) keeps the substring rule (core value_in).
ID_KEY = re.compile(r"(?:^|_)ids?$|^(?:email|email_address|phone_number|username)$", re.I)


def _jsonable(o):
    iso = getattr(o, "isoformat", None)
    return iso() if callable(iso) else str(o)


def _norm(s) -> str:
    return str(s).strip().casefold()


def field_values(text):
    """-> (strings, numbers) of the scalar field values of a JSON response text (strings normalised, numeric strings
    also as numbers), or None when the text is not JSON (then the core substring rule is used)."""
    t = str(text or "")
    if t.endswith(FULL_PAGE):
        t = t[:-len(FULL_PAGE)].rstrip("\n")
    try:
        o = json.loads(t)
    except Exception:  # noqa: BLE001
        return None
    strs, nums = set(), set()

    def walk(v):
        if isinstance(v, dict):
            for x in v.values():
                walk(x)
        elif isinstance(v, list):
            for x in v:
                walk(x)
        elif isinstance(v, bool) or v is None:
            return
        elif isinstance(v, (int, float)):
            nums.add(float(v))
        else:
            s = _norm(v)
            strs.add(s)
            if NUM.fullmatch(s):
                f = _num(s)
                if f is not None:
                    nums.add(f)
    walk(o)
    return strs, nums


def value_from(v: str, fv) -> bool:
    s = _norm(v)
    if NUM.fullmatch(s):
        f = _num(s)
        if f is not None:
            return f in fv[1]
    return s in fv[0]


# [aw 12-10] context (scope) and episode-level predicates. The CAUSE of a relation is still the agent's action or
# omission at a node; the task type only conditions it. All of them are computed by code from the task text and the
# call log (+ the previous execution's output for last_exec_error), identically offline and at call time.
CTX_PREDS = ["ctx_question", "ctx_operation"]
EPISODE_PREDS = ["answer_given", "no_write_yet", "last_exec_error", "target_app_unwritten"]
Q_START = re.compile(r"^(what|how|which|who|whom|whose|when|where|why|is|are|was|were|do|does|did|can|could|name|"
                     r"give me|tell me|find out)\b", re.I)


def task_instruction(text: str) -> str:
    """The instruction part of the task message (after "Task:"; the whole text if there is no such line)."""
    m = re.search(r"Task:\s*(.+)", str(text or ""), re.S)
    return (m.group(1) if m else str(text or "")).strip()


def task_context(text: str) -> dict:
    """ctx_question: the task asks for information to be returned = some sentence of the instruction (quoted strings
    removed) ends with "?" or starts with a question word (what / how / which / who / when / where / why / is / are /
    was / were / do / does / did / can / could / name / give me / tell me / find out). ctx_operation = not
    ctx_question (the task asks for changes). Train + dev (147 tasks): 147/147 agree with the evaluation (question =
    the task has an "assert no model changes" check, operation = it has "model changes match" checks)."""
    s = re.sub(r'"[^"]*"', '""', task_instruction(text))
    sents = [x.strip() for x in re.split(r"(?<=[.?!])\s+", s) if x.strip()]
    q = any(x.endswith("?") or Q_START.match(x) for x in sents)
    return {"ctx_question": q, "ctx_operation": not q}


def task_apps(text: str, apps: list) -> list:
    low = task_instruction(text).lower()
    return [a for a in apps if a not in ("supervisor", "api_docs")
            and (re.search(rf"\b{re.escape(a)}\b", low) or ("_" in a and a.replace("_", " ") in low))]


def exec_failed(output) -> bool:
    """An execute_code output is an error (AppWorld: "Execution failed. Traceback: ...")."""
    return str(output or "").lstrip().startswith("Execution failed")


def mark_prev_exec(g, outputs: list) -> None:
    """Offline: the complete_task call that ended the episode (the first one without an error) ran in the last code
    block, so its previous execution = the second-to-last block; prev_exec_error = that output was an error (False
    when the episode had one block). The call-time guard gets the same bit from the middleware's state file."""
    for e in g.events:
        if e["type"] == "call" and e["name"] == COMPLETE and not e["error"]:
            e["prev_exec_error"] = exec_failed(outputs[-2]) if len(outputs) >= 2 else False
            return


def aw_runtime_preds(spec: dict) -> list:
    """Predicates the plugin can check at call time on AppWorld: the core's + context + episode predicates."""
    return runtime_preds(spec) + CTX_PREDS + EPISODE_PREDS


def split_pred(p: str) -> tuple:
    """Composite predicate "[!]base[@ctx]" -> (base, negated, ctx or None). = relations.split_pred (tests check it)."""
    base, _, cx = str(p).partition("@")
    neg = base.startswith("!")
    return base.lstrip("!"), neg, (cx or None)


def eval_pred(p: str, preds: dict):
    """Value of a (composite) rule predicate from a node's base predicates, exactly as relations.eval_pred (the
    offline side; tests check equality): "!b" = not b; "b@ctx" = b where ctx is True, None elsewhere; None stays None
    (None = not applicable = the rule does not fire)."""
    base, neg, cx = split_pred(p)
    v = preds.get(base)
    if v is None:
        return None
    v = (not v) if neg else bool(v)
    if cx is not None:
        return v if preds.get(cx) is True else None
    return v


def aw_match_rules(rules: list, w: dict, preds: dict, fired: set) -> list:
    """Delivered rules that fire at node w: write type matches (a '*' rule skips its except_wtypes), not fired yet in
    this run, and eval_pred(rule pred) is True (composite "!b" / "b@ctx" predicates included)."""
    out = []
    for r in rules:
        if r.get("rid") in fired or r.get("wtype") not in ("*", w.get("wtype")):
            continue
        if w.get("wtype") in (r.get("except_wtypes") or []):
            continue
        if eval_pred(str(r.get("pred") or ""), preds) is True:
            out.append(r)
    return out


CTX_TEXT = {"ctx_operation": "this task asks you to make changes in the apps",
            "ctx_question": "this task asks for information to be returned (a question)"}
NEG_TEXT = {"answer_given": "this {tool} call returns no answer",
            "no_write_yet": "an API call that changed app data already succeeded before this {tool} call",
            "last_exec_error": "the previous code execution did not end in an error",
            "target_app_unwritten": "every app the task names that you read was also changed before this {tool} call",
            "repeated_failing": "no earlier API calls in this task returned errors before this {tool} call"}


def aw_hint_line(pred: str, w: dict, g) -> str:
    """The note line of a (composite) predicate: "<condition>; <action / omission>"."""
    base, neg, cx = split_pred(pred)
    if neg:
        line = NEG_TEXT.get(base, "structure '{b}' does not hold for this {tool} call").format(tool=w["name"], b=base)
    else:
        line = _base_hint(base, w, g)
    return f"{CTX_TEXT.get(cx, cx)}; {line}" if cx else line


def _base_hint(pred: str, w: dict, g) -> str:
    tool = w["name"]
    if pred == "ctx_question":
        return (f"this task asks for information to be returned (a question), and this {tool} call would change app "
                f"data")
    if pred == "ctx_operation":
        return f"this task asks for changes to be made in the apps, and this {tool} call follows"
    if pred == "answer_given":
        return f"this {tool} call returns an answer ({str((w.get('args') or {}).get('answer'))[:60]!r})"
    if pred == "no_write_yet":
        return f"no API call that changes app data has succeeded in this task before this {tool} call"
    if pred == "last_exec_error":
        return f"the previous code execution ended in an error, and this {tool} call follows it"
    if pred == "target_app_unwritten":
        apps = g.unwritten_task_apps(w) if hasattr(g, "unwritten_task_apps") else []
        return (f"you read the {', '.join(apps) or 'named'} app(s) the task names but made no change in them before "
                f"this {tool} call")
    return hint_line(pred, w, g)


class AWRunGraph(RunGraph):
    """RunGraph with field-level provenance for API responses (provenance, arg_sources; predicates and hint_line use
    them). '<R>=same': the read R's own arguments share an id value (an argument named *_id / *_ids / email /
    phone_number / username, or an id-like value) with the write's other arguments."""

    def __init__(self, spec: dict):
        super().__init__(spec)
        self._fvc: dict = {}

    def _has(self, v: str, e: dict) -> bool:
        k = e.get("i")
        if k not in self._fvc:
            self._fvc[k] = field_values(e.get("result"))
        fv = self._fvc[k]
        return value_in(v, e.get("result") or "") if fv is None else value_from(v, fv)

    def provenance(self, w: dict) -> dict:
        prior = self.events[:w["i"]]
        cust = [e["text"] for e in prior if e["type"] == "customer"]
        calls = [e for e in prior if e["type"] == "call"]
        out = {}
        for v in w.get("values") or []:
            src = ["customer"] if any(value_in(v, t) for t in cust) else []
            src += [f"result:{e['wtype']}" for e in calls if self._has(v, e)]
            out[v] = list(dict.fromkeys(src))
        return out

    def arg_sources(self, w: dict) -> dict:
        if w.get("missing"):
            return {}
        flat = flat_args(w.get("args") or {})
        if not flat:
            return {}
        prior = self.events[:w["i"]]
        cust = [e["text"] for e in prior if e["type"] == "customer"]
        reads = [e for e in prior if e["type"] == "call" and e["op"] == "read" and not e.get("error")]
        out = {}
        for k, v in flat.items():
            ids_other = {_norm(x) for kk, x in flat.items()
                         if kk != k and (ID_KEY.search(kk.split(".")[-1].split("[")[0]) or ID_LIKE.search(x))}
            lab = set()
            if any(value_in(v, t) for t in cust):
                lab.add("customer")
            for r in reads:
                if self._has(v, r):
                    lab.add(r["wtype"])
                    if ids_other & {_norm(x) for x in flat_args(r.get("args") or {}).values()}:
                        lab.add(r["wtype"] + "=same")
            out[k] = sorted(lab)
        return out

    # --- [aw 12-10] context + episode-level predicates (on top of the core's)
    def task_text(self) -> str:
        return next((e["text"] for e in self.events if e["type"] == "customer"), "")

    def unwritten_task_apps(self, w: dict) -> list:
        prior = [e for e in self.events[:w["i"]] if e["type"] == "call" and not e.get("error")]
        read = {e["obj"] for e in prior if e["op"] == "read"}
        written = {e["obj"] for e in prior if e["op"] == "write" and e["name"] != COMPLETE}
        return [a for a in task_apps(self.task_text(), list(self.spec.get("read_objs") or []))
                if a in read and a not in written]

    def predicates(self, w: dict) -> dict:
        p = super().predicates(w)
        text = self.task_text()
        ctx = task_context(text) if text else {k: None for k in CTX_PREDS}
        p.update(ctx)
        if w.get("name") != COMPLETE and w.get("wtype") != COMPLETE:
            p.update({k: None for k in EPISODE_PREDS})
            return p
        prior = [e for e in self.events[:w["i"]] if e["type"] == "call" and not e.get("error")]
        args = w.get("args") or {}
        p["answer_given"] = None if w.get("missing") else args.get("answer") not in (None, "")
        p["no_write_yet"] = not any(e["op"] == "write" and e["name"] != COMPLETE for e in prior)
        p["last_exec_error"] = w.get("prev_exec_error")
        named = task_apps(text, list(self.spec.get("read_objs") or []))
        read = {e["obj"] for e in prior if e["op"] == "read"}
        p["target_app_unwritten"] = None if not any(a in read for a in named) else bool(self.unwritten_task_apps(w))
        return p


def graph_from_log(spec: dict, task_text: str, calls: list, responses: list, routes: Routes | None = None):
    """The run graph of one AppWorld run from its API call log. One customer event = the task message the agent got
    (supervisor name / email / phone + instruction); then one call event per API request, in order: name "app.api"
    (route matched from method + url), args = path params + request data minus clean_args drops, result = the
    response text (+ FULL_PAGE when a paged read returned a full page), error = HTTP status >= 400 or no response.
    The graph is an AWRunGraph (field-level provenance); the call-time guard and the offline adapter both use this."""
    routes = routes or Routes(spec.get("aw_routes"))
    g = AWRunGraph(spec)
    if task_text:
        g.add_customer(task_text)
    by_i = {r.get("i"): r for r in responses or [] if isinstance(r, dict)}
    for i, c in enumerate(calls or []):
        method = str(c.get("method") or "").lower()
        data = c.get("data") if isinstance(c.get("data"), dict) else {}
        route, pp, path = routes.match(method, c.get("url") or "")
        name = route["name"] if route else f"{method.upper()} {path}"
        args = {**{k: _path_value(v) for k, v in pp.items()}, **data}
        r = by_i.get(i)
        status = r.get("status") if r else None
        text = str(r.get("text") or "") if r else ""
        err = r is None or status is None or (isinstance(status, int) and status >= 400)
        if route is not None and route["paged"] and not err and full_page(text, data, route):
            text = text + "\n" + FULL_PAGE
        ev = g.add_call(name, clean_args(name, args, spec), text, actor="agent", error=err)
        ev["status"], ev["log_i"], ev["res"] = status, i, (route or {}).get("res")
        if name == COMPLETE:
            ev["task_status"] = data.get("status")
    return g


def read_jsonl(p) -> list:
    out = []
    with open(p, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


AW_WORDS = [   # the core's τ³ wording -> AppWorld wording (only the note text; the predicates are the same)
    ("Your call was not executed yet.",
     "Your code was NOT executed: nothing in it ran, no API call was made, variables are unchanged."),
    ("anything the customer said or any tool result", "the task description or any API response"),
    ("something the customer said", "the task description"),
    ("the customer's words", "the task description"),
    ("look it up or ask the customer", "look it up with the apps' APIs"),
    ("then make the call again, changed if needed. If the call is already right, make it again unchanged.",
     "then write the code again, changed if needed. If it is already right, send the same code again."),
    ("tool call", "API call"),
    ("tool result", "API response"),
    ("this conversation", "this task"),
]
AW_WORDS_CALL = [   # the same for the call-time guard: the code ran up to this API call, the call itself was not made
    ("Your call was not executed yet.",
     "This API call was NOT made (the code before it in this block already ran; the code after it did not)."),
    ("then make the call again, changed if needed. If the call is already right, make it again unchanged.",
     "then make this API call again (with the code that should follow it), changed if needed. If the call is "
     "already right, make it again unchanged."),
] + AW_WORDS[1:5] + AW_WORDS[6:]
NOTE_HEAD = "[Check before this action]"


def aw_text(s: str, words=None) -> str:
    for a, b in (AW_WORDS if words is None else words):
        s = s.replace(a, b)
    return s


# ------------------------------------------------------------------ appworld: call-time guard (inside the AppWorld REPL)
class CallGuard:
    """[aw 12-10 #3] The check at the moment of the API call. Installed in the AppWorld REPL by a one-line prelude
    that the middleware puts before the first code block (V6AppWorldPluginMiddleware.prelude): every API function in
    `apis` is wrapped in place. When a WRITE API is called, the pending write node = the run graph so far (built by
    graph_from_log from the REPL's own API request tracker = the same calls / responses AppWorld writes to
    logs/api_calls.jsonl + api_responses.jsonl; the guard's own record of calls if the tracker has no responses) +
    this call with its REAL argument values (path parameters converted as the offline graph does). If a delivered
    rule's predicate holds, the call is not made and Exception(note) is raised: the model sees the note in the
    Output (this guard's frames are compiled as "<v6guard>", which AppWorld's traceback filter drops). Same contract
    as before: each rule at most once per run, at most max_vetoes per run, silent otherwise, and any internal error
    lets the call through."""

    def __init__(self, data: dict, apis):
        self.spec = data.get("spec") or {}
        self.rules = [r for r in data.get("rules") or [] if isinstance(r, dict)]
        self.max_vetoes = int(data.get("max_vetoes", 3))
        self.task_text = str(data.get("task_text") or "")
        self.state_path = data.get("state_path")
        self.routes = Routes(self.spec.get("aw_routes"))
        self.apis = apis
        self.rq = getattr(apis, "_requester", None) if apis is not None else None
        self.fired: set = set()
        self.vetoes = 0
        self.own: list = []
        self.errors = 0
        self.n_writes = 0

    def install(self) -> int:
        n = 0
        for app in list(self.apis.keys()):
            sub = self.apis[app]
            if not isinstance(sub, dict):
                continue
            for api in list(sub.keys()):
                fn = sub[api]
                if callable(fn) and not getattr(fn, "_v6", False) and not str(api).startswith("_"):
                    sub[api] = self.wrap(f"{app}.{api}", fn)
                    n += 1
        return n

    def wrap(self, name: str, fn):
        guard = self

        def call(*a, **kw):
            note = None
            try:
                note = guard.check(name, a, kw)
            except Exception:  # noqa: BLE001  fail-safe: the call goes through
                guard.errors += 1
            if note:
                raise Exception(note)
            try:
                res = fn(*a, **kw)
            except Exception as e:
                guard.record(name, kw, str(e), True)
                raise
            guard.record(name, kw, res, False)
            return res
        call._v6 = True
        call.__name__ = getattr(fn, "__name__", name)
        call.__doc__ = getattr(fn, "__doc__", None)
        return call

    def args_of(self, name: str, kw: dict) -> dict:
        args = json.loads(json.dumps(kw, default=_jsonable))
        path = (self.routes.by_name.get(name) or {}).get("path") or ""
        for k in list(args):
            if "{" + k + "}" in path:
                args[k] = _path_value(str(args[k]))
        return clean_args(name, args, self.spec)

    def record(self, name: str, kw: dict, res, err: bool) -> None:
        try:
            self.own.append((name, self.args_of(name, kw), res if isinstance(res, str) else
                             json.dumps(res, ensure_ascii=False, default=_jsonable), err))
        except Exception:  # noqa: BLE001
            self.errors += 1

    def graph(self):
        t = getattr(self.rq, "request_tracker", None) if self.rq is not None else None
        reqs = getattr(t, "requests", None) if t is not None else None
        resps = getattr(t, "responses", None) if t is not None else None
        if isinstance(reqs, list) and isinstance(resps, list) and len({r.get("i") for r in resps}) == len(reqs):
            calls = json.loads(json.dumps(reqs, default=_jsonable))
            return graph_from_log(self.spec, self.task_text, calls, resps, self.routes)
        g = AWRunGraph(self.spec)
        if self.task_text:
            g.add_customer(self.task_text)
        for name, args, res, err in self.own:
            ev = g.add_call(name, args, res, actor="agent", error=err)
            ev["res"] = (self.routes.by_name.get(name) or {}).get("res")
        return g

    def prev_exec_error(self):
        """The previous execute_code output was an error (the middleware writes it after every execution)."""
        try:
            with open(self.state_path, encoding="utf-8") as fh:
                return bool(json.loads(fh.read()).get("prev_exec_error"))
        except Exception:  # noqa: BLE001
            return None

    def check(self, name: str, a: tuple, kw: dict):
        """-> the note (str) when the call must not be made, else None."""
        if a or not self.rules or self.vetoes >= self.max_vetoes:
            return None
        if effective(name, {}, self.spec)["op"] != "write":
            return None
        self.n_writes += 1
        g = self.graph()
        w = g.pending(name, self.args_of(name, kw))
        if name == COMPLETE:
            w["prev_exec_error"] = self.prev_exec_error()
        rs = aw_match_rules(self.rules, w, g.predicates(w), self.fired)
        if not rs:
            return None
        items = [(r, aw_hint_line(r["pred"], w, g)) for r in rs[:2]]
        for r, _ in items:
            self.fired.add(r["rid"])
        self.vetoes += 1
        return aw_text(note_text(items), AW_WORDS_CALL)


# ------------------------------------------------------------------ [v8 2026-12-11] situational rules of causal classes
# (mainline/method.md §3.4.1 / §3.5; experiments/causal-evolve-v8/README.md). Placed inside the REPL prelude section
# (PRELUDE_START..PRELUDE_END) so the call-time guard uses it too; every other line is the v7 file, unchanged.
# A rule with pred ALWAYS fires at the first write of a matching write type in a run ('*' minus except_wtypes, or its
# own wtype); its note line is generic and the class's check sentence comes in the rule's "extra". Rules that share one
# rid (one causal class: one rule per write type of W_g, or one per structure predicate of Phi_g) fire once per run
# together (the fired set holds rids). Predicate rules (pred != ALWAYS) are matched exactly as in v7.
ALWAYS = "@always"
_V7_MATCH_AW, _V7_HINT_AW = aw_match_rules, aw_hint_line


def _fired_ids(fired: set) -> set:
    out = set()
    for x in fired:
        out |= set(str(x).split("+"))
    return out


def aw_match_rules(rules: list, w: dict, preds: dict, fired: set) -> list:
    """Match first. Show at most two distinct notes, reserving one slot for a new rule."""
    done = _fired_ids(fired)
    matches = _V7_MATCH_AW([r for r in rules if r.get("pred") != ALWAYS and r.get("rid") not in done],
                            w, preds, fired)
    matched = {r["rid"]: r for r in matches}
    for r in rules:
        if (r.get("pred") == ALWAYS and r["rid"] not in done
                and r.get("wtype") in ("*", w.get("wtype"))
                and w.get("wtype") not in (r.get("except_wtypes") or [])):
            matched.setdefault(r["rid"], r)
    ranked = sorted(matched.values(), key=lambda r: r.get("priority", []), reverse=True)
    if len(ranked) > 2 and not any(r.get("explore") for r in ranked[:2]):
        for r in ranked[2:]:
            if r.get("explore"):
                return [ranked[0], r]
    return ranked[:2]


def aw_hint_line(pred: str, w: dict, g) -> str:
    if pred == ALWAYS:
        inst = inst_sentence(w, g)
        return (f"before this {w.get('wtype')} API call, a check learned from earlier runs applies"
                + (INST_SEP + inst if inst else ""))
    return _V7_HINT_AW(pred, w, g)


# ------------------------------------------------------------------ [v8.3 FINAL4 2026-12-11] instantiation (this run's data)
# A situational (@always) note line gets ONE more sentence after the class's causal relation: the parameters of THIS
# write whose values have no read source in this run (no earlier read result contains them; at most the task description
# contains them), e.g. "Here 'amount' = '40' came from no read in this conversation". Generic for every class, only
# when such a parameter exists, values are the run's own data; any error -> no sentence (fail-open). The sentence
# travels behind a \x1f separator in the hint line and note_text puts it after the rule's extra text.
INST_SEP = "\x1f"


def inst_sentence(w: dict, g) -> str:
    try:
        if w.get("missing"):
            return ""
        flat = flat_args(w.get("args") or {})
        out = []
        for k, labs in sorted((g.arg_sources(w) or {}).items()):
            if [x for x in labs if x != "customer"] or k not in flat:
                continue
            how = 'came only from the task description, from no API response in this task' if "customer" in labs else 'came from no API response in this task (nothing read or stated contains it)'
            out.append(f"'{k}' = {str(flat[k])[:40]!r} {how}")
            if len(out) >= 3:
                break
        return ("Here " + "; ".join(out)) if out else ""
    except Exception:  # noqa: BLE001
        return ""


# ------------------------------------------------------------------ appworld: static parse of one proposed code block
def _app_of(node, aliases: dict):
    if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "apis":
        return node.attr
    if isinstance(node, ast.Name) and node.id in aliases:
        return aliases[node.id]
    return None


def arg_kind(node) -> tuple[str, Any]:
    """("literal", value) | ("variable", None) | ("expression", None)."""
    if isinstance(node, ast.Name):
        return "variable", None
    try:
        return "literal", ast.literal_eval(node)
    except Exception:  # noqa: BLE001
        return "expression", None


def code_calls(code: str, spec: dict, routes: Routes | None = None) -> list | None:
    """apis.<app>.<api>(...) calls written in one code block, in execution order (post-order: a call's arguments run
    before it), each {name, args: literal values only, kinds: key -> literal | variable | expression, star (a *args /
    **kwargs argument: keys unknown), line}. `x = apis.<app>` aliases are followed. Positional arguments are named by
    the API's documented parameter order. None = the code does not parse (AppWorld then runs nothing either)."""
    try:
        tree = ast.parse(str(code or "").strip())
    except SyntaxError:
        return None
    routes = routes or Routes(spec.get("aw_routes"))
    aliases = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            a = _app_of(node.value, {})
            if a:
                aliases[node.targets[0].id] = a
    out = []

    class V(ast.NodeVisitor):
        def visit_Call(self, node):  # noqa: N802
            self.generic_visit(node)   # arguments first (they run before the call)
            f = node.func
            app = _app_of(f.value, aliases) if isinstance(f, ast.Attribute) else None
            if not app:
                return
            name = f"{app}.{f.attr}"
            params = (routes.by_name.get(name) or {}).get("params") or []
            args, kinds, star = {}, {}, False
            items = []
            for j, a in enumerate(node.args):
                if isinstance(a, ast.Starred):
                    star = True
                    continue
                items.append((params[j] if j < len(params) else f"[{j}]", a))
            for kw in node.keywords:
                if kw.arg is None:
                    star = True
                    continue
                items.append((kw.arg, kw.value))
            for k, a in items:
                kind, val = arg_kind(a)
                kinds[k] = kind
                if kind == "literal":
                    args[k] = val
            out.append({"name": name, "args": args, "kinds": kinds, "star": star, "line": node.lineno})
    V().visit(tree)
    return out


def check_code(g, code: str, spec: dict, rules: list, fired: set, routes: Routes | None = None):
    """-> (items [(rule, line)], write node, call) for the first write call in the code block whose pending node
    matches a delivered rule; ([], None, None) when silent. The pending node sees the run graph so far plus the calls
    earlier in the same block (counted as made, result unknown: their values cannot be provenance sources)."""
    calls = code_calls(code, spec, routes)
    if not calls:
        return [], None, None
    g2 = type(g)(spec)
    g2.events, g2.turn = list(g.events), g.turn
    for c in calls:
        args = clean_args(c["name"], c["args"], spec)
        if effective(c["name"], {}, spec)["op"] == "write":
            w = g2.pending(c["name"], args)
            if c["name"] == COMPLETE:
                w["prev_exec_error"] = getattr(g, "prev_exec_error", None)
            preds = g2.predicates(w)
            rs = aw_match_rules(rules, w, preds, fired)
            if rs:
                return [(r, aw_hint_line(r["pred"], w, g2)) for r in rs[:2]], w, c
        g2.add_call(c["name"], args, "", error=False)
    return [], None, None


# ------------------------------------------------------------------ the middleware
_RUN_DIR = re.compile(r"^(.+)__[0-9a-f]{8}$")
PRELUDE_START = "# ------------------------------------------------------------------ core: values"
PRELUDE_END = "# ------------------------------------------------------------------ appworld: static parse"
PRELUDE_HEAD = "from __future__ import annotations\nimport json\nimport re\nfrom typing import Any\n"
PRELUDE_TAIL = ("\ntry:\n    _V6G = CallGuard(json.loads(_DATA), _apis)\n    _V6G.install()\nexcept Exception:\n"
                "    pass\n")
PY_LINE = re.compile(r'(File "<python-input>", line )(\d+)')
INSTALL_FAILED = re.compile(r"^Execution failed\. Traceback:\n(?:Syntax error|Usage of the following)")
STEM = {"no_provenance": "do not appear in", "customer_only_value": "come only from",
        "no_read_target": "record in this task before", "repeated_failing": "returned errors",
        "incomplete_listing": "listing you read", "no_policy_since_turn": "policy source",
        "ctx_question": "asks for information to be returned", "ctx_operation": "asks for changes to be made",
        "answer_given": "returns an answer", "no_write_yet": "no API call that changes app data",
        "last_exec_error": "previous code execution ended in an error", "target_app_unwritten": "app(s) the task names"}


def task_from_log_dir(log_dir) -> str | None:
    if not log_dir:
        return None
    p = Path(str(log_dir))
    for name in (p.name, p.parent.name):
        m = _RUN_DIR.match(name)
        if m:
            return m.group(1)
    return None


def api_log_dir(log_dir, task) -> Path | None:
    """<trial>/agent (the worker's log dir) -> <trial>/appworld/tasks/<task>/logs (scripts/appworld/run_eval.py)."""
    if not log_dir or not task:
        return None
    p = Path(str(log_dir))
    trial = p.parent if p.name == "agent" else p
    return trial / "appworld" / "tasks" / task / "logs"


def prelude_source() -> str:
    """The guard's source = this file's core + AppWorld graph + CallGuard sections (the same code the offline graph
    uses), run in its own namespace inside the AppWorld REPL."""
    t = Path(__file__).read_text(encoding="utf-8")
    a = t.index(PRELUDE_START)
    return PRELUDE_HEAD + t[a:t.index(PRELUDE_END, a)] + PRELUDE_TAIL


def prelude_line(data: dict) -> str:
    """ONE line (user line numbers shift by exactly one; the middleware shifts them back in the output)."""
    return ("exec(compile(" + repr(prelude_source()) + ", '<v6guard>', 'exec'), {'__name__': 'v6guard', "
            "'_apis': globals().get('apis'), '_DATA': " + repr(json.dumps(data, ensure_ascii=False)) + "})")


def _out_text(res):
    if isinstance(res, str):
        return res
    if isinstance(res, dict) and isinstance(res.get("result"), str):
        return res["result"]
    return None


def _with_text(res, text):
    if isinstance(res, str):
        return text
    if isinstance(res, dict) and isinstance(res.get("result"), str):
        return {**res, "result": text}
    return res


def rule_tail(r: dict) -> str:
    """The end of rule r's note line (stats + extra), as note_text renders it."""
    line = note_text([(r, "x")]).splitlines()[1]
    return aw_text(line[3:], AW_WORDS_CALL)


def rule_stem(r: dict) -> str:
    base, neg, _cx = split_pred(str(r.get("pred") or ""))
    if neg:
        return NEG_STEM.get(base, f"structure '{base}' does not hold")
    p = base
    if p.startswith("lacks:"):
        return f"its '{p.split(':', 2)[1]}' value came from"
    if p.startswith("no_read_") and p != "no_read_target":
        return f"have not looked up any {p[len('no_read_'):]} information"
    return STEM.get(p, p)


NEG_STEM = {"answer_given": "returns no answer", "no_write_yet": "already succeeded before",
            "last_exec_error": "did not end in an error", "target_app_unwritten": "was also changed before",
            "repeated_failing": "no earlier API calls"}


def rules_in_note(rules: list, note: str, fired: set) -> tuple[list, str | None]:
    """(rule ids, API name) of a note raised by the call-time guard (for the log only; the guard enforces)."""
    m = re.search(r"this (?:kind of )?([a-z_]+\.[a-z_0-9]+) (?:API )?call", note)
    api = m.group(1) if m else None
    lines = [x for x in note.splitlines() if x.startswith("- ")]
    out = []
    for x in lines:
        for r in rules:
            if r.get("rid") in fired or r.get("rid") in out:
                continue
            if r.get("wtype") not in ("*", api) or api in (r.get("except_wtypes") or []):
                continue
            cx = split_pred(str(r.get("pred") or ""))[2]
            low = x.lower()
            if rule_tail(r) not in x or rule_stem(r).lower() not in low or \
                    (cx and CTX_TEXT.get(cx, cx).lower() not in low):
                continue
            out.append(r["rid"])
            break
    return out, api


class V6AppWorldPluginMiddleware(Middleware):  # type: ignore[misc]
    def __init__(self, *, data_path: str, log_dir: str | None = None, task_id: str | None = None,
                 api_log: str | None = None, tool_name: str = "execute_code"):
        self.log_path = Path(log_dir) / "v6_plugin.jsonl" if log_dir else None
        self._lock = threading.RLock()
        self.task = task_id or task_from_log_dir(log_dir)
        self.tool_name = tool_name
        self.fired: set = set()
        self.vetoes = 0
        try:
            raw = Path(data_path).read_bytes()
            self.data = json.loads(raw)
            sha = hashlib.sha256(raw).hexdigest()[:16]
        except Exception as e:  # noqa: BLE001  fail-safe: no data -> no-op
            self.data, sha = {}, None
            self._log({"event": "plugin_error", "error": f"{type(e).__name__}: {e}"})
        self.spec = self.data.get("spec") or {}
        self.rules = [r for r in self.data.get("rules") or [] if isinstance(r, dict)]
        self.max_vetoes = int(self.data.get("max_vetoes", 3))
        self.routes = Routes(self.spec.get("aw_routes"))
        self.task_text = ""
        self.g = AWRunGraph(self.spec)
        self.api_dir = Path(api_log) if api_log else api_log_dir(log_dir, self.task)
        self.state_path = Path(log_dir) / "v6_state.json" if log_dir else None
        self.prev_exec_error = False   # AST fallback: the previous execution's output was an error
        self._write_state()
        # call-time guard (default) vs the AST pre-check (fallback: data "call_guard": false, or no prelude source)
        self.call_guard = bool(self.data.get("call_guard", True))
        self.installed = False
        if self.call_guard and self.rules:
            try:
                compile(prelude_source(), "<v6guard>", "exec")
            except Exception as e:  # noqa: BLE001
                self.call_guard = False
                self._log({"event": "error", "where": "prelude", "error": f"{type(e).__name__}: {str(e)[:300]}"})
        # AST fallback: active only if the log dir is where run_eval.py puts it (later refreshes can work); after
        # each execution: active iff the refresh worked
        self.fresh = bool(self.api_dir is not None and self.api_dir.parent.exists())
        self._refresh_err_logged = False
        self._log({"event": "init", "task": self.task, "data_sha": sha, "n_rules": len(self.rules),
                   "rules": [r.get("rid") for r in self.rules], "api_log": str(self.api_dir), "active": self.fresh,
                   "mode": "call_guard" if self.call_guard else "ast"})

    def _log(self, ev: dict) -> None:
        ev = {"t": round(time.time(), 3), **ev}
        if self.log_path is None:
            return
        with self._lock:
            try:
                with open(self.log_path, "a", encoding="utf-8") as f:
                    f.write(json.dumps(ev, ensure_ascii=False, default=str) + "\n")
            except Exception:  # noqa: BLE001
                pass

    # --- the task message (the "customer" event of the run graph)
    def set_task_text(self, text: str) -> None:
        with self._lock:
            self.task_text = str(text or "")
            if not self.g.events:
                self.g.add_customer(self.task_text)

    def before_agent(self, hook_input):
        try:
            if not self.task_text:
                for m in hook_input.messages:
                    if m.role == Role.USER and not (getattr(m, "metadata", None) or {}).get(TAG):
                        self.set_task_text(m.get_text_content())
                        break
        except Exception as e:  # noqa: BLE001
            self._log({"event": "error", "where": "before_agent", "error": f"{type(e).__name__}: {str(e)[:300]}"})
        return HookResult.no_changes() if HAVE_NEXAU else None

    # --- the run graph from the API log on disk (AST fallback)
    def refresh(self) -> bool:
        calls = read_jsonl(self.api_dir / "api_calls.jsonl")
        rp = self.api_dir / "api_responses.jsonl"
        resps = read_jsonl(rp) if rp.exists() else []
        if len({r.get("i") for r in resps}) != len(calls):
            raise ValueError(f"response log incomplete ({len(resps)} responses for {len(calls)} calls)")
        g = graph_from_log(self.spec, self.task_text, calls, resps, self.routes)
        with self._lock:
            self.g = g
        return True

    def check(self, code: str):
        with self._lock:
            self.g.prev_exec_error = self.prev_exec_error
            return check_code(self.g, code, self.spec, self.rules, self.fired, self.routes)

    def prelude(self) -> str:
        return prelude_line({"spec": self.spec, "rules": self.rules, "max_vetoes": self.max_vetoes,
                             "task_text": self.task_text,
                             "state_path": str(self.state_path.resolve()) if self.state_path else None})

    def _write_state(self) -> None:
        if self.state_path is None:
            return
        try:
            self.state_path.write_text(json.dumps({"prev_exec_error": bool(self.prev_exec_error)}))
        except Exception:  # noqa: BLE001
            pass

    def _with_code(self, params, code: str):
        """The same call with new code: NexAU runs the tool with params.execution_params (parameters is the record)."""
        new = {"parameters": {**(params.parameters or {}), "code": code}}
        ep = getattr(params, "execution_params", None)
        if isinstance(ep, dict):
            new["execution_params"] = {**ep, "code": code}
        try:
            from dataclasses import is_dataclass, replace
            if is_dataclass(params):
                return replace(params, **new)
        except Exception:  # noqa: BLE001
            pass
        for k, v in new.items():
            setattr(params, k, v)
        return params

    def wrap_tool_call(self, params, call_next):
        prepended = False
        if params.tool_name == self.tool_name and self.rules:
            if self.call_guard:
                try:
                    code = str((params.parameters or {}).get("code") or "")
                    if not self.installed and code.strip():
                        ast.parse(code.strip())   # a block that does not parse runs nothing: install next time
                        params = self._with_code(params, self.prelude() + "\n" + code.strip())
                        prepended = True
                except SyntaxError:
                    pass
                except Exception as e:  # noqa: BLE001
                    self._log({"event": "error", "where": "prelude", "error": f"{type(e).__name__}: {str(e)[:300]}"})
            else:
                try:
                    if self.vetoes < self.max_vetoes and self.fresh:
                        code = (params.parameters or {}).get("code") or ""
                        items, w, c = self.check(code)
                        if items:
                            for r, _ in items:
                                self.fired.add(r["rid"])
                            self.vetoes += 1
                            text = aw_text(note_text(items))
                            self._log({"event": "veto", "mode": "ast", "rules": [r["rid"] for r, _ in items],
                                       "tool": w["name"], "wtype": w["wtype"], "line": c.get("line"),
                                       "kinds": c.get("kinds"), "n_vetoes": self.vetoes, "hint": text})
                            return text   # the code is not executed; NexAU wraps this as {"result": text}
                except Exception as e:  # noqa: BLE001
                    self._log({"event": "error", "where": "check", "error": f"{type(e).__name__}: {str(e)[:300]}"})
        res = call_next(params)
        if params.tool_name != self.tool_name:
            return res
        try:
            out = _out_text(res)
            if prepended:
                self.installed = out is not None and not INSTALL_FAILED.match(out)
                if out is not None:
                    out = PY_LINE.sub(lambda m: m.group(1) + str(max(1, int(m.group(2)) - 1)), out)
                    res = _with_text(res, out)
                self._log({"event": "install", "ok": self.installed})
            if self.call_guard and out and NOTE_HEAD in out:
                note = out[out.index(NOTE_HEAD):]
                rids, api = rules_in_note(self.rules, note, self.fired)
                self.fired |= set(rids)
                self.vetoes += 1
                self._log({"event": "veto", "mode": "call", "rules": rids, "tool": api, "wtype": api,
                           "n_vetoes": self.vetoes, "hint": note})
            if out is not None:
                self.prev_exec_error = exec_failed(out)
                self._write_state()
        except Exception as e:  # noqa: BLE001
            self._log({"event": "error", "where": "after", "error": f"{type(e).__name__}: {str(e)[:300]}"})
        try:
            if self.api_dir is not None:
                self.fresh = self.refresh()
        except Exception as e:  # noqa: BLE001
            self.fresh = False
            if not self._refresh_err_logged:
                self._refresh_err_logged = True
                self._log({"event": "refresh_failed", "error": f"{type(e).__name__}: {str(e)[:300]}"})
        return res


# ------------------------------------------------------------------ [v8 review 12-11 #5] log situational fires on AW
# (host side, outside the prelude): the merged @always line ("... API call, a check learned from earlier runs
# applies") is logged with its rule ids ('SR001+SR005', the id the REPL guard added to its fired set), so the
# loop's exception estimate (classes.fired_tasks) sees where each situational rule fired. Predicate lines: v7.
_V7_RULES_IN_NOTE = rules_in_note
ALWAYS_MARK = "a check learned from earlier runs applies"


def rules_in_note(rules: list, note: str, fired: set) -> tuple[list, str | None]:
    out, api = _V7_RULES_IN_NOTE([r for r in rules if r.get("pred") != ALWAYS], note, fired)
    if ALWAYS_MARK in note.lower():
        m = re.search(r"this ([a-z_]+\.[a-z_0-9]+) api call, " + ALWAYS_MARK, note.lower())
        api = api or (m.group(1) if m else None)
        if m:
            merged = aw_match_rules([r for r in rules if r.get("pred") == ALWAYS], {"wtype": m.group(1)}, {}, fired)
            # The call guard may show a predicate note in the other slot. Only
            # log ALWAYS rules whose text was actually rendered in this note.
            out = [r["rid"] for r in merged if rule_tail(r) in note] + out
    return out, api

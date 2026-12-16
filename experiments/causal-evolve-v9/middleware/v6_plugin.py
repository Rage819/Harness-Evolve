"""v6 test-time plugin: structural check before a write (experiments/causal-evolve-v6; design
mainline/method_contrast_layer_draft_2026-12-07.md §6).

FIXED framework code. The loop never edits this file (pinned by sha256 in guard.py / loop.MW_SHA); each workspace gets
a byte copy plus the data file v6_plugin.json written by the loop. No network, no model calls.

This one file holds
  1. the CORE (pure python, no NexAU import needed): the incremental run graph of one run (customer turns, tool calls
     with their results, read / write classification, object types, value provenance) and the structural predicates
     around a write node. The offline graph builder (graph.py) imports this same code, so the predicates the loop
     learns from are computed exactly as the plugin computes them at test time;
  2. the NexAU middleware V6PluginMiddleware:
       before_agent   records each customer message (τ³: one agent.run() per customer turn);
       wrap_tool_call records every executed call and its result (the run graph grows incrementally);
       after_model    when the model proposes a write call, the write node is matched against the delivered relations
                      (rules: predicate + write type, '*' = any write); if a rule's predicate holds (the "failure side"
                      structure is present), the proposed turn is withdrawn (no call executed), ONE note built from
                      this run's own data is added, and the model decides again (force_continue). Silent otherwise.
                      Each rule at most once per run, at most max_vetoes withdrawals per run.
Any error -> no change (the run goes on as without the plugin). Log: <log_dir>/v6_plugin.jsonl
  init {task, data_sha, n_rules}; veto {rules, tool, wtype, hint}; error {where, error}.
Nothing from other tasks is ever shown: the note has only this run's values / tool names and type-level rates.
"""
from __future__ import annotations

import hashlib
import json
import re
import threading
import time
from pathlib import Path
from typing import Any

try:   # the core must import without NexAU (graph.py, tests)
    from nexau.archs.main_sub.execution.hooks import (  # type: ignore
        AfterModelHookInput, BeforeAgentHookInput, HookResult, Middleware)
    from nexau.core.messages import Message, Role, TextBlock  # type: ignore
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
        s.append(f"- {line[0].upper() + line[1:]}{rate}.{extra}")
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


# ------------------------------------------------------------------ the middleware
_RUN_DIR = re.compile(r"^(.+)__[0-9a-f]{8}$")


def task_from_log_dir(log_dir) -> str | None:
    if not log_dir:
        return None
    p = Path(str(log_dir))
    for name in (p.name, p.parent.name):
        m = _RUN_DIR.match(name)
        if m:
            return m.group(1)
    return None


def _result_text(r: Any) -> str:
    if isinstance(r, dict) and "result" in r:
        r = r["result"]
        if isinstance(r, dict) and "result" in r:
            r = r["result"]
    return r if isinstance(r, str) else json.dumps(r, ensure_ascii=False, default=str)


class V6PluginMiddleware(Middleware):  # type: ignore[misc]
    def __init__(self, *, data_path: str, log_dir: str | None = None, task_id: str | None = None):
        self.log_path = Path(log_dir) / "v6_plugin.jsonl" if log_dir else None
        self._lock = threading.RLock()
        self.task = task_id or task_from_log_dir(log_dir)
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
        self.g = RunGraph(self.spec)
        self._seen_customer: set = set()
        self._log({"event": "init", "task": self.task, "data_sha": sha, "n_rules": len(self.rules),
                   "rules": [r.get("rid") for r in self.rules]})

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

    def before_agent(self, hook_input):
        try:
            for m in reversed(hook_input.messages):
                if m.role == Role.USER and not (getattr(m, "metadata", None) or {}).get(TAG):
                    t = m.get_text_content()
                    if t.startswith("Tool execution results:"):
                        continue
                    key = (str(getattr(m, "id", "")), t)
                    if key not in self._seen_customer:
                        self._seen_customer.add(key)
                        with self._lock:
                            self.g.add_customer(t)
                    break
        except Exception as e:  # noqa: BLE001
            self._log({"event": "error", "where": "before_agent", "error": f"{type(e).__name__}: {str(e)[:300]}"})
        return HookResult.no_changes()

    def wrap_tool_call(self, params, call_next):
        res = call_next(params)
        try:
            with self._lock:
                self.g.add_call(params.tool_name, params.parameters, _result_text(res))
        except Exception as e:  # noqa: BLE001
            self._log({"event": "error", "where": "wrap_tool_call", "error": f"{type(e).__name__}: {str(e)[:300]}"})
        return res

    def check(self, tool: str, args) -> tuple[list, dict, dict]:
        """(matched rules with lines, write node, predicates) for one proposed call; [] when silent."""
        with self._lock:
            w = self.g.pending(tool, args)
            if w["op"] != "write":
                return [], w, {}
            preds = self.g.predicates(w)
            rs = match_rules(self.rules, w, preds, self.fired)
            return [(r, hint_line(r["pred"], w, self.g)) for r in rs[:2]], w, preds

    def after_model(self, hook_input):
        try:
            if not self.rules or self.vetoes >= self.max_vetoes:
                return HookResult.no_changes()
            pr = hook_input.parsed_response
            calls = list(getattr(pr, "tool_calls", None) or []) if pr is not None else []
            msgs = list(hook_input.messages)
            if not calls or not msgs or msgs[-1].role != Role.ASSISTANT:
                return HookResult.no_changes()
            for c in calls:
                items, w, preds = self.check(c.tool_name, c.parameters)
                if not items:
                    continue
                for r, _ in items:
                    self.fired.add(r["rid"])
                self.vetoes += 1
                text = note_text(items)
                self._log({"event": "veto", "step": hook_input.current_iteration, "rules": [r["rid"] for r, _ in items],
                           "tool": w["name"], "wtype": w["wtype"], "withdrawn_calls": [x.tool_name for x in calls],
                           "n_vetoes": self.vetoes, "hint": text})
                from nexau.archs.main_sub.execution.parse_structures import ParsedResponse  # type: ignore
                empty = ParsedResponse(original_response="", tool_calls=[], sub_agent_calls=[], batch_agent_calls=[])
                note = Message(role=Role.USER, content=[TextBlock(text=text)], metadata={TAG: "before_write"})
                return HookResult.with_modifications(messages=msgs[:-1] + [note], parsed_response=empty,
                                                     force_continue=True)
            return HookResult.no_changes()
        except Exception as e:  # noqa: BLE001
            self._log({"event": "error", "where": "after_model", "error": f"{type(e).__name__}: {str(e)[:300]}"})
            return HookResult.no_changes()

"""[v8.3 FINAL4 2026-12-11: situational (@always) note lines carry an instantiation sentence with this run's own data
(inst_sentence); the class rule text itself comes from the loop (situ.py: rendered causal relation). Rest unchanged.]
v7 τ³ test-time plugin = middleware/v6_plugin.py (experiments/causal-evolve-v6, unchanged code above the "[v7]"
section at the end) + the generic v7 vocabulary for τ³ (vocab.py): task-type conditions ctx_* from the customer's first
messages, the end step (transfer_to_human_agents) with its episode predicates, composite rule predicates ("b@ctx", "!b")
evaluated exactly as relations.eval_pred, and the rule field except_wtypes. Middleware: V6T3PluginMiddleware.
Original header of v6_plugin.py: v6 test-time plugin: structural check before a write (experiments/causal-evolve-v6;
design mainline/method_contrast_layer_draft_2026-12-07.md §6).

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



# ================================================================== [v7] τ³ generic vocabulary (vocab.py)
# Decision points: every write call, plus the END step = the agent's transfer_to_human_agents call (its own action that
# ends the episode; checked before it runs, like any write). The agent's final text turn is NOT used: at call time the
# plugin cannot know that a text turn is the last one (the customer ends the episode), so a rule there would veto
# ordinary replies. Runs that never transfer have no end node (episode slot missing).
END_TOOL = "transfer_to_human_agents"
CTX_PREDS = ["ctx_question", "ctx_operation"]
EPISODE_PREDS = ["answer_given", "no_write_yet", "target_unwritten", "last_tool_error"]
FIRST_TURNS = 2   # conditions use the customer's first two messages (what the agent can see; never the instruction)
_S = r"(?:e|es|ed|ing|s|ion|ions|al)?"   # explicit suffixes: whole words only ("request" yes, "requestor" no)
OP_RE = re.compile(   # action requests; evolution split check: sims/t3_ctx_tune.py (labels sims/t3_ctx_labels.json)
    r"\b(?:(?:clos|open|cancel|disput|report|replac|order|activat|deactivat|block|freez|unfreez|lock|unlock|chang|"
    r"updat|increas|rais|lower|transfer|refund|revers|waiv|remov|enroll|redeem|reset|reissu|upgrad|downgrad|submit|"
    r"request|refer|swap)" + _S + r"|cancell(?:ed|ing|ation)|replacement|frozen|appl(?:y|ied|ying|ication)|"
    r"transferr(?:ed|ing)|submitt(?:ed|ing)|referr(?:ed|ing|al|als)|swapp(?:ed|ing)|send|pay|add|set up|file|filing|"
    r"lost|stolen|fraud|fraudulent|wrong|declined|locked)\b", re.I)
NAMED_RE = {   # object types (spec obj_rules) named in the customer's request
    "account": r"\baccounts?\b|\bchecking\b|\bsavings\b",
    "card": r"\bcards?\b|\bdebit\b|\bpin\b",
    "dispute": r"\bdisput\w*|\bfraud\w*|\bunauthori[sz]ed\b",
    "payment": r"\bpayments?\b|\bpay\b",
    "credit_limit": r"\bcredit limit\b|\blimit\b",
    "transaction": r"\btransactions?\b|\bcharges?\b|\brefunds?\b|\bcash ?back\b|\brewards?\b",
    "referral": r"\breferr\w*",
    "customer": r"\be-?mail\b|\baddress\b|\bphone\b",
}


def customer_parts(text: str) -> list:
    """The customer's own words in one customer event, as the agent receives it. At call time NexAU gets several
    customer-side messages of one turn as ONE JSON string (scripts/tau3/nexau_worker.py: the user's tool calls, their
    results and the user's text); the offline graph (adapters/tau3.py) stores exactly that same string. Customer words =
    the non-empty content of every role-"user" item (tool results are environment output, not the customer's words);
    a plain text event is itself."""
    t = str(text or "")
    if t.lstrip().startswith("["):
        try:
            items = json.loads(t)
        except Exception:  # noqa: BLE001
            items = None
        if isinstance(items, list) and all(isinstance(m, dict) and "role" in m for m in items):
            return [str(m.get("content") or "") for m in items if m.get("role") == "user" and str(m.get("content") or "").strip()]
    return [t] if t.strip() else []


def request_text(g, upto: int) -> str:
    """The customer's first FIRST_TURNS messages (customer_parts of the customer events) before event index upto."""
    parts = [x for e in g.events[:upto] if e["type"] == "customer" for x in customer_parts(e["text"])]
    return "\n".join(parts[:FIRST_TURNS])


def task_context(text: str) -> dict:
    """ctx_operation: the request asks for something to be done (an action verb, OP_RE); ctx_question = not
    ctx_operation (it asks for information). None before the customer has said anything."""
    if not str(text or "").strip():
        return {k: None for k in CTX_PREDS}
    op = bool(OP_RE.search(text))
    return {"ctx_question": not op, "ctx_operation": op}


def named_objs(text: str) -> list:
    return [o for o, rx in NAMED_RE.items() if re.search(rx, str(text or ""), re.I)]


class T3RunGraph(RunGraph):
    """RunGraph + the v7 conditions (every node) and episode predicates (END node only, None elsewhere)."""

    def unwritten_named(self, w: dict) -> list:
        prior = [e for e in self.events[:w["i"]] if e["type"] == "call" and e["actor"] == "agent"]
        named = named_objs(request_text(self, w["i"]))
        read = {e["obj"] for e in prior if e["op"] == "read" and not e["error"]}
        wrote = {e["obj"] for e in prior if e["op"] == "write" and not e["error"]}
        return [o for o in named if o in read and o not in wrote]

    def predicates(self, w: dict) -> dict:
        p = super().predicates(w)
        p.update(task_context(request_text(self, w["i"])))
        if w.get("wtype") != END_TOOL:
            p.update({k: None for k in EPISODE_PREDS})
            return p
        prior = [e for e in self.events[:w["i"]] if e["type"] == "call" and e["actor"] == "agent"]
        p["answer_given"] = None   # τ³ has no answer channel
        p["no_write_yet"] = None if w.get("missing") else not any(
            e["op"] == "write" and not e["error"] and e.get("obj") not in ("tool", "transfer") for e in prior)
        named = named_objs(request_text(self, w["i"]))
        read = {e["obj"] for e in prior if e["op"] == "read" and not e["error"]}
        p["target_unwritten"] = None if w.get("missing") or not any(o in read for o in named) \
            else bool(self.unwritten_named(w))
        p["last_tool_error"] = None if w.get("missing") or not prior else bool(prior[-1]["error"])
        return p


def split_pred(p: str) -> tuple:
    """Composite predicate "[!]base[@ctx]" -> (base, negated, ctx or None); = relations.split_pred."""
    base, _, cx = p.partition("@")
    neg = base.startswith("!")
    return base.lstrip("!"), neg, (cx or None)


def eval_pred(p: str, preds: dict):
    """Value of a (composite) rule predicate from a node's base predicates, exactly as relations.eval_pred."""
    base, neg, cx = split_pred(p)
    v = preds.get(base)
    if v is None:
        return None
    v = (not v) if neg else bool(v)
    if cx is not None:
        return v if preds.get(cx) is True else None
    return v


def t3_runtime_preds(spec: dict) -> list:
    return runtime_preds(spec) + CTX_PREDS + EPISODE_PREDS


def t3_match_rules(rules: list, w: dict, preds: dict, fired: set) -> list:
    """Rules not fired yet whose write type matches w (minus the rule's except_wtypes) and whose (composite) predicate
    holds (eval_pred True)."""
    out = []
    for r in rules:
        if r.get("rid") in fired or r.get("wtype") not in ("*", w["wtype"]):
            continue
        if w["wtype"] in (r.get("except_wtypes") or []):
            continue
        if eval_pred(str(r.get("pred") or ""), preds) is True:
            out.append(r)
    return out


COND_TEXT = {"ctx_question": "the customer asked for information", "ctx_operation": "the customer asked for an action"}


def t3_hint_line(pred: str, w: dict, g) -> str:
    base, neg, cx = split_pred(pred)
    tool = w["name"]
    if base == "ctx_question":
        h = f"the customer's request asks for information, and this {tool} call would change their records"
    elif base == "ctx_operation":
        h = f"the customer's request asks for an action, and this {tool} call follows"
    elif base == "no_write_yet":
        h = f"no change has been made for the customer in this conversation before this {tool} call"
    elif base == "target_unwritten":
        h = (f"you looked up the customer's {', '.join(g.unwritten_named(w)) or 'named'} record(s) they asked about but "
             f"made no change to them before this {tool} call")
    elif base == "last_tool_error":
        h = f"the previous tool call returned an error, and this {tool} call follows it"
    else:
        h = hint_line(base, w, g)
    if neg:
        h = f"not the case: {h}"
    if cx and base not in ("ctx_question", "ctx_operation"):
        h = f"{COND_TEXT.get(cx, cx)}; {h}"
    return h


class V6T3PluginMiddleware(V6PluginMiddleware):  # type: ignore[misc]
    """V6PluginMiddleware with T3RunGraph, composite predicates and except_wtypes."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.g = T3RunGraph(self.spec)

    def check(self, tool: str, args) -> tuple[list, dict, dict]:
        with self._lock:
            w = self.g.pending(tool, args)
            if w["op"] != "write":
                return [], w, {}
            preds = self.g.predicates(w)
            rs = t3_match_rules(self.rules, w, preds, self.fired)
            return [(r, t3_hint_line(r["pred"], w, self.g)) for r in rs[:2]], w, preds


# ------------------------------------------------------------------ [v8 2026-12-11] situational rules of causal classes
# (mainline/method.md §3.4.1 / §3.5; experiments/causal-evolve-v8/README.md). Code above is the v7 file, unchanged.
# A rule with pred ALWAYS fires at the first write of a matching write type in a run ('*' minus except_wtypes, or its
# own wtype); its note line is generic and the class's check sentence comes in the rule's "extra". Rules that share one
# rid (one causal class: one rule per write type of W_g, or one per structure predicate of Phi_g) fire once per run
# together (the fired set holds rids). Predicate rules (pred != ALWAYS) are matched exactly as in v7.
ALWAYS = "@always"
_V7_MATCH_T3, _V7_HINT_T3 = t3_match_rules, t3_hint_line


def _fired_ids(fired: set) -> set:
    out = set()
    for x in fired:
        out |= set(str(x).split("+"))
    return out


def t3_match_rules(rules: list, w: dict, preds: dict, fired: set) -> list:
    """Match first. Show at most two distinct notes, reserving one slot for a new rule."""
    done = _fired_ids(fired)
    matches = _V7_MATCH_T3([r for r in rules if r.get("pred") != ALWAYS and r.get("rid") not in done],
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


def t3_hint_line(pred: str, w: dict, g) -> str:
    if pred == ALWAYS:
        inst = inst_sentence(w, g)
        return (f"before this {w.get('name') or w.get('wtype')} step, a check learned from earlier runs applies"
                + (INST_SEP + inst if inst else ""))
    return _V7_HINT_T3(pred, w, g)


# ------------------------------------------------------------------ [v8.3 FINAL4 2026-12-11] instantiation (this run's data)
# A situational (@always) note line gets ONE more sentence after the class's causal relation: the parameters of THIS
# write whose values have no read source in this run (no earlier read result contains them; at most the customer's words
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
            how = "came only from the customer's words, from no record looked up in this conversation" if "customer" in labs else 'came from no read in this conversation (nothing looked up or said contains it)'
            out.append(f"'{k}' = {str(flat[k])[:40]!r} {how}")
            if len(out) >= 3:
                break
        return ("Here " + "; ".join(out)) if out else ""
    except Exception:  # noqa: BLE001
        return ""

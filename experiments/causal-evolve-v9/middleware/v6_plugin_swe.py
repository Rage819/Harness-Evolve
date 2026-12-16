"""[v8.3 FINAL4 2026-12-11: situational (@always) note lines carry an instantiation sentence with this run's own data
(inst_sentence); the class rule text itself comes from the loop (situ.py: rendered causal relation). Rest unchanged.]
v7 SWE test-time plugin = middleware/v6_plugin.py (core, byte-identical from `from __future__` to the "[v7] SWE"
section; built by sims/build_swe_plugin.py, checked by tests/test_swe.py) + the SWE part at the end: shell-command
classifier (read kinds / writes with file roles), SWERunGraph (file-level no_read_target, episode predicates at the finish
step, no_test_after_write / no_test_before_write / edits_tests), and V6SWEPluginMiddleware (a proposed write command or
the final turn without a tool call is checked against the delivered rules; same contract as τ³: withdraw, one note,
force_continue; each rule once per run; max_vetoes). Design: README_swe_design.md.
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



# ================================================================== [v7] SWE vocabulary (README_swe_design.md)
# The SWE agent has ONE tool, run_shell_command; a command is a read or a write by the classifier below (one function,
# used by the offline graph (adapters/swe.py) and by this plugin at call time, on the same inputs: the command text and
# the per-run table of scripts the agent created in EARLIER executed commands). The END step is the agent's final turn
# without a tool call: in this non-interactive setting that turn ends the episode (unlike τ³, where the customer ends
# it), so it is checked before it is accepted, like a write.
import shlex  # noqa: E402

END_STEP = "finish"
CTX_PREDS = ["ctx_question", "ctx_operation"]   # constant on SWE (every task asks for a code change): always None
EPISODE_PREDS = ["answer_given", "no_write_yet", "target_unwritten", "last_tool_error"]
SWE_PREDS = ["no_test_after_write", "edits_tests", "no_test_before_write"]
REPO_ROOTS = ("/app", "/testbed")
TEST_PATH_RE = re.compile(r"(^|/)(tests?|__tests__|specs?|testing)(/|$)|(^|/)test_[^/]*$|_tests?\.[A-Za-z]+$|"
                          r"\.(spec|test)\.[A-Za-z]+$|(^|/)conftest\.py$", re.I)
OTHER_PATH_RE = re.compile(r"\.(md|rst|txt|adoc|ya?ml|toml|cfg|ini|lock|json)$|(^|/)(docs?|changelogs?)(/|$)", re.I)
TEST_CMD_RE = re.compile(r"\b(pytest|py\.test|unittest|tox|nox|go test|cargo test|(npm|yarn|pnpm)( run)? test|jest|"
                         r"mocha|vitest|make (check|test)|phpunit|rspec|ctest|ansible-test)\b")
HEREDOC_RE = re.compile(r"<<-?\s*(['\"]?)([A-Za-z_][A-Za-z0-9_]*)\1([^\n]*)\n(.*?)\n[ \t]*\2[ \t]*(?=\n|$)", re.S)
INTERP_RE = re.compile(r"^\s*(?:sudo\s+)?(?:env\s+\S+=\S+\s+)*(python[0-9.]*|node|bash|sh|ruby|perl)\b")
EXTS = (r"py|pyi|js|jsx|mjs|cjs|ts|tsx|go|rs|rb|java|kt|c|h|cc|cpp|hpp|cs|php|scala|swift|sh|bash|ya?ml|json|toml|cfg|"
        r"ini|md|rst|txt|html?|css|scss|less|vue|svelte|sql|xml|lock|gradle|properties|proto|tf|j2|tpl|po|ex|exs|erl|lua")
FILE_TOK_RE = re.compile(r"(?<![\w$/.])(/(?:app|testbed)(?:/[\w.@+\-]+)+|(?:\./)?(?:[\w@+\-][\w.@+\-]*/)*[\w@+\-]+"
                         r"\.(?:" + EXTS + r"))(?![\w/])")
STR_LIT_RE = re.compile(r"'([^'\n]{1,300})'|\"([^\"\n]{1,300})\"")
PY_WRITE_RE = re.compile(r"open\([^)]*['\"](?:w|a|r\+|wb|ab|w\+)['\"]|\.write_text\(|\.write_bytes\(|"
                         r"shutil\.(copy\w*|move)\(|os\.(remove|unlink|rename|replace)\(|\.unlink\(|"
                         r"fs\.(writeFileSync|writeFile|appendFileSync|unlinkSync|renameSync)\(")
SHELL_WRITE_RE = re.compile(r"(?:^|[;&|(]\s*|\s)(sed\s+(?:-[a-zA-Z]*i|--in-place)|perl\s+-[a-zA-Z]*i|tee\b|"
                            r"patch\b|git\s+(?:apply|am|checkout\s+--|restore|stash|reset\s+--hard)|"
                            r"mv\b|cp\b|rm\b|touch\b|truncate\b)")
REDIR_RE = re.compile(r"(?<![0-9&<])>{1,2}\s*([^\s;&|<>]+)")
SCRATCH = ("/tmp/", "/dev/", "/proc/")


QUOTED_RE = re.compile(r"'[^']*'|\"(?:[^\"\\]|\\.)*\"")
PATHLIKE_RE = re.compile(r"[\w@+\-./]*[\w@+\-][\w@+\-./]*")


def unquoted(text: str) -> str:
    """Shell text with the contents of quoted strings removed (redirects / write verbs inside quotes are not shell)."""
    return QUOTED_RE.sub("''", text or "")


def repo_rel(p: str) -> str | None:
    """A repo-relative path, or None for scratch / non-repo paths (cwd is the repo root by the task preamble)."""
    p = str(p).strip().strip("'\"")
    if not p or p.startswith(SCRATCH) or p.startswith("~") or "$" in p:
        return None
    for r in REPO_ROOTS:
        if p == r:
            return None
        if p.startswith(r + "/"):
            return p[len(r) + 1:]
    if p.startswith("/"):
        return None
    return p[2:] if p.startswith("./") else p


VIEW_RE = re.compile(r"^(cat|head|tail|less|more|nl|bat|awk|sed\s+-n|view)\b")
SEARCH_RE = re.compile(r"^(grep|egrep|rg|ag|find|ls|tree|git\s+(log|show|diff|grep|status|blame)|wc|file)\b")
NOERR1_RE = re.compile(r"^(grep|egrep|rg|ag|diff|cmp|git\s+diff|test|\[)\b")


def first_cmd(shell: str) -> str:
    """The first simple command, after leading `cd X &&` / env assignments."""
    t = re.sub(r"^\s*(cd\s+\S+\s*(&&|;)\s*)+", "", shell or "")
    return re.sub(r"^\s*(\w+=\S+\s+)+", "", t).strip()


def read_kind(shell: str, test: bool) -> str:
    if test:
        return "run_tests"
    f = first_cmd(unquoted(shell))
    if REDIR_RE.search(re.split(r"&&|\|\||;|\n|\|", f)[0]):   # `cat > file`: writes a scratch file, views nothing
        return "shell"
    if VIEW_RE.search(f):
        return "view_file"
    if SEARCH_RE.search(f):
        return "search"
    return "shell"


def is_error(cmd: str, exit_code) -> bool:
    """Non-zero exit, except exit 1 of a search / compare command (grep no match is not a failure)."""
    try:
        c = int(exit_code)
    except Exception:  # noqa: BLE001
        return False
    if c == 0:
        return False
    if c == 1:
        last = re.split(r"\|", unquoted(split_heredocs(cmd)[0]))[-1]
        if NOERR1_RE.search(first_cmd(last)) or NOERR1_RE.search(first_cmd(cmd)):
            return False
    return True


DOTTED_RE = re.compile(r"\b([a-zA-Z_][\w]*(?:\.[a-zA-Z_][\w]*){2,})\b")


def named_targets(text: str) -> list:
    """Files the task text names: paths, plus dotted module names (a.b.c -> suffix a/b/c) matched by suffix."""
    out = repo_files(text)
    for m in DOTTED_RE.findall(text or ""):
        if not re.search(r"\.(py|js|ts|go|rb|java|md)$", m):
            out.append(m.replace(".", "/"))
    return list(dict.fromkeys(out))


def names_file(name: str, f: str) -> bool:
    """A named target matches a repo file: equal path, or a module suffix (a/b/c matches lib/a/b/c.py, a/b/c/__init__)."""
    if name == f:
        return True
    stem = re.sub(r"\.[A-Za-z0-9]+$", "", f)
    stem = re.sub(r"/__init__$|/index$", "", stem)
    return stem == name or stem.endswith("/" + name)


def file_role(path: str) -> str:
    if TEST_PATH_RE.search(path):
        return "edit_test"
    if OTHER_PATH_RE.search(path):
        return "edit_other"
    return "edit_source"


def split_heredocs(cmd: str) -> tuple[str, list]:
    """(shell text with heredoc bodies removed, [(text before the heredoc on its line, body)])."""
    docs, out, pos = [], [], 0
    for m in HEREDOC_RE.finditer(cmd):
        line_start = cmd.rfind("\n", 0, m.start()) + 1
        docs.append((cmd[line_start:m.start()], m.group(4)))
        out.append(cmd[pos:m.start()] + (m.group(3) or ""))
        pos = m.end()
    out.append(cmd[pos:])
    return "".join(out), docs


def repo_files(text: str) -> list:
    out = []
    for t in FILE_TOK_RE.findall(text or ""):
        r = repo_rel(t)
        if r and r not in out:
            out.append(r)
    return out


def body_write(body: str) -> tuple[bool, list]:
    """A script body that writes repo files: (True, repo paths it names) when it has a write call; targets may be []
    when the script builds its paths (counted as a write of unknown files)."""
    if not PY_WRITE_RE.search(body or ""):
        return False, []
    lits = " ".join(a or b for a, b in STR_LIT_RE.findall(body or ""))   # paths in a script are string literals
    return True, repo_files(lits)


def classify(cmd: str, scripts: dict) -> dict:
    """{op: read | write, wtype, targets: [repo paths] ("*" = unknown), test: bool, created: {scratch path: body}}.
    scripts = {path: body} of scripts created by EARLIER executed commands of this run."""
    cmd = str(cmd or "")
    shell, docs = split_heredocs(cmd)
    created, targets, write, whole = {}, [], False, []
    for head, body in docs:
        dst = [d for d in REDIR_RE.findall(unquoted(head)) if PATHLIKE_RE.fullmatch(d)]
        if dst:   # cat > FILE <<EOF: a file is created; a repo file -> write, a scratch file -> script table
            for d in dst:
                r = repo_rel(d)
                if r:
                    write, targets, whole = True, targets + [r], whole + [r]
                else:
                    created[d.strip("'\"")] = body
        elif INTERP_RE.search(head.split("|")[-1].split("&&")[-1].split(";")[-1]):   # python - <<EOF: runs now
            w, t = body_write(body)
            write, targets = write or w, targets + t
    # python -c "...": the inline body runs now
    for m in re.finditer(r"\b(?:python[0-9.]*|node)\s+-[ce]\s+(\"(?:[^\"\\]|\\.)*\"|'[^']*')", shell):
        w, t = body_write(m.group(1)[1:-1])
        write, targets = write or w, targets + t
    # running a script created earlier (or in this same command before it runs)
    table = {**scripts, **created}
    try:
        toks = shlex.split(shell, posix=True)
    except ValueError:
        toks = shell.split()
    for j, tok in enumerate(toks):
        if tok in table and j > 0 and INTERP_RE.search(toks[j - 1] + " "):
            w, t = body_write(table[tok])
            write, targets = write or w, targets + t
    # plain shell writes with repo targets (outside quotes); "git stash ... git stash pop|apply" in one command is a
    # net-zero round trip (compare against the pristine tree), not a write
    bare = unquoted(shell)
    stash_trip = bool(re.search(r"git\s+stash\b(?!\s+(pop|apply))", bare) and re.search(r"git\s+stash\s+(pop|apply)", bare))
    for seg in re.split(r"&&|\|\||;|\n", bare):
        if SHELL_WRITE_RE.search(" " + seg):
            if re.search(r"git\s+stash", seg):
                if not stash_trip:
                    write, targets = True, targets + ["*"]
                continue
            if re.search(r"git\s+reset\s+--hard", seg):
                write, targets = True, targets + ["*"]
                continue
            rs = repo_files(seg)
            if re.search(r"\bpatch\b|git\s+(apply|am)\b", seg) and not rs:
                rs = ["*"]
            if re.search(r"\b(cp|mv)\b", seg) and rs:
                rs = rs[-1:]   # the destination
            if rs:
                write, targets = True, targets + rs
        for d in REDIR_RE.findall(seg):
            r = repo_rel(d) if PATHLIKE_RE.fullmatch(d) else None
            if r and not d.startswith("&"):
                write, targets, whole = True, targets + [r], whole + [r]
    targets = list(dict.fromkeys(targets))
    full = {t.rsplit("/", 1)[-1] for t in targets if "/" in t}
    targets = [t for t in targets if "/" in t or t == "*" or t not in full]   # a bare name of a named path: same file
    test = bool(TEST_CMD_RE.search(shell))
    if write:
        known = [t for t in targets if t != "*"]
        roles = [file_role(t) for t in known]
        wtype = next((r for r in ("edit_source", "edit_test", "edit_other") if r in roles), "edit_source")
        return {"op": "write", "wtype": wtype, "targets": targets or ["*"], "test": test, "created": created,
                "whole": [t for t in dict.fromkeys(whole)]}
    return {"op": "read", "wtype": read_kind(shell, test), "targets": repo_files(unquoted(shell)) or repo_files(shell),
            "test": test, "created": created}


class SWERunGraph(RunGraph):
    """Run graph of one SWE run: the task message (customer event) and one call event per shell command. A call event
    carries op / wtype from classify(), obj = its first target file (or "other"), files = all targets, error = non-zero
    exit code. The finish node is a pending write of wtype "finish"."""

    def __init__(self, spec: dict):
        super().__init__(spec)
        self.scripts: dict = {}

    def _node(self, cmd: str) -> dict:
        c = classify(cmd, self.scripts)
        files = [t for t in c["targets"] if t != "*"]
        return {"type": "call", "actor": "agent", "tool": "run_shell_command", "name": c["wtype"], "wtype": c["wtype"],
                "op": c["op"], "obj": c["wtype"] if c["op"] == "write" else "other", "files": c["targets"],
                "whole": c.get("whole") or [],
                "test": c["test"], "args": {"command": cmd}, "values": [], "turn": self.turn, "_created": c["created"]}

    def add_command(self, cmd: str, output: str, exit_code, cut: int | None = None) -> dict:
        """cut = index of the first call of the same model turn: calls of one turn are decided before any of them ran,
        so their predicates see the graph as it was at the start of the turn (the plugin's view at call time)."""
        ev = self._node(cmd)
        self.scripts.update(ev.pop("_created"))
        i = len(self.events)
        ev.update({"result": str(output or ""), "error": is_error(cmd, exit_code), "exit_code": exit_code, "i": i,
                   "cut": i if cut is None else cut})
        self.events.append(ev)
        return ev

    def pending_command(self, cmd: str) -> dict:
        ev = self._node(cmd)
        ev.pop("_created")
        ev.update({"result": "", "error": False, "i": len(self.events), "cut": len(self.events)})
        return ev

    def pending_finish(self) -> dict:
        return {"type": "call", "actor": "agent", "tool": None, "name": END_STEP, "wtype": END_STEP, "op": "write",
                "obj": "other", "files": [], "test": False, "args": {}, "values": [], "result": "", "error": False,
                "turn": self.turn, "i": len(self.events), "cut": len(self.events)}

    def task_text(self) -> str:
        return "\n".join(e["text"] for e in self.events if e["type"] == "customer")

    def predicates(self, w: dict) -> dict:
        """Structural predicates of node w (True = present; None = not applicable). Object-level predicates are None at
        a missing node (its object would come from the grading)."""
        cut = w.get("cut", w["i"]) if not w.get("missing") else len(self.events)
        prior = [e for e in self.events[:cut] if e["type"] == "call" and e["wtype"] != END_STEP]
        reads = [e for e in prior if e["op"] == "read"]
        writes = [e for e in prior if e["op"] == "write" and not e["error"]]
        p = {"no_provenance": None, "customer_only_value": None, "no_policy_since_turn": None,
             "incomplete_listing": None}
        p.update({k: None for k in CTX_PREDS})
        # files the write edits in place (a whole-file write via `>` / heredoc may create the file: nothing to read)
        known = [f for f in (w.get("files") or []) if f != "*" and f not in (w.get("whole") or [])]
        if w["wtype"] != END_STEP and not w.get("missing") and known:
            read_files = {f for r in reads for f in (r.get("files") or [])}
            base = {f.rsplit("/", 1)[-1] for f in read_files}
            p["no_read_target"] = any(f not in read_files and ("/" in f or f not in base) for f in known)
        else:
            p["no_read_target"] = None
        errs = [e for e in prior if e["error"]]
        p["repeated_failing"] = len(errs) >= 2 or any(e["wtype"] == w["wtype"] for e in errs)
        p["edits_tests"] = any(e["wtype"] == "edit_test" for e in writes)
        if w["wtype"] != END_STEP:
            p.update({k: None for k in EPISODE_PREDS})
            p["no_test_after_write"] = None
            p["no_test_before_write"] = None if w.get("missing") else not any(e["test"] for e in prior)
            return p
        p["no_test_before_write"] = None
        src = [e for e in writes if e["wtype"] == "edit_source"]
        p["answer_given"] = None   # no answer channel on SWE
        p["no_write_yet"] = None if w.get("missing") else not src
        named = named_targets(self.task_text())
        read_files = {f for r in reads if not r["error"] for f in (r.get("files") or [])}
        wrote = {f for e in writes for f in (e.get("files") or [])}
        seen = [n for n in named if any(names_file(n, f) for f in read_files)]
        p["target_unwritten"] = None if w.get("missing") or not seen else \
            any(not any(names_file(n, f) for f in wrote) for n in seen)
        p["last_tool_error"] = None if w.get("missing") or not prior else bool(prior[-1]["error"])
        last_w = max([e["i"] for e in writes] or [-1])
        p["no_test_after_write"] = None if w.get("missing") or last_w < 0 else \
            not any(e["test"] and e["i"] > last_w for e in prior)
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


def swe_runtime_preds(spec: dict) -> list:
    return runtime_preds(spec) + CTX_PREDS + EPISODE_PREDS + SWE_PREDS


def swe_match_rules(rules: list, w: dict, preds: dict, fired: set) -> list:
    out = []
    for r in rules:
        if r.get("rid") in fired or r.get("wtype") not in ("*", w["wtype"]):
            continue
        if w["wtype"] in (r.get("except_wtypes") or []):
            continue
        if eval_pred(str(r.get("pred") or ""), preds) is True:
            out.append(r)
    return out


def swe_hint_line(pred: str, w: dict, g) -> str:
    base, neg, _ = split_pred(pred)
    files = [f for f in (w.get("files") or []) if f != "*"]
    what = f"this edit of {', '.join(files[:3])}" if files else ("finishing now" if w["wtype"] == END_STEP
                                                                 else "this command")
    h = {
        "no_read_target": f"you have not looked at {', '.join(files[:3]) or 'the file'} in this run before {what}",
        "repeated_failing": f"earlier commands in this run failed, and {what} follows them",
        "edits_tests": f"you have edited test files in this run (the task says not to modify the tests), before {what}",
        "no_write_yet": "you have not changed any source file in this run, and you are about to finish",
        "target_unwritten": "a file named in the task that you looked at has not been changed, and you are about to "
                            "finish",
        "last_tool_error": "your last command failed, and you are about to finish",
        "no_test_after_write": "you have not run any test since your last edit, and you are about to finish",
        "no_test_before_write": f"you have not run any test or reproduction in this run before {what}",
    }.get(base) or f"structure '{base}' holds for {what}"
    return f"not the case: {h}" if neg else h


def tool_output(res) -> tuple[str, object]:
    """(output text, exit code) of a run_shell_command result: {"result": {"content", "exit_code", ...}} (NexAU shell
    tool, also how the tracer stores it), a JSON string of that, or plain text (exit code unknown)."""
    r = parse_json(res) if isinstance(res, str) else res
    if isinstance(r, dict):
        r = r.get("result", r)
    if isinstance(r, dict):
        return str(r.get("content") or r.get("output") or ""), r.get("exit_code")
    return _result_text(res), None


def swe_note_text(items: list) -> str:
    """note_text with SWE wording (no customer): one note for one withdrawn turn."""
    s = ["[Check before this action] Your action was not executed yet. A check on this run found:"]
    for r, line in items:
        st = r.get("stats") or {}
        rate = ""
        if st.get("fail_true") is not None and st.get("fail_false") is not None:
            rate = (f" (in earlier runs, this kind of action failed its check {st['fail_true']:.0%} of the time when "
                    f"this held, {st['fail_false']:.0%} otherwise)")
        extra = f" {r['extra'].strip()}" if r.get("extra") else ""
        line, _sep, inst = line.partition("\x1f")   # [v8.3 FINAL4] instantiation sentence after the rule text
        inst = f" {inst.strip().rstrip('.')}." if inst.strip() else ""
        s.append(f"- {line[0].upper() + line[1:]}{rate}.{extra}{inst}")
    s.append("If something is missing, do it first (look at the code, run the relevant tests); then repeat the action, "
             "changed if needed. If the action is already right, repeat it unchanged.")
    return "\n".join(s)


class V6SWEPluginMiddleware(V6PluginMiddleware):  # type: ignore[misc]
    """V6PluginMiddleware on SWE: commands recorded with their exit code; a proposed write command or the final turn
    without a tool call (finish) is matched against the delivered rules (composite predicates, except_wtypes)."""

    def __init__(self, **kw):
        if not kw.get("log_dir"):   # the NexAU run's own log dir (`--log_dir_path` of the harbor NexAU shim)
            import sys as _sys
            a = list(_sys.argv)
            if "--log_dir_path" in a and a.index("--log_dir_path") + 1 < len(a):
                kw["log_dir"] = a[a.index("--log_dir_path") + 1]
        super().__init__(**kw)
        self.g = SWERunGraph(self.spec)

    def before_agent(self, hook_input):
        """The task message = the first user message (recorded once; later user messages are tool results / notes)."""
        try:
            if not any(e["type"] == "customer" for e in self.g.events):
                for m in hook_input.messages:
                    if m.role == Role.USER and not (getattr(m, "metadata", None) or {}).get(TAG):
                        with self._lock:
                            self.g.add_customer(m.get_text_content())
                        break
        except Exception as e:  # noqa: BLE001
            self._log({"event": "error", "where": "before_agent", "error": f"{type(e).__name__}: {str(e)[:300]}"})
        return HookResult.no_changes()

    def wrap_tool_call(self, params, call_next):
        res = call_next(params)
        try:
            args = params.parameters if isinstance(params.parameters, dict) else parse_json(params.parameters)
            cmd = args.get("command") if isinstance(args, dict) else None
            if cmd is not None:
                out, code = tool_output(res)
                with self._lock:
                    self.g.add_command(str(cmd), out, code)
        except Exception as e:  # noqa: BLE001
            self._log({"event": "error", "where": "wrap_tool_call", "error": f"{type(e).__name__}: {str(e)[:300]}"})
        return res

    def _items(self, w: dict) -> list:
        preds = self.g.predicates(w)
        rs = swe_match_rules(self.rules, w, preds, self.fired)
        return [(r, swe_hint_line(r["pred"], w, self.g)) for r in rs[:2]]

    def after_model(self, hook_input):
        try:
            if not self.rules or self.vetoes >= self.max_vetoes:
                return HookResult.no_changes()
            pr = hook_input.parsed_response
            calls = list(getattr(pr, "tool_calls", None) or []) if pr is not None else []
            msgs = list(hook_input.messages)
            if not msgs or msgs[-1].role != Role.ASSISTANT:
                return HookResult.no_changes()
            with self._lock:
                if calls:
                    items, w = [], None
                    for c in calls:
                        cmd = (c.parameters or {}).get("command") if isinstance(c.parameters, dict) else None
                        if cmd is None:
                            continue
                        w = self.g.pending_command(str(cmd))
                        if w["op"] != "write":
                            continue
                        items = self._items(w)
                        if items:
                            break
                else:
                    w = self.g.pending_finish()
                    items = self._items(w)
            if not items:
                return HookResult.no_changes()
            for r, _ in items:
                self.fired.add(r["rid"])
            self.vetoes += 1
            text = swe_note_text(items)
            self._log({"event": "veto", "step": hook_input.current_iteration, "rules": [r["rid"] for r, _ in items],
                       "tool": w["name"], "wtype": w["wtype"], "files": w.get("files"), "n_vetoes": self.vetoes,
                       "hint": text})
            from nexau.archs.main_sub.execution.parse_structures import ParsedResponse  # type: ignore
            empty = ParsedResponse(original_response="", tool_calls=[], sub_agent_calls=[], batch_agent_calls=[])
            note = Message(role=Role.USER, content=[TextBlock(text=text)], metadata={TAG: "before_write"})
            return HookResult.with_modifications(messages=msgs[:-1] + [note], parsed_response=empty,
                                                 force_continue=True)
        except Exception as e:  # noqa: BLE001
            self._log({"event": "error", "where": "after_model", "error": f"{type(e).__name__}: {str(e)[:300]}"})
            return HookResult.no_changes()


# ------------------------------------------------------------------ [v8 2026-12-11] situational rules of causal classes
# (mainline/method.md §3.4.1 / §3.5; experiments/causal-evolve-v8/README.md). Code above is the v7 file, unchanged.
# A rule with pred ALWAYS fires at the first write of a matching write type in a run ('*' minus except_wtypes, or its
# own wtype); its note line is generic and the class's check sentence comes in the rule's "extra". Rules that share one
# rid (one causal class: one rule per write type of W_g, or one per structure predicate of Phi_g) fire once per run
# together (the fired set holds rids). Predicate rules (pred != ALWAYS) are matched exactly as in v7.
ALWAYS = "@always"
_V7_MATCH_SWE, _V7_HINT_SWE = swe_match_rules, swe_hint_line


def _fired_ids(fired: set) -> set:
    out = set()
    for x in fired:
        out |= set(str(x).split("+"))
    return out


def swe_match_rules(rules: list, w: dict, preds: dict, fired: set) -> list:
    """Match first. Show at most two distinct notes, reserving one slot for a new rule."""
    done = _fired_ids(fired)
    matches = _V7_MATCH_SWE([r for r in rules if r.get("pred") != ALWAYS and r.get("rid") not in done],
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


def swe_hint_line(pred: str, w: dict, g) -> str:
    if pred == ALWAYS:
        inst = inst_sentence(w, g)
        return (f"before this {w.get('name') or w.get('wtype')} step, a check learned from earlier runs applies"
                + (INST_SEP + inst if inst else ""))
    return _V7_HINT_SWE(pred, w, g)


# ------------------------------------------------------------------ [v8.3 FINAL4 2026-12-11] instantiation (this run's data)
# A situational (@always) note line gets ONE more sentence after the class's causal relation: the files THIS edit
# writes that no earlier command of this run read or looked at (the SWE analogue of "a parameter with no read
# source"), e.g. "Here 'src/x.py' was not read in this run before this edit". Only when such a file exists;
# fail-open. Carried behind a \x1f separator; swe_note_text puts it after the rule's extra text.
INST_SEP = "\x1f"


def inst_sentence(w: dict, g) -> str:
    try:
        files = [f for f in (w.get("files") or []) if f and f != "*"]
        if not files or w.get("missing"):
            return ""
        cut = w.get("cut", w.get("i", len(g.events)))
        seen = set()
        for e in g.events[:cut]:
            if e.get("type") == "call" and e.get("op") == "read":
                seen |= set(e.get("files") or [])
        new = [f for f in files if f not in seen and not any(str(s).endswith("/" + f) or f.endswith("/" + str(s))
                                                              for s in seen)][:3]
        if not new:
            return ""
        return "Here " + ", ".join(repr(f) for f in new) + (" was" if len(new) == 1 else " were") + \
            " not read in this run before this edit"
    except Exception:  # noqa: BLE001
        return ""

"""τ³-Banking adapter of the v6 loop (adapters/base.py). Pure code, no LLM.

Run graph source: agent/tau2_simulation.json of a trial (tau2's own message list: customer turns, the agent's tool
calls with their results, and reward_info). Read / write per tool comes from the tool schema
(tau2 @is_tool / @is_discoverable_tool ToolType, extracted to tau3_tool_types.json): READ -> read, everything else
(WRITE, GENERIC: handing over / unlocking tools, transfer) -> write. A call_discoverable_* call is the tool it runs.

Check attachment (draft §2, τ³): each expected action of reward_info.action_checks whose tool is a write
  - matched SEMANTICALLY (not tau2's literal string compare, 12-06 action_match bug): same tool (after unwrapping), same
    actor, and every gold argument (or only compare_args when given) equal after JSON parsing, whitespace / case
    normalisation and numeric comparison; extra arguments in the run's call are allowed -> slot passed on that node;
  - else a call of the same tool exists -> slot failed ("wrong_args") on the last such call;
  - else -> slot failed on a "missing write" node.
  Executed agent writes that match no expected action -> "unwanted" slots, ctype "db": outcome = the run's DB check
  (db_match) when the task is DB-graded, else the run's reward. Expected actions of READ tools are not write checks:
  recorded in `unattached` (kind "read_action"), as are runs without grading.
Review fixes (12-09): customer-side tool calls are dropped from the graph (the plugin never sees them at runtime), so
expected actions requested by the customer go to `unattached` (kind "user_action"); compare_args == [] means any call
of the tool matches; a run stopped at max_steps (no grading detail, reward 0) keeps its expected actions from the task
file and counts every target check as failed (matched slots -> "matched_truncated", unwanted -> failed DB).
[v7 12-10] The graph is middleware/v6_plugin_t3.py's T3RunGraph (= the τ³ plugin's own code): the generic conditions
ctx_question / ctx_operation on every node (from the customer's first two messages, never the hidden instruction) and
the episode predicates at the END step (transfer_to_human_agents): no_write_yet, target_unwritten, last_tool_error
(answer_given = None: τ³ has no answer channel). Each graded run gets one "episode" slot (sid "ep", ctype episode) at
its first transfer_to_human_agents call (missing when the agent never transferred), passed = the run's outcome.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

from adapters.base import Adapter

X = Path(__file__).resolve().parents[1]
HE = X.parents[1]
SPLIT = HE / "experiments/tau3-split/split.json"
TYPES = Path(__file__).resolve().parent / "tau3_tool_types.json"
TAU_TASKS = Path("/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau2-bench/data/tau2/domains/banking_knowledge/tasks")


from core import CORE  # noqa: E402  (the plugin's own core)
import importlib.util  # noqa: E402
import sys  # noqa: E402

_PT = Path(__file__).resolve().parents[1] / "middleware/v6_plugin_t3.py"
if "v6_plugin_t3_core" in sys.modules:   # [v7] the τ³ plugin (core + v7 vocabulary) as a plain module
    PT = sys.modules["v6_plugin_t3_core"]
else:
    _s = importlib.util.spec_from_file_location("v6_plugin_t3_core", _PT)
    PT = importlib.util.module_from_spec(_s)
    sys.modules["v6_plugin_t3_core"] = PT
    _s.loader.exec_module(PT)

OBJ_RULES = [   # write / read type -> object type (first match)
    [r"^KB_search", "policy"],
    [r"current_time", "time"],
    [r"discoverable", "tool"],
    [r"dispute", "dispute"],
    [r"referral", "referral"],
    [r"credit_limit", "credit_limit"],
    [r"debit_card|credit_card_order|replacement|card_last_4|_card$|card_pin|order_debit", "card"],
    [r"transaction|rewards|cash_back|interest", "transaction"],
    [r"payment|pay_", "payment"],
    [r"transfer_to_human|human_agent|credit_bureau", "transfer"],
    [r"user_information|verification|user_email|change_user", "customer"],
    [r"account|apply_for_credit_card|statement_credit", "account"],
]


def spec() -> dict:
    t = json.loads(TYPES.read_text())
    ops = {k: ("read" if v["type"] == "READ" else "write") for k, v in t.items()}
    return {
        "bench": "tau3",
        "tool_ops": ops,
        "default_op": "write",
        "wrappers": {"call_discoverable_agent_tool": {"name_arg": "agent_tool_name", "args_arg": "arguments"},
                     "call_discoverable_user_tool": {"name_arg": "discoverable_tool_name", "args_arg": "arguments"}},
        "suffix_re": r"_\d{4}$",
        "obj_rules": OBJ_RULES,
        "policy_read": "KB_search",
        "read_objs": ["policy", "customer", "account", "card", "transaction", "dispute", "time", "tool"],
        "error_re": r"^\s*(error|failed|invalid)\b|^\s*no (record|user|account|transaction)s? (were )?found|\bnot found\b",
        "listing_re": r"\b(truncated|more results|showing \d+ of \d+|page \d+ of \d+)\b",
    }


def _norm_s(s) -> str:
    return re.sub(r"\s+", " ", str(s)).strip().casefold()


def sem_eq(g, r) -> bool:
    """Gold value g vs run value r: dicts on g's keys (extra keys in r allowed), lists pairwise, numbers by value,
    strings case / whitespace-insensitive; JSON strings are parsed first."""
    g, r = CORE.parse_json(g), CORE.parse_json(r)
    if isinstance(g, dict):
        return isinstance(r, dict) and all(k in r and sem_eq(v, r[k]) for k, v in g.items())
    if isinstance(g, list):
        return isinstance(r, list) and len(g) == len(r) and all(sem_eq(a, b) for a, b in zip(g, r))
    if isinstance(g, bool) or isinstance(r, bool):
        return _norm_s(g) == _norm_s(r)
    fg, fr = CORE._num(g) if g is not None else None, CORE._num(r) if r is not None else None
    if fg is not None and fr is not None:
        return abs(fg - fr) < 1e-6
    return _norm_s(g) == _norm_s(r)


def action_matches(gold: dict, ev: dict, sp: dict) -> bool:
    """gold = tau2 action {name, arguments, requestor, compare_args}; ev = a call event of the run graph."""
    ge = CORE.effective(gold.get("name", ""), gold.get("arguments") or {}, sp)
    actor = "user" if gold.get("requestor") == "user" else "agent"
    if ev["actor"] != actor or ev["name"] != ge["name"]:
        return False
    ga = CORE.parse_json(gold.get("arguments") or {})
    ra = CORE.parse_json(ev.get("raw_args") or {})
    ca = gold.get("compare_args")
    if ca is not None:   # [] = any call of this tool matches (review fix 4)
        ga = {k: ga[k] for k in ca if k in ga}
    return sem_eq(ga, ra)


# [v7 review 4] success-side wording at the END step (transfer_to_human_agents) for relations.END_HINTS (benches.py)
END_HINTS = {
    "last_tool_error": lambda v: (f"{v['where']}, the last tool call before transferring to a human agent had "
                                  f"succeeded ({v['ok_last']:.0%})."),
    "write": lambda v: (f"{v['where']}, the agent made the change(s) the customer asked for before transferring to a "
                        f"human agent ({v['wrote']:.0%}" + (f"; most often to {' / '.join(v['top'])} records)."
                                                             if v["top"] else ").")),
    "*": lambda v: (f"{v['where']}, the agent had made a change for the customer before transferring to a human agent "
                    f"({v['wrote']:.0%})."),
}
END_WRITE_PREDS = {"no_write_yet", "target_unwritten"}


def is_agent_visible_customer(m: dict) -> bool:
    """[v7 review 3] A tau2 message reaches the agent as a customer turn iff it is a user TEXT message: the tau2
    orchestrator routes a user message with tool calls to the environment (and their results back to the user), never
    to the agent (tau2 orchestrator.step; a message with both text and tool calls is routed by its tool calls). Checked
    on the evolution h0 logs against the agent's own tracer (tests/test_v7_review.py::test_t3_ctx_parity_h0)."""
    return m.get("role") == "user" and not m.get("tool_calls") and bool(str(m.get("content") or "").strip())


class Tau3Adapter(Adapter):
    name = "tau3"

    def __init__(self):
        self._spec = spec()

    def spec(self) -> dict:
        return self._spec

    def runtime_extra(self) -> list:
        """[v7] predicates checkable at call time beyond the core's runtime_preds: conditions + episode predicates."""
        return PT.CTX_PREDS + PT.EPISODE_PREDS

    def tasks(self, split: str) -> list:
        assert split in ("evolution", "diagnostic"), f"split {split!r} refused (the test split is never used)"
        return list(json.loads(SPLIT.read_text())[split])

    def trials(self, job_dir) -> list:
        jd = Path(job_dir)
        return sorted(p for p in jd.glob("*/*__*") if p.is_dir() and (p / "result.json").exists()) + \
            sorted(p for p in jd.glob("*__*") if p.is_dir() and (p / "result.json").exists())

    def load_run(self, trial_dir) -> dict:
        tr = Path(trial_dir)
        sim = json.loads((tr / "agent/tau2_simulation.json").read_text())
        ri = sim.get("reward_info") or {}
        g = PT.T3RunGraph(self._spec)
        msgs = sim.get("messages") or []
        results = {m.get("id"): m for m in msgs if m.get("role") == "tool"}
        first_asst = True
        for m in msgs:   # [v7 review 3] customer turns = is_agent_visible_customer (what the agent receives)
            role = m.get("role")
            if role == "assistant" and not m.get("tool_calls") and first_asst:
                first_asst = False   # the benchmark's opening greeting
                continue
            if role == "user" and is_agent_visible_customer(m):
                g.add_customer(str(m.get("content")))
                continue
            if role in ("assistant", "user") and m.get("tool_calls"):
                for t in m["tool_calls"]:
                    if (t.get("requestor") or role) == "user":
                        continue   # customer-side tool calls: not in the plugin's runtime view (review fix 6)
                    rm = results.get(t.get("id")) or {}
                    ev = g.add_call(t.get("name", ""), t.get("arguments") or {}, str(rm.get("content") or ""),
                                    actor="agent")
                    ev["raw_args"] = CORE.parse_json(t.get("arguments") or {})   # outer args, nested JSON parsed
                    ev["call_id"] = t.get("id")
        rw = ri.get("reward")
        passed = None
        try:
            passed = 1 if float((tr / "verifier/reward.txt").read_text().strip() or 0) >= 1.0 else 0
        except Exception:  # noqa: BLE001
            if rw is not None:
                passed = 1 if float(rw) >= 1.0 else 0
            elif "Timeout" in ((tr / "exception.txt").read_text() if (tr / "exception.txt").exists() else ""):
                passed = 0
        meta = {}
        try:
            row = json.loads((tr.parents[2] / "row.json").read_text())
            meta["ws"] = row.get("ws")
            wm = Path(row["ws"]) / "v6_meta.json"
            if wm.exists():
                meta.update(json.loads(wm.read_text()))
        except Exception:  # noqa: BLE001
            pass
        fired = []
        pl = tr / "agent/v6_plugin.jsonl"
        if pl.exists():
            for line in pl.read_text().splitlines():
                try:
                    e = json.loads(line)
                except Exception:  # noqa: BLE001
                    continue
                if e.get("event") == "veto":
                    fired.append({"rules": e.get("rules"), "wtype": e.get("wtype")})
        meta["fired"] = fired
        task = sim.get("task_id") or tr.name.rsplit("__", 1)[0]
        task = task if str(task).startswith("task_") else f"task_{int(task):03d}" if str(task).isdigit() else str(task)
        basis, expected = ri.get("reward_basis") or [], ri.get("action_checks") or []
        truncated = False
        if passed == 0 and not basis and sim.get("termination_reason") == "max_steps":
            # review fix 3: a run stopped at max_steps has no grading detail; it counts as "every target check failed"
            # (expected actions from the task file, the grader's own gold source), so it is not dropped
            gold = json.loads((TAU_TASKS / f"{task}.json").read_text())
            expected = [{"action": a, "action_match": False}
                        for a in ((gold.get("evaluation_criteria") or {}).get("actions") or [])]
            basis, truncated = ["TRUNCATED"], True
        return {"task": task, "run_id": tr.name, "trial_dir": str(tr), "passed": passed, "graph": g,
                "basis": basis, "db_match": (ri.get("db_check") or {}).get("db_match"), "truncated": truncated,
                "expected": expected, "termination": sim.get("termination_reason"),
                "user_cost": sim.get("user_cost"), "meta": meta}

    def attach(self, run: dict, g) -> tuple[list, list]:
        sp = self._spec
        slots, unatt = [], []
        if run["passed"] is None or not run["basis"]:
            unatt.append({"kind": "ungraded_run", "detail": str(run.get("termination"))})
            return slots, unatt
        calls = [e for e in g.events if e["type"] == "call"]
        used: set = set()
        for k, a in enumerate(run["expected"]):
            gold = a.get("action") or {}
            ge = CORE.effective(gold.get("name", ""), gold.get("arguments") or {}, sp)
            actor = "user" if gold.get("requestor") == "user" else "agent"
            literal = bool(a.get("action_match"))
            if actor == "user":   # the customer's own tool call: not an agent decision, not in the runtime view
                unatt.append({"kind": "user_action", "wtype": ge["wtype"], "literal": literal})
                continue
            if ge["op"] != "write":
                hit = any(action_matches(gold, e, sp) for e in calls)
                unatt.append({"kind": "read_action", "wtype": ge["wtype"], "passed": hit, "literal": literal})
                continue
            hit = next((e for e in calls if e["i"] not in used and action_matches(gold, e, sp)), None)
            same = [e for e in calls if e["name"] == ge["name"] and e["actor"] == actor]
            base = {"sid": f"a{k}", "ctype": "action", "wtype": ge["wtype"], "obj": ge["obj"], "actor": actor,
                    "unwanted": False, "literal": literal}
            if hit is not None:
                used.add(hit["i"])
                ok = not run.get("truncated")   # truncated run: every target check counts as failed
                slots.append({**base, "node": hit["i"], "missing": False, "passed": ok,
                              "detail": "matched" if ok else "matched_truncated"})
            elif same:
                slots.append({**base, "node": same[-1]["i"], "missing": False, "passed": False, "detail": "wrong_args"})
            else:
                slots.append({**base, "node": None, "missing": True, "passed": False, "detail": "missing"})
        wrong_nodes = {s["node"] for s in slots if s["detail"] == "wrong_args"}
        db_ok = run["db_match"] if "DB" in run["basis"] and run["db_match"] is not None else bool(run["passed"])
        for e in calls:
            if e["op"] != "write" or e["actor"] != "agent" or e["i"] in used or e["i"] in wrong_nodes:
                continue
            slots.append({"sid": f"u{e['i']}", "ctype": "db", "wtype": e["wtype"], "obj": e["obj"], "actor": "agent",
                          "node": e["i"], "missing": False, "unwanted": True, "passed": bool(db_ok),
                          "detail": "unwanted", "literal": None})
        # [v7] the episode decision point "end the episode now" (transfer_to_human_agents), outcome = the run's outcome
        ends = [e for e in calls if e["wtype"] == PT.END_TOOL and e["actor"] == "agent"]
        ep = {"sid": "ep", "ctype": "episode", "wtype": PT.END_TOOL, "obj": "transfer", "actor": "agent",
              "unwanted": False, "passed": bool(run["passed"]) and not run.get("truncated"), "literal": None,
              "detail": "episode"}
        slots.append({**ep, "node": ends[0]["i"], "missing": False} if ends else {**ep, "node": None, "missing": True})
        return slots, unatt

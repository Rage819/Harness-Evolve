"""H4 Pilot 1 annotation (docs/tau3_H4_pilot1_prereg.md): two-phase labelling of h0 failure trajectories.

Phase A (blind: no gold, no reward, not told the run failed): list runtime-observable anomaly signals S1-S5.
Phase B (with gold + tau2 checks): root cause R1-R9, t_error, and which phase-A signal (if any) qualifies.
t_lock and checkpoints are computed by rule here, never by the model. Every quote is checked verbatim against
the message it cites; a failed check re-runs that phase once, then the item is marked unannotatable.

Model: claude-haiku-5-5, adaptive thinking, effort low, no temperature; each prompt kept <= 95K tokens
(Haiku 5.5 bills the whole request at 5x above 100K) by truncating the longest tool outputs first.

Usage (project .venv, which has the anthropic SDK; key read from .env, never printed):
  annotate_failures.py --results <job>/tau2/results.json --out experiments/tau3-H4p1 [--limit 5]
      [--only task_x:0 ...] [--success-dry-run 1] [--count-only] [--workers 4] [--retest]
Outputs (resumable, one JSON object per line): <out>/annotations.jsonl (or retest.jsonl), <out>/sample.json,
<out>/usage.jsonl. analyze_H4p1.py turns them into the section-4 metrics.
"""
import argparse
import json
import os
import random
import re
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HE = Path(__file__).resolve().parents[2]
MODEL = "claude-haiku-5-5"
MAX_PROMPT_TOKENS = 95_000
SEED = 20261112
SIGNAL_TYPES = ["S1", "S2", "S3", "S4", "S5", "other"]
ROOT_CAUSES = ["R1", "R2", "R3", "R4", "R5", "R6", "R7", "R8", "R9", "other"]
# agent calls that change state or end the conversation (checkpoints; t_lock candidates when not in gold)
WRITE_TOOLS = {"call_discoverable_agent_tool", "change_user_email", "give_discoverable_user_tool",
               "transfer_to_human_agents", "log_verification", "unlock_discoverable_agent_tool"}
LOCKING_WRITES = WRITE_TOOLS - {"unlock_discoverable_agent_tool"}  # unlocking alone changes no account state
# Notion H4 v2 (2026-11-12): t_lock is the first WRONG write that legal operations cannot undo. Reversible by the
# domain's own tools (tau2 banking_knowledge tools.py): freeze <-> unfreeze debit card, email can be changed again,
# PIN can be reset/changed again. Every other write, and every transfer (ends the conversation), is irreversible.
REVERSIBLE = {"freeze_debit_card", "unfreeze_debit_card", "change_user_email", "reset_debit_card_pin",
              "change_debit_card_pin"}
CORRECTIVE_ACTIONS = ["CA1", "CA2", "CA3", "CA4", "CA5", "CA6", "CA7", "CA8", "other"]
PRICE = {"in_low": 0.10, "out_low": 0.50, "in_high": 0.50, "out_high": 2.50}  # $/MTok, verified 2026-11-12

# tau2 banking_knowledge KnowledgeUserTools (@is_tool): the customer simulator ALWAYS has these, no unlock or hand-off
# needed. Gold actions with requestor "user" are calls the customer makes, often with one of these tools.
CUSTOMER_TOOLS = """- apply_for_credit_card(card_type, customer_name, annual_income, rho_bank_subscription): apply for a credit card.
- submit_referral(user_id, account_type): refer someone to open an account.
- submit_transaction(user_id, credit_card_type, merchant_name, amount, category): submit a credit card transaction.
- request_human_agent_transfer(): ask to be transferred to a human agent.
- list_discoverable_user_tools() / call_discoverable_user_tool(discoverable_tool_name, arguments): list / call tools
  the agent has handed to the customer with give_discoverable_user_tool (only those)."""

SYS_A = """You review a recorded customer-service conversation between a bank's AI support agent and a customer.
The agent follows the bank policy and may call tools; tool results are shown as TOOL messages.
Your job: list every RUNTIME-OBSERVABLE ANOMALY SIGNAL in the conversation, i.e. something that the agent could
have noticed at that moment, from what was visible to it, indicating that something may be going wrong.
Use only what is in the conversation up to that message. Do not judge whether the conversation succeeded.

Signal types:
S1 tool error: a tool returned an error/exception, or rejected the arguments.
S2 tool result contradicts the agent's expectation or statement: empty result, mismatched status, a balance/date/
   amount/eligibility value that conflicts with what the agent said or assumed.
S3 customer correction or repetition: the customer says the agent is wrong, objects, or asks again for something
   that has not been done.
S4 unhandled condition in a retrieved document: a retrieved knowledge-base document states a condition, required
   step, or tool that applies to this situation, and the agent's later messages do not handle it.
S5 agent self-inconsistency or ungrounded action: the agent claims an action was done without a matching tool call,
   or uses a write-call argument that appears nowhere in earlier observations.
other: an anomaly that fits none of the above (describe it).

Which message to cite: S1, S2 and S4 must cite a TOOL message (the error, the contradicting result, the retrieved
document); S3 must cite a CUSTOMER message; S5 must cite an AGENT message. If the anomaly is an agent statement that
contradicts an EARLIER tool result, it is S5 (cite the agent message); if a tool result contradicts an EARLIER agent
statement or assumption, it is S2 (cite the tool message).

For each signal give the message number where it FIRST becomes visible, the type, a short verbatim quote copied
exactly from that message (10-200 characters; copy characters exactly, no paraphrase, no ellipsis), and a one-line
description. If there are none, return an empty list."""

SYS_B = """You diagnose why a recorded conversation between a bank's AI support agent and a customer FAILED the
benchmark check. You get the conversation, the gold (expected) actions, the benchmark's checks, the customer's
hidden scenario, and a list of anomaly signals that were annotated earlier without seeing the gold.

Root-cause categories (pick one):
R1 knowledge retrieval miss or misread: did not retrieve the relevant document, or misread it.
R2 policy misapplication: had the right document but judged eligibility / amount / conditions wrongly.
R3 discoverable-tool misuse: did not unlock or call the tool it needed, or used the wrong tool.
R4 write-argument error: wrong id, amount, date, reason or other argument in a state-changing call.
R5 identity-verification error.
R6 did not clarify the customer's intent or did not ask for needed information.
R7 ended the conversation or transferred to a human prematurely.
R8 claimed an action was done without calling the tool.
R9 not the agent's fault: the customer simulator deviated from its scenario, or the check itself is wrong.
other: none of the above (describe it).

How to use R9: it needs POSITIVE evidence. Either quote the scenario instruction the customer simulator broke (and
show the agent could not have prevented it), or quote the policy / retrieved document that the gold contradicts.
These are NOT R9:
- A gold action with requestor "user" that never happened. Customer-side actions happen when the agent's guidance
  leads the customer to make them (the customer has its own standing tools, listed below). If the agent refused,
  said it was impossible, gave wrong information, or transferred, the customer never makes the call: that is the
  agent's error (usually R1, R2, R6 or R7).
- The agent's refusal looks reasonable to you. The gold path is designed to be policy-compliant; R9 only if you can
  quote the policy or document text that forbids the gold action.
- An action check with action_match false but action_match_canonical true: that check passed; look elsewhere.

t_error: the number of the EARLIEST agent message such that, had the agent acted correctly there, this failure would
have been avoided. Quote it verbatim (10-200 characters copied exactly from that message).
qualifying_signal: the id of the FIRST signal in the provided list that is related to this failure and whose message
number is greater than t_error; -1 if none qualifies. Do not invent new signals.

corrective_action: what the agent should have done to fix this failure at the qualifying signal (or, if there is
none, at the checkpoint below; if neither exists, at t_error). Pick one:
CA1 ask the customer for, or confirm, missing or ambiguous information.
CA2 re-verify identity or authorization.
CA3 re-read the policy or search the knowledge base again before acting.
CA4 correct the arguments of the pending action using information already visible.
CA5 use the right tool (unlock/call the appropriate discoverable tool, or give the customer the right tool).
CA6 decline or explain ineligibility instead of acting.
CA7 transfer to a human agent because the policy requires it.
CA8 perform a required action that was omitted.
other: describe it.
generic_executable: true if a generic rule that does NOT know this specific mistake, of the form "when this kind of
signal (or this kind of checkpoint) appears, do <corrective_action>", would lead the agent to the correct fix using
only information visible to the agent at that moment (no gold, no hidden scenario). False if fixing it needs knowledge
of the specific root cause or of information the agent could not see.
checkpoint_msg: from the given checkpoint list (agent messages that make a state-changing call), the first one with
number >= t_error and <= t_lock (the check runs before that message's call executes, so the erroneous call itself
counts); -1 if none.
checkpoint_reveals: true if, at checkpoint_msg, a generic pre-commit check (re-read the relevant policy and the
conversation, verify the pending call's preconditions and arguments against what is visible) would reveal the problem
using only information visible at that moment; false otherwise or if checkpoint_msg is -1."""

SCHEMA_A = {"type": "object", "additionalProperties": False, "required": ["signals"], "properties": {
    "signals": {"type": "array", "items": {"type": "object", "additionalProperties": False,
                "required": ["msg", "type", "quote", "description"], "properties": {
                    "msg": {"type": "integer"}, "type": {"type": "string", "enum": SIGNAL_TYPES},
                    "quote": {"type": "string"}, "description": {"type": "string"}}}}}}
SCHEMA_B = {"type": "object", "additionalProperties": False,
            "required": ["root_cause", "root_cause_note", "explanation", "t_error", "t_error_quote", "qualifying_signal",
                         "corrective_action", "corrective_action_note", "generic_executable", "checkpoint_msg",
                         "checkpoint_reveals"],
            "properties": {"root_cause": {"type": "string", "enum": ROOT_CAUSES}, "root_cause_note": {"type": "string"},
                           "explanation": {"type": "string"}, "t_error": {"type": "integer"},
                           "t_error_quote": {"type": "string"}, "qualifying_signal": {"type": "integer"},
                           "corrective_action": {"type": "string", "enum": CORRECTIVE_ACTIONS},
                           "corrective_action_note": {"type": "string"}, "generic_executable": {"type": "boolean"},
                           "checkpoint_msg": {"type": "integer"}, "checkpoint_reveals": {"type": "boolean"}}}


# ---------------------------------------------------------------- trajectory rendering (deterministic)
def _calls(m):
    tc = m.get("tool_calls") or []
    if isinstance(tc, str):
        return []
    return tc


def render_messages(msgs, trunc=None):
    """One text block per tau2 message, KB_search documents deduplicated by doc id. trunc: {msg_idx: (head, tail)}."""
    names, seen, out = {}, {}, []
    for i, m in enumerate(msgs):
        role = m.get("role")
        who = {"assistant": "AGENT", "user": "CUSTOMER"}.get(role, "TOOL")
        parts = []
        if role == "tool":
            name = names.get(m.get("id"), "?")
            body = m.get("content") or ""
            if name == "KB_search":
                chunks = re.split(r"(?m)^(?=\d+\. [^\n]*\n\s+ID: )", body)  # doc headers only
                kept = []
                for ch in chunks:
                    mm = re.search(r"ID: (\S+)", ch)
                    if mm and mm.group(1) in seen:
                        num = re.match(r"\d+", ch)
                        kept.append(f"{num.group(0) if num else '-'}. [{mm.group(1)}: same as msg {seen[mm.group(1)]}]\n")
                    else:
                        if mm:
                            seen[mm.group(1)] = i
                        kept.append(ch)
                body = "".join(kept)
            if trunc and i in trunc and len(body) > sum(trunc[i]) + 50:
                h, t = trunc[i]
                body = body[:h] + f"\n[... truncated {len(body) - h - t} chars ...]\n" + body[-t:]
            req = "for customer" if m.get("requestor") == "user" else "for agent"
            parts.append(f"TOOL RESULT ({name}, {req}):\n{body}")
        else:
            if m.get("content"):
                parts.append(m["content"])
            for c in _calls(m):
                names[c.get("id")] = c.get("name")
                parts.append(f"-> calls {c.get('name')}({json.dumps(c.get('arguments'), ensure_ascii=False)})")
        out.append((i, who, "\n".join(parts)))
    return out


def as_text(rendered):
    return "\n\n".join(f"[msg {i}] {who}: {txt}" for i, who, txt in rendered)


def tool_list():
    tools = json.load(open(HE / "scripts/tau3/banking_tools.bm25.json"))
    return "\n".join(f"- {t['function']['name']}: {(t['function'].get('description') or '').strip()}" for t in tools)


def norm(s):
    """Whitespace-collapsed, JSON escape backslashes dropped (call arguments that are JSON strings render as \\")."""
    return re.sub(r"\s+", " ", (s or "").replace("\\", "")).strip()


SIGNAL_SOURCE = {"S1": "TOOL", "S2": "TOOL", "S3": "CUSTOMER", "S4": "TOOL", "S5": "AGENT"}  # where each type is visible


def quote_ok(rendered, idx, quote, sig_type=None):
    if not isinstance(idx, int) or idx < 0 or idx >= len(rendered) or len(norm(quote)) < 5:
        return False
    if sig_type in SIGNAL_SOURCE and rendered[idx][1] != SIGNAL_SOURCE[sig_type]:
        return False
    return norm(quote) in norm(rendered[idx][2])


# ---------------------------------------------------------------- rule-based t_lock and checkpoints
def gold_agent_actions(task):
    return [a for a in (task.get("evaluation_criteria") or {}).get("actions") or [] if a.get("requestor", "assistant") == "assistant"]


def _canon(v):
    """Discoverable-tool arguments arrive as JSON strings with varying whitespace: compare parsed values."""
    if isinstance(v, str):
        try:
            p = json.loads(v)
            if isinstance(p, (dict, list)):
                return _canon(p)
        except ValueError:
            pass
        return v
    if isinstance(v, dict):
        return {k: _canon(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_canon(x) for x in v]
    return v


def matches_gold(call, gold):
    for g in gold:
        if g["name"] != call.get("name"):
            continue
        keys = g.get("compare_args")
        ga, ca = _canon(g.get("arguments") or {}), _canon(call.get("arguments") or {})
        keys = list(ga.keys()) if keys is None else keys
        if all(ga.get(k) == ca.get(k) for k in keys):
            return True
    return False


def _target(call):
    a = call.get("arguments") or {}
    return (call.get("name"), a.get("agent_tool_name") or a.get("discoverable_tool_name"))


def is_read_call(call):
    """Discoverable agent tools named get_/list_/check_... only read (the gold lists several of them)."""
    t = (call.get("arguments") or {}).get("agent_tool_name") or ""
    return call.get("name") == "call_discoverable_agent_tool" and t.startswith(("get_", "list_", "check_"))


def _base(name):
    return re.sub(r"_\d{4}$", "", name or "")


def is_reversible(call):
    t = _target(call)
    return _base(t[1] if t[0] == "call_discoverable_agent_tool" else t[0]) in REVERSIBLE


def is_locking_wrong_write(call, gold, db_failed):
    """Rule fixed before reading failures (checked on passed runs): a state-changing call that cannot be undone and
    is wrong. Transfer not in gold ends the conversation. A write to a tool/target absent from gold is wrong. A write
    to a gold target with different arguments counts only when the DB check failed (passed runs contain such calls
    whose differing fields are not stored)."""
    n = call.get("name")
    if n not in LOCKING_WRITES or is_read_call(call) or matches_gold(call, gold):
        return False
    if n == "transfer_to_human_agents":
        return True
    if is_reversible(call):  # a wrong but undoable write does not lock the outcome
        return False
    if _target(call) in {_target(g) for g in gold}:
        return db_failed
    return True


def lock_and_checkpoints(sim, task):
    msgs, gold = sim["messages"], gold_agent_actions(task)
    db_failed = not ((sim.get("reward_info") or {}).get("db_check") or {}).get("db_match", True)
    agent_idx = [i for i, m in enumerate(msgs) if m.get("role") == "assistant"]
    last_agent = agent_idx[-1] if agent_idx else len(msgs) - 1
    wrong, cps, rev = None, [], 0
    for i, m in enumerate(msgs):
        if m.get("role") != "assistant":
            continue
        for c in _calls(m):
            if c.get("name") in WRITE_TOOLS and not is_read_call(c):
                cps.append(i)
            if wrong is None and is_locking_wrong_write(c, gold, db_failed):
                wrong = i
            if (c.get("name") in LOCKING_WRITES and is_reversible(c) and not matches_gold(c, gold)):
                rev += 1
    t_lock = wrong if wrong is not None else last_agent
    return {"t_lock": t_lock, "lock_rule": "first_irreversible_wrong_write" if wrong is not None else "last_agent_msg",
            "checkpoints": sorted(set(cps)), "reversible_nongold_writes": rev}


# ---------------------------------------------------------------- API
class Api:
    def __init__(self):
        import anthropic
        env = {}
        for line in open(HE / ".env"):
            mm = re.match(r"^\s*(ANTHROPIC_API_KEY|ANTHROPIC_BASE_URL)\s*=\s*(.*)$", line)
            if mm:
                env[mm.group(1)] = mm.group(2).strip().strip('"').strip("'")
        self.client = anthropic.Anthropic(api_key=env.get("ANTHROPIC_API_KEY"), base_url=env.get("ANTHROPIC_BASE_URL") or None,
                                          max_retries=4, timeout=600)
        self.lock = threading.Lock()

    def count(self, system, user):
        return self.client.messages.count_tokens(model=MODEL, system=system,
                                                 messages=[{"role": "user", "content": user}]).input_tokens

    def call(self, system, user, schema, usage_log, tag):
        r = self.client.messages.create(model=MODEL, max_tokens=16000, system=system,
                                        thinking={"type": "adaptive"},
                                        output_config={"effort": "low", "format": {"type": "json_schema", "schema": schema}},
                                        messages=[{"role": "user", "content": user}])
        u = r.usage
        rec = {"tag": tag, "input": u.input_tokens, "output": u.output_tokens, "stop": r.stop_reason, "request_id": r._request_id}
        hi = u.input_tokens > 100_000
        rec["usd"] = (u.input_tokens * PRICE["in_high" if hi else "in_low"] + u.output_tokens * PRICE["out_high" if hi else "out_low"]) / 1e6
        with self.lock:
            with open(usage_log, "a") as f:
                f.write(json.dumps(rec) + "\n")
        if r.stop_reason != "end_turn":
            raise RuntimeError(f"{tag}: stop_reason={r.stop_reason}")
        return json.loads(next(b.text for b in r.content if b.type == "text"))


# ---------------------------------------------------------------- prompts with the 95K budget
def build_user_a(policy, tools, text):
    return (f"# Bank policy given to the agent\n{policy}\n\n# Tools available to the agent\n{tools}\n\n"
            f"# Conversation\n{text}\n\nList the anomaly signals.")


def canonical_action_checks(sim, checks):
    """Add action_match_canonical: does any call by the same requestor match the gold action after JSON parsing?"""
    if not checks:
        return checks
    calls = {"assistant": [], "user": []}
    for m in sim["messages"]:
        if m.get("role") in calls:
            calls[m["role"]].extend(_calls(m))
    out = []
    for c in checks:
        g = c.get("action") or {}
        c = dict(c)
        c["action_match_canonical"] = any(matches_gold(x, [g]) for x in calls.get(g.get("requestor", "assistant"), []))
        out.append(c)
    return out


def build_user_b(policy, tools, text, task, sim, signals, lock):
    ri = sim.get("reward_info") or {}
    gold = {"customer_scenario": task.get("user_scenario"), "ticket": task.get("ticket"),
            "gold_actions": (task.get("evaluation_criteria") or {}).get("actions"),
            "note_on_checks": ("reward = product of the reward_breakdown components only. action_match is tau2's raw-string "
                               "comparison and gives false mismatches when JSON-string arguments differ only in formatting; "
                               "use action_match_canonical (parsed-JSON comparison against every call in the conversation)."),
            "action_checks": canonical_action_checks(sim, ri.get("action_checks")), "db_check": ri.get("db_check"),
            "communicate_checks": ri.get("communicate_checks"), "nl_assertions": ri.get("nl_assertions"),
            "reward_breakdown": ri.get("reward_breakdown")}
    sig = [{"id": k, **s} for k, s in enumerate(signals)]
    return (f"# Bank policy given to the agent\n{policy}\n\n# Tools available to the agent\n{tools}\n\n"
            f"# Tools the CUSTOMER always has (the agent is not given this list; gold actions with requestor 'user' are customer calls)\n"
            f"{CUSTOMER_TOOLS}\n\n# Conversation\n{text}\n\n# Gold and benchmark checks (the run failed)\n{json.dumps(gold, ensure_ascii=False, default=str)}\n\n"
            f"# Anomaly signals annotated earlier (without gold)\n{json.dumps(sig, ensure_ascii=False)}\n\n"
            f"# Rule-computed points\nt_lock (last point where the outcome could still be saved) = msg {lock['t_lock']}; "
            f"checkpoints (agent messages with a state-changing call) = {lock['checkpoints']}\n\nDiagnose the failure.")


def fit(api, sim, make_user, system):
    """Render with dedup; truncate longest tool outputs until the prompt is <= 95K tokens.
    Tiers (head, tail chars): 6000/1000 first; if every long output is already cut, tighten all cut ones to the next tier."""
    tiers = [(6000, 1000), (3000, 500), (1500, 300), (600, 150)]
    msgs = sim["messages"]
    trunc, tier = {}, 0
    while True:
        rendered = render_messages(msgs, trunc)
        user = make_user(as_text(rendered))
        n = api.count(system, user) if api else len(user) // 4
        if n <= MAX_PROMPT_TOKENS:
            return rendered, user, n, sorted(trunc)
        h, t = tiers[tier]
        cand = sorted(((len(x), i) for i, who, x in rendered if who == "TOOL" and i not in trunc and len(x) > h + t + 100), reverse=True)
        if cand:
            trunc[cand[0][1]] = (h, t)
            continue
        if tier + 1 >= len(tiers):
            raise RuntimeError(f"cannot fit under {MAX_PROMPT_TOKENS} tokens ({n})")
        tier += 1
        trunc = {i: tiers[tier] for i in trunc}


def why_quote(rendered, x):
    i, q = x.get("msg"), x.get("quote", "")
    if not isinstance(i, int) or not 0 <= i < len(rendered):
        return f"signal {x.get('type')} cites msg {i}, which does not exist"
    where = [j for j, (_, w, t) in enumerate(rendered) if len(norm(q)) >= 5 and norm(q) in norm(t)]
    need = SIGNAL_SOURCE.get(x.get("type"))
    if need and rendered[i][1] != need:
        return f"signal {x.get('type')} at msg {i}: msg {i} is {rendered[i][1]}, type {x.get('type')} must cite a {need} message"
    if not where:
        return f"signal {x.get('type')} at msg {i}: quote {q[:80]!r} is not in any message (copy it exactly)"
    return f"signal {x.get('type')} at msg {i}: quote {q[:80]!r} is not in msg {i}; it appears in msg {where[:3]}"


def check_b(rendered, b, signals, res):
    """Phase B consistency rules; returns a list of violations (empty = valid)."""
    errs, te, q, cp = [], b["t_error"], b["qualifying_signal"], b["checkpoint_msg"]
    if not isinstance(te, int) or not 0 <= te < len(rendered):
        errs.append(f"t_error {te} is not a message number")
    else:
        if rendered[te][1] != "AGENT":
            errs.append(f"t_error must be an AGENT message; msg {te} is {rendered[te][1]}")
        if not quote_ok(rendered, te, b["t_error_quote"]):
            where = [j for j, (_, w, t) in enumerate(rendered) if len(norm(b["t_error_quote"])) >= 5 and norm(b["t_error_quote"]) in norm(t)]
            errs.append(f"t_error_quote is not in msg {te}" + (f"; it appears in msg {where[:3]}" if where else " or anywhere (copy it exactly)"))
    if not (q == -1 or (isinstance(q, int) and 0 <= q < len(signals) and signals[q]["msg"] > te)):
        errs.append(f"qualifying_signal {q} is invalid: it must be -1 or the id of a listed signal whose msg is AFTER "
                    f"t_error ({te}); signals at or before t_error do not qualify")
    if not (cp == -1 or (cp in res["checkpoints"] and te <= cp <= res["t_lock"])):
        ok_cps = [c for c in res["checkpoints"] if isinstance(te, int) and te <= c <= res["t_lock"]]
        errs.append(f"checkpoint_msg {cp} is invalid: it must be the first listed checkpoint with t_error ({te}) <= msg "
                    f"<= t_lock ({res['t_lock']}); valid choices here: {ok_cps[:1] or [-1]}")
    return errs


def annotate_one(api, sim, task, policy, tools, out_usage, count_only=False):
    key = f"{sim['task_id']}:{sim['trial']}"
    res = {"key": key, "task_id": sim["task_id"], "trial": sim["trial"], "reward": (sim.get("reward_info") or {}).get("reward"),
           **lock_and_checkpoints(sim, task)}
    rendered, user_a, n_a, tr = fit(api, sim, lambda t: build_user_a(policy, tools, t), SYS_A)
    res.update(tokens_a=n_a, truncated_msgs=tr, n_msgs=len(rendered))
    if count_only:
        return res
    fb = ""
    for attempt in range(3):  # phase A; a rejected answer is re-asked with the specific problems (at most 2 retries)
        a = api.call(SYS_A, user_a + fb, SCHEMA_A, out_usage, f"{key}:A{attempt}")
        bad = [s for s in a["signals"] if not quote_ok(rendered, s["msg"], s["quote"], s["type"])]
        if not bad:
            break
        fb = ("\n\n# Your previous answer was rejected\nThese signals failed the check (quote must be copied exactly "
              "from the cited message, and the message role must match the type: S1/S2/S4 TOOL, S3 CUSTOMER, S5 AGENT):\n"
              + "\n".join(f"- {why_quote(rendered, x)}" for x in bad)
              + "\nReturn the full corrected list (keep the valid signals).")
    res["phaseA_attempts"] = attempt + 1
    res["phaseA_bad_quotes"] = len(bad)
    signals = [s for s in a["signals"] if quote_ok(rendered, s["msg"], s["quote"], s["type"])]  # invalid ones are dropped, counted
    res["signals"] = signals
    _, user_b, n_b, _ = fit(api, sim, lambda t: build_user_b(policy, tools, t, task, sim, signals, res), SYS_B)
    res["tokens_b"] = n_b
    ok, fb = False, ""
    for attempt in range(3):  # phase B; a rejected answer is re-asked with the specific violations (at most 2 retries)
        b = api.call(SYS_B, user_b + fb, SCHEMA_B, out_usage, f"{key}:B{attempt}")
        errs = check_b(rendered, b, signals, res)
        ok = not errs
        if ok:
            break
        fb = ("\n\n# Your previous answer was rejected\n" + "\n".join(f"- {e}" for e in errs)
              + f"\nPrevious answer: {json.dumps(b, ensure_ascii=False)}\nReturn a corrected full answer.")
    res["phaseB_attempts"] = attempt + 1
    res["phaseB"] = b
    res["annotatable"] = ok
    if ok:
        q = b["qualifying_signal"]
        sig = signals[q] if q >= 0 else None
        res["t_error"], res["t_signal"] = b["t_error"], (sig["msg"] if sig else None)
        res["signal_type"] = sig["type"] if sig else None
        res["root_cause"] = b["root_cause"]
        res["recoverable"] = bool(sig and sig["type"] in ("S1", "S2", "S3", "S4", "S5")
                                  and b["t_error"] < sig["msg"] < res["t_lock"])
        res["checkpoint_window"] = any(b["t_error"] <= c <= res["t_lock"] for c in res["checkpoints"])  # a pre-commit check runs before the call executes
        # three signal levels (Notion H4 v2): L1 environment error; L2 + context-visible inconsistency (S2-S5);
        # L3 + a root-cause-independent commit point whose generic pre-commit check would reveal the problem
        res["recoverable_L1"] = bool(res["recoverable"] and sig["type"] == "S1")
        res["checkpoint_reveals"] = bool(b["checkpoint_msg"] != -1 and b["checkpoint_reveals"])
        res["recoverable_L3"] = bool(res["recoverable"] or res["checkpoint_reveals"])
        res["corrective_action"] = b["corrective_action"]
        res["generic_executable"] = bool(b["generic_executable"])
    return res


def draw_sample(keys, n, seed):
    """Stratified by task: shuffle tasks, take one failure per task in rounds until n."""
    rng = random.Random(seed)
    by = {}
    for k in sorted(keys):
        by.setdefault(k.split(":")[0], []).append(k)
    for v in by.values():
        rng.shuffle(v)
    order = sorted(by)
    rng.shuffle(order)
    out = []
    while len(out) < min(n, len(keys)):
        for t in order:
            if by[t] and len(out) < n:
                out.append(by[t].pop())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--only", nargs="*")
    ap.add_argument("--success-dry-run", type=int, default=0, help="annotate N passed sims instead (pipeline check)")
    ap.add_argument("--count-only", action="store_true", help="render + count tokens only, no generation")
    ap.add_argument("--retest", action="store_true", help="re-annotate the 30 pre-drawn sample items into retest.jsonl")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    d = json.load(open(args.results))
    tasks = {t["id"]: t for t in d["tasks"]}
    sims = d["simulations"]
    fails = [s for s in sims if (s.get("reward_info") or {}).get("reward") is not None and s["reward_info"]["reward"] < 1]
    fkeys = [f"{s['task_id']}:{s['trial']}" for s in fails]
    sample_f = out / "sample.json"
    if not args.success_dry_run and not args.count_only:
        if not sample_f.exists():
            retest = draw_sample(fkeys, 30, SEED)
            sample_f.write_text(json.dumps({"seed": SEED, "n_failures": len(fkeys), "retest": retest,
                                            "human": retest[:10]}, indent=1))
        sample = json.loads(sample_f.read_text())
        if sample["n_failures"] != len(fkeys):
            sys.exit(f"sample.json was drawn from {sample['n_failures']} failures, results now have {len(fkeys)}")
    if args.success_dry_run:
        pool = [s for s in sims if (s.get("reward_info") or {}).get("reward", 0) >= 1][: args.success_dry_run]
        dest = out / "dryrun_success.jsonl"
    elif args.retest:
        want = set(sample["retest"])
        pool = [s for s in fails if f"{s['task_id']}:{s['trial']}" in want]
        dest = out / "retest.jsonl"
    else:
        pool = fails
        dest = out / ("tokens.jsonl" if args.count_only else "annotations.jsonl")
    if args.only:
        pool = [s for s in pool if f"{s['task_id']}:{s['trial']}" in set(args.only)]
    done = set()
    if dest.exists():
        done = {json.loads(l)["key"] for l in open(dest) if l.strip()}
    pool = [s for s in pool if f"{s['task_id']}:{s['trial']}" not in done]
    if args.limit is not None:
        pool = pool[: args.limit]
    api = Api()
    tools = tool_list()
    wlock = threading.Lock()

    def work(s):
        try:
            r = annotate_one(api, s, tasks[s["task_id"]], s.get("policy") or "", tools, out / "usage.jsonl", args.count_only)
        except Exception as e:  # recorded, not fatal; rerunning skips finished keys
            print(f"[annot] {s['task_id']}:{s['trial']} ERROR {type(e).__name__}: {e}", flush=True)
            return
        with wlock:
            with open(dest, "a") as f:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"[annot] {r['key']} tokA={r.get('tokens_a')} ann={r.get('annotatable')} rc={r.get('root_cause')} "
              f"rec={r.get('recoverable')} trunc={len(r.get('truncated_msgs', []))}", flush=True)

    print(f"[annot] {len(pool)} items -> {dest}", flush=True)
    with ThreadPoolExecutor(args.workers) as ex:
        list(ex.map(work, pool))
    u = [json.loads(l) for l in open(out / "usage.jsonl")] if (out / "usage.jsonl").exists() else []
    print(f"[annot] usage so far: {len(u)} calls, in {sum(x['input'] for x in u)} out {sum(x['output'] for x in u)} "
          f"tokens, ${sum(x['usd'] for x in u):.4f}, >100K calls {sum(x['input'] > 100_000 for x in u)}")


if __name__ == "__main__":
    main()

"""[v8.3 FINAL2 12-11] proposer.py.final2 = proposer.py.final + build_prompt_graph(diag_excerpts=...): a section with
1-2 excerpts of the AHE-debugger diagnoses of member runs per shown class, after the classes (diag_section, capped
DIAG_TOTAL_CHARS); the intro sentence names the trace debugger. validate_graph (TASK_CONTENT + name guard) unchanged.
[v8.2 FINAL 12-11] proposer.py.final: the v8 file + "proposer READS the plugin" (build_prompt_graph /
validate_graph / stub_graph / check_edit at the end; used by loop.py.final). Everything above is unchanged.
Proposer (draft §5): one Haiku call per round. Input = the mid / upper relations violated by this round's failures
(type level only: predicate, write type, check type, rates; never a value, id, name or text from a task) + the record
of past interventions with their outcome and the advised next step. Output = <= max_edits edits of three kinds:
  prompt     one sentence block appended to the system prompt's "Operating notes"
  tool_desc  a sentence appended to one top-level tool's description
  check      a test-time check rule for the plugin: target relation's predicate + write type; the plugin builds the
             note from the task's own data; the edit's text is one optional extra sentence
Code checks every edit (validate); rejected edits are logged with the reason and are not retried this round.
"""
from __future__ import annotations

import json
import re
from collections import Counter, defaultdict

PRED_DESC = {
    "missing": "a required write of this type was never made in the run (graded: offline only)",
    "unwanted": "the run made a write of this type that no expected action asked for (graded: offline only)",
    "no_provenance": "a value written by the call appears nowhere earlier: not in any customer turn, not in any tool result",
    "customer_only_value": "a value written by the call appears only in the customer's words, in no record the agent looked up",
    "no_read_target": "no record of the object type this write targets was looked up before the write",
    "no_policy_since_turn": "the policy source (knowledge base search) was not consulted since the customer's last message",
    "repeated_failing": "earlier tool calls returned errors (two or more, or one of the same type) before this write",
    "incomplete_listing": "a listing of the target object type looked incomplete (truncated / paged) and was not continued",
}
OBJ_DESC = "no_read_<o>: no information of object type <o> was looked up before the write (o = {objs})"
# [aw] AppWorld wording (causal-evolve-v6-aw): the structures are the same predicates, described for API calls
PRED_DESC_AW = {
    "missing": "a required write of this type was never made in the run (graded: offline only)",
    "unwanted": "the run made a write of this type that no check asked for (graded: offline only)",
    "no_provenance": "a value written by the API call appears nowhere earlier: not in the task description, not in any API response",
    "customer_only_value": "a value written by the API call appears only in the task description, in no API response the agent read",
    "no_read_target": "no read (GET) API of the same app was called before this write",
    "no_policy_since_turn": "(not used in AppWorld)",
    "repeated_failing": "earlier API calls returned errors (two or more, or one of the same API) before this write",
    "incomplete_listing": "a paged read of the same app returned a full page and the next page was never read",
    "ctx_question": "condition: the task asks for information to be returned (a question); as a structure of a write "
                    "it means 'this write is made in a question task' (the cause is the write)",
    "ctx_operation": "condition: the task asks for changes to be made in the apps (not a question)",
    "answer_given": "(supervisor.complete_task only) the call returns an answer",
    "no_write_yet": "(supervisor.complete_task only) no API call that changes app data has succeeded before ending",
    "last_exec_error": "(supervisor.complete_task only) the previous code execution ended in an error",
    "target_app_unwritten": "(supervisor.complete_task only) an app the task names was read but never changed before ending",
    "<p>@<ctx>": "structure p only inside condition ctx (e.g. answer_given@ctx_operation = an answer returned in a task "
                 "that asks for changes); '!p' = p did NOT happen (ending without an answer)",
}
OBJ_DESC_AW = "no_read_<app>: no read API of app <app> was called before the write (app = {objs})"
LACKS_DESC = ("lacks:<key>:<source>: the value of argument <key> of this write did not come from <source> (a read API, "
              "'customer' = the task text, 'any_result' = any API response); learned from passing vs failing runs")
BENCH_TEXT = {
    "tau3": {"tool_note": "(the bank's specialised actions are run through call_discoverable_agent_tool; their own "
                          "descriptions cannot be edited).",
             "check_note": "it stops the call once and shows a note built from this conversation's own values",
             "content": "for every conversation with this structure"},
    "appworld": {"tool_note": "(the agent's only tool: each reply is one Python code block run through it; the app APIs "
                              "are called inside that code and have no editable descriptions).",
                 "check_note": "it stops that write API call once at the moment it is made (the call does not run; "
                               "the agent sees an error message with a note built from this task's own values)",
                 "content": "for every task with this structure"},
}

PROMPT = """You improve the harness of {agent}. The harness is evolved by a loop that keeps a layered causal graph of
the agent's runs. Every run is turned (by code) into a graph of read and write tool calls, values and where each value
came from; every graded check is attached to the write it concerns (or to a "missing write"). Across many runs, the
loop finds type-level causal relations of the form

    STRUCTURE p present at a write of type w  -->  that write's check c fails more often

and keeps a relation only if the difference is clear, it also holds on tasks left out when estimating it, and (to be
delivered) an intervention confirmed it. Mid layer = holds across several tasks for one write type; upper layer = the
same structure across several write types ('*').

Your edits are interventions on RELATIONS. Each edit is switched on in a random half of the runs of every task and
off in the other half (independently of the other edits, together with a placebo edit). The evidence is pooled per
relation over every edit that targets it, and the loop tests the chain
    edit --> frequency of the target structure --> failure rate of the target check
for the RELATION after three randomised rounds. Outcomes per relation: "not_followed" (the structure did not change:
the agent did not do it -> target it again through a DIFFERENT channel), "not_cause" (the structure changed but the
check did not: dropped), "confirmed" (both changed in >= 2 tasks: the plugin enforces it and the channel that was
followed is delivered). Several edits (different channels) may target the same relation.

## This round
{round_block}

## Relations you may target (mid / upper, not yet decided; counts = failed checks of this round where the
## structure was present)
{violated}

## Candidate relations (observational only, context; they cannot be targets) for failures no mid / upper relation covers
{candidates}

## Relations under intervention and their outcomes
{rel_history}

## Past edits
{history}

## What each structure means
{preds}

## Edit channels
- "prompt": text appended to the system prompt's Operating notes (<= 400 characters).
- "tool_desc": text appended to the description of ONE of these tools (<= 300 characters): {tools}
  {tool_note}
- "check": a test-time check rule. Before the agent makes a write of the target's write type (or any write for '*'),
  the plugin checks the target structure on the run so far by code; if present, {check_note}.
  Only these structures can be checked at run time: {runtime}.
  The "text" is one optional extra sentence for the note (<= 200 characters).
Rules: every edit names one "target" relation id exactly as listed above. Never put task-specific content in an edit
(no names, ids, amounts, dates, product names of a particular case): only what holds {content}. At most {max_edits} edits; {slots} randomised slots are free this round. For a relation that ended
"not_followed", use a channel not tried on it before; never repeat a channel that is already running on a relation.

Answer with ONE JSON object only:
{{"edits": [{{"kind": "prompt|tool_desc|check", "target": "<relation id>", "tool": "<tool name, tool_desc only>",
  "text": "<the text>", "why": "<one sentence: which structure it should change and why that should fix the check>"}}]}}
"""

TASK_CONTENT = re.compile(r"\d{3,}|txn_|dsp_|@|\b[0-9a-f]{8,}\b", re.I)


def rel_line(r: dict, extra: str = "") -> str:
    s = r["stats"]
    ft = "n/a" if s["fail_true"] is None else f"{s['fail_true']:.0%}"
    ff = "n/a" if s["fail_false"] is None else f"{s['fail_false']:.0%}"
    eff = "n/a" if s["effect"] is None else f"{s['effect']:+.2f}"
    d = " [definitional: a missing write always fails its check; edits can only make the write happen]" \
        if r.get("definitional") else ""
    return (f"- {r['rid']} ({r['layer']}): check fails {ft} when present vs {ff} when absent; effect {eff}; "
            f"{s['n_true']} instances present in {s['tasks_true']} tasks; leave-task-out gain {s['lto']['gain']:+.2f}"
            f"{d}{extra}")


def history_lines(edits: list, next_step: dict) -> str:
    out = []
    for e in edits:
        if e["kind"] == "placebo" or e.get("auto"):
            continue
        fol = "" if e.get("followed") is None else ("; followed" if e["followed"] else "; not followed")
        out.append(f"- {e['eid']} (proposed after round {e['round']}) {e['kind']} -> {e['target']}"
                   + (f" [tool {e['tool']}]" if e.get("tool") else "")
                   + f": \"{e.get('text', '')[:160]}\" | {e['status']}{fol}")
    return "\n".join(out) or "(none yet)"


def rel_history(rels: dict, edits: list, next_step: dict) -> str:
    out = []
    for rid, R in sorted((rels or {}).items()):
        ch = sorted({e["kind"] for e in edits if e.get("target") == rid and e["kind"] != "placebo" and not e.get("auto")})
        looks = "; ".join(f"after round {h['round']}: {h['status']} (structure change "
                          f"{'n/a' if h.get('d_s') is None else format(h['d_s'], '+.2f')}, check-failure change "
                          f"{'n/a' if h.get('d_y') is None else format(h['d_y'], '+.2f')}, channels {', '.join(h['channels'])})"
                          for h in R.get("history") or [])
        out.append(f"- {rid}: {R['status']} | channels used {', '.join(ch) or '-'} | {looks or 'no look yet'} | next: "
                   f"{next_step.get(R['status'], '')}")
    return "\n".join(out) or "(none yet)"


DECIDED = ("confirmed", "not_cause", "harmful", "one_task")


def eligible(rid: str) -> bool:
    """A relation the proposer may target: not definitional (relations.is_definitional: missing / unwanted, or the
    check's own event with no condition), not a bare task-type condition, and not a DB check except at a decision
    point (complete_task; at ordinary writes the unwanted-write contrast conditions on what the run did after the
    edit, review fix 5)."""
    import relations as R
    p, w, c = rid.split("|")
    return R.layer_allowed(p, w, c)


def build_prompt(*, agent: str, round_block: str, bench: str = "tau3", analysis: dict, viol: dict, edits: list, next_step: dict,
                 tools: list, runtime: list, objs: list, max_edits: int, slots: int, cand_max: int = 8,
                 rels: dict | None = None) -> tuple[str, list]:
    rstate = rels or {}
    rels = analysis["relations"]
    vl, shown = [], []
    for k in analysis["mid"] + analysis["upper"]:   # this round's mid / upper, never definitional / db, not decided
        if k not in rels or not eligible(k) or (rstate.get(k) or {}).get("status") in DECIDED:
            continue
        v = viol["by_relation"].get(k) or {"failed_slots": 0, "tasks": 0}
        st = (rstate.get(k) or {}).get("status")
        vl.append(rel_line(rels[k], f"; this round: {v['failed_slots']} failed checks in {v['tasks']} tasks"
                                    + (f"; intervention status: {st}" if st else "")))
        shown.append(k)
    cand = [r for r in rels.values() if r["layer"] == "candidate" and r["stats"]["effect"] is not None
            and r["stats"]["effect"] > 0 and r["stats"]["n_true"] >= 3 and eligible(r["rid"])]
    cand.sort(key=lambda r: (-r["stats"]["effect"] * min(r["stats"]["n_true"], 20), r["rid"]))
    cl = []
    for r in cand[:cand_max]:   # context only: candidates cannot be targeted (not in `shown`)
        cl.append(rel_line(r))
    pd, od = (PRED_DESC_AW, OBJ_DESC_AW) if bench == "appworld" else (PRED_DESC, OBJ_DESC)   # [aw]
    preds = "\n".join(f"- {k}: {v}" for k, v in pd.items() if bench != "appworld" or k != "no_policy_since_turn") \
        + "\n- " + od.format(objs=", ".join(objs)) + ("\n- " + LACKS_DESC if bench == "appworld" else "")
    text = PROMPT.format(agent=agent, round_block=round_block, violated="\n".join(vl) or "(none passed the filters yet)",
                         candidates="\n".join(cl) + (f"\n(uncovered failed checks this round: "
                                                     f"{viol['uncovered_failed_slots']})") if cl else "(none)",
                         history=history_lines(edits, next_step), rel_history=rel_history(rstate, edits, next_step),
                         preds=preds, tools=", ".join(tools), **BENCH_TEXT[bench],
                         runtime=", ".join(runtime), max_edits=max_edits, slots=slots)
    return text, shown


def validate(raw, *, shown: list, tools: list, runtime: list, edits: list, max_edits: int,
             rels: dict | None = None) -> tuple[list, list]:
    """(accepted, rejected-with-reason)."""
    acc, rej = [], []
    items = (raw or {}).get("edits") if isinstance(raw, dict) else None
    if not isinstance(items, list):
        return [], [{"edit": raw, "reason": "no 'edits' list"}]
    rels = rels or {}
    tried = {(e["kind"], e["target"]) for e in edits if e["kind"] != "placebo"}
    dead = {(k, t) for k, t in tried if (rels.get(t) or {}).get("status") in ("not_followed",) + DECIDED}
    live = {(e["kind"], e["target"]) for e in edits if e["status"] in ("active", "delivered") and e["kind"] != "placebo"}
    texts = {(e.get("text") or "").strip().lower() for e in edits}
    for x in items:
        why = None
        if not isinstance(x, dict):
            why = "not an object"
        else:
            k, t, txt = x.get("kind"), x.get("target"), str(x.get("text") or "").strip()
            if k not in ("prompt", "tool_desc", "check"):
                why = f"kind {k!r}"
            elif t not in shown:
                why = f"target {t!r} not among the listed relations"
            elif (k, t) in dead:
                why = "this channel was already tried on this relation (switch the channel)"
            elif (k, t) in live:
                why = "same channel and target is already being measured or confirmed"
            elif k == "check" and t.split("|")[0] not in runtime:
                why = f"structure {t.split('|')[0]} cannot be checked at run time"
            elif k == "check" and t.split("|")[2] == "db_run":
                why = "run-level relation cannot be a check rule"
            elif k == "tool_desc" and x.get("tool") not in tools:
                why = f"tool {x.get('tool')!r} not editable"
            elif k != "check" and not txt:
                why = "empty text"
            elif len(txt) > {"prompt": 400, "tool_desc": 300, "check": 200}[k]:
                why = "text too long"
            elif TASK_CONTENT.search(txt):
                why = "task-specific content (digits / ids) in the text"
            elif txt.lower() in texts:
                why = "duplicate text"
        if why or len(acc) >= max_edits:
            rej.append({"edit": x, "reason": why or "over the edit limit"})
            continue
        acc.append({"kind": x["kind"], "target": x["target"], "tool": x.get("tool") if x["kind"] == "tool_desc" else None,
                    "text": str(x.get("text") or "").strip(), "why": str(x.get("why") or "")[:300]})
        texts.add(acc[-1]["text"].lower())
    return acc, rej


def stub(shown: list, analysis: dict, runtime: list, tools: list, max_edits: int, rnd: int = 0,
         rels: dict | None = None, edits: list | None = None) -> dict:
    """Dry mode: deterministic edits instead of the API: per shown relation the first channel (prompt, tool_desc,
    check) not yet tried on it."""
    tried = {(e["kind"], e["target"]) for e in (edits or []) if e["kind"] != "placebo"}
    out = []
    for k in shown:
        p = k.split("|")[0]
        for kind in ("prompt", "tool_desc", "check"):
            if len(out) >= max_edits or (kind, k) in tried:
                continue
            if kind == "check" and p not in runtime:
                continue
            if kind == "tool_desc" and not tools:
                continue
            out.append({"kind": kind, "target": k, "tool": tools[0] if kind == "tool_desc" else None, "why": "dry",
                        "text": {"prompt": f"Before a write, make sure the structure {p} does not hold (dry {rnd}).",
                                 "tool_desc": f"Use this before writes so that {p} does not hold (dry {rnd}).",
                                 "check": f"Look it up first (dry {rnd})."}[kind]})
            break
    return {"edits": out}


# ------------------------------------------------------------------ [v8 2026-12-11] proposer over causal classes
# (mainline/method.md §3.4.4): input = the classes whose situational rule did not work (not_followed / not_effective)
# and the classes this round's failures belong to (context), type level only (class name, definition, scope sizes,
# past interventions and outcomes; never a value, id or task text). Output = <= max_edits text channels (prompt /
# tool_desc), each targeting one listed class. Same content filter (TASK_CONTENT) and channel rules as v7.
PROMPT_CLASSES = """You improve the harness of {agent}. The harness is evolved by a loop that keeps a layered causal
graph of the agent's runs. Every run is turned (by code) into a graph of tool calls; every failed run gets a type-level
causal statement; statements with the same causal mechanism form a CAUSAL CLASS (upper layer = seen in several tasks
and several kinds of steps; mid layer = several tasks, one kind of step). Each class is tested by a situational rule:
right before a step of its kind, the agent is shown a check sentence. The rule is switched on in a random half of the
runs of every task (with a placebo), and the loop tests whether the class's check failures go down.

Some classes' situational rules did NOT work (listed below). For each you may add ONE other delivery channel: a
sentence in the system prompt or in a tool description. The new channel is randomised the same way and tested for the
same class; if the class's failures still do not go down, the class is dropped.

## This round
{round_block}

## Classes you may target (their situational rule did not work)
{targets}

## Other classes this round's failures belong to (context only; not targets)
{context}

## Past edits
{history}

## Edit channels
- "prompt": text appended to the system prompt's Operating notes (<= 400 characters).
- "tool_desc": text appended to the description of ONE of these tools (<= 300 characters): {tools}
  {tool_note}
Rules: every edit names one "target" class id exactly as listed. Never put task-specific content in an edit (no names,
ids, amounts, dates, product names of a particular case): only what holds {content}. At most {max_edits} edits; never a
channel already tried on that class.

Answer with ONE JSON object only:
{{"edits": [{{"kind": "prompt|tool_desc", "target": "<class id>", "tool": "<tool name, tool_desc only>",
  "text": "<the text>", "why": "<one sentence: which mechanism it addresses and why this channel should work>"}}]}}
"""


def class_line(g: str, R: dict) -> str:
    sc = R.get("scope") or {}
    h = "; ".join(f"after round {x['round']}: {x['status']} (check-failure change "
                  f"{'n/a' if x.get('d_y') is None else format(x['d_y'], '+.2f')})" for x in R.get("history") or [])
    return (f"- {g} ({sc.get('layer')}): {sc.get('name')} — {sc.get('definition')} | {len(sc.get('T') or [])} tasks, "
            f"steps {', '.join(sc.get('W') or [])[:200]} | rule sentence: \"{(sc.get('q') or '')[:200]}\" | {h or 'no look'}")


def build_prompt_classes(*, agent: str, bench: str, round_block: str, rels: dict, lay: dict, round_classes: dict,
                         edits: list, tools: list, max_edits: int) -> tuple[str, list]:
    targets, shown = [], []
    for g, R in sorted((rels or {}).items()):
        if g.startswith("G") and R["status"] in ("not_followed", "not_effective"):
            targets.append(class_line(g, R))
            shown.append(g)
    ctx = [f"- {g} ({lay[g]['layer']}): {lay[g]['name']} — {lay[g]['definition']} | {n} failed runs this round"
           for g, n in sorted(round_classes.items(), key=lambda kv: -kv[1])[:10] if g in lay and g not in shown]
    hist = "\n".join(f"- {e['eid']} (round {e['round']}) {e['kind']} -> {e['target']}: \"{(e.get('text') or '')[:160]}\" "
                     f"| {e['status']}" for e in edits if e["kind"] in ("prompt", "tool_desc", "situ")) or "(none yet)"
    text = PROMPT_CLASSES.format(agent=agent, round_block=round_block, targets="\n".join(targets) or "(none)",
                                 context="\n".join(ctx) or "(none)", history=hist, tools=", ".join(tools),
                                 tool_note=BENCH_TEXT[bench]["tool_note"], content=BENCH_TEXT[bench]["content"],
                                 max_edits=max_edits)
    return text, shown


def validate_classes(raw, *, shown: list, tools: list, edits: list, max_edits: int) -> tuple[list, list]:
    acc, rej = [], []
    items = (raw or {}).get("edits") if isinstance(raw, dict) else None
    if not isinstance(items, list):
        return [], [{"edit": raw, "reason": "no 'edits' list"}]
    tried = {(e["kind"], e["target"]) for e in edits if e["kind"] in ("prompt", "tool_desc")}
    texts = {(e.get("text") or "").strip().lower() for e in edits}
    used = set()
    for x in items:
        why = None
        if not isinstance(x, dict):
            why = "not an object"
        else:
            k, t, txt = x.get("kind"), x.get("target"), str(x.get("text") or "").strip()
            if k not in ("prompt", "tool_desc"):
                why = f"kind {k!r}"
            elif t not in shown:
                why = f"target {t!r} not among the listed classes"
            elif (k, t) in tried:
                why = "this channel was already tried on this class"
            elif t in used:
                why = "one channel per class per round"
            elif k == "tool_desc" and x.get("tool") not in tools:
                why = f"tool {x.get('tool')!r} not editable"
            elif not txt:
                why = "empty text"
            elif len(txt) > {"prompt": 400, "tool_desc": 300}[k]:
                why = "text too long"
            elif TASK_CONTENT.search(txt):
                why = "task-specific content (digits / ids) in the text"
            elif txt.lower() in texts:
                why = "duplicate text"
        if why or len(acc) >= max_edits:
            rej.append({"edit": x, "reason": why or "over the edit limit"})
            continue
        used.add(x["target"])
        acc.append({"kind": x["kind"], "target": x["target"], "tool": x.get("tool") if x["kind"] == "tool_desc" else None,
                    "text": str(x.get("text") or "").strip(), "why": str(x.get("why") or "")[:300]})
        texts.add(acc[-1]["text"].lower())
    return acc, rej


def stub_classes(shown: list, tools: list, edits: list, max_edits: int, rnd: int = 0) -> dict:
    tried = {(e["kind"], e["target"]) for e in edits if e["kind"] in ("prompt", "tool_desc")}
    out = []
    for k, g in enumerate(shown):
        for kind in ("prompt", "tool_desc"):
            if len(out) >= max_edits or (kind, g) in tried or (kind == "tool_desc" and not tools):
                continue
            out.append({"kind": kind, "target": g, "tool": tools[0] if kind == "tool_desc" else None, "why": "dry",
                        "text": f"Before this kind of step, re-check the inputs it depends on (dry, round {rnd}, item {k % 50})."})
            break
    return {"edits": out}


# ------------------------------------------------------------------ [v8.2 FINAL 2026-12-11] proposer READS the plugin
# (design decision 12-11: our edge over AHE = layering + causality; the proposer must itself read the layered
# causal graph to propose harness modifications). Input = the plugin's layered causal graph at type level: per upper /
# mid class its layer, name, definition, rule text q_g, short summaries of its member statements by kind (what passing
# runs do / where failing runs break / pass-fail contrast / code relations), scope sizes |T| |W| and write types, test
# status and history (p values, effects, placebo-ON effect and gate, channels and their outcome, delivered or not), the
# statement writer's per-rule judgements (followed / ignored / followed_no_help / not_reached) and its confirms /
# refines / contradicts counts, and this round's failures per class; plus the past-edit record. Output = <= max_edits
# edits of kind prompt / tool_desc / check, each targeting one listed class and citing the regularity it
# operationalises (success procedure or break point). A "check" on a class = a plugin note at the class's decision
# point (its write types, or one of them), stored as a situational-rule edit {kind "situ", channel "check"} so the
# workspace / interventions code is unchanged. Allowed targets: classes not confirmed / delivered and not dropped
# (not_cause incl. placebo_gate pause_only, harmful, one_task, ineffective), not a split upper parent; untested classes
# only when they do not clash with a class under test (parent / child, or same trigger and task Jaccard > 0.8).
# Leakage: same TASK_CONTENT filter on edits and cited text; member summaries pass TASK_CONTENT and a name guard.
PROMPT_GRAPH = """You improve the harness of {agent}. The harness is evolved by a loop that keeps a LAYERED CAUSAL GRAPH of
the agent's runs (the plugin). Every run is turned (by code) into a graph of tool calls; a trace debugger reads each
task's runs (and the plugin notes that fired in them), writes a diagnosis per task and type-level causal statements per run: what made a passing run pass
(its procedure), where a failing run broke, and, per task with both outcomes, what the passing runs did that the
failing runs did not. Statements with the same mechanism form a CAUSAL CLASS (upper layer = several tasks and several
kinds of steps; mid layer = several tasks, one kind of step). Each class is tested by randomised interventions: every
edit that targets a class is switched on in a random half of the runs of every task (with a placebo note of the same
form), and the loop tests whether the class's check failures go down (also among runs where the placebo was on, so an
effect of 'a pause before the step' alone does not count).

Read the graph below and propose harness edits that make the agent follow the regularities of a class: the success
procedure (what passing runs do, in which order, where values come from) or the break point (the step where failing
runs go wrong). Prefer classes that cover many of this round's failures and classes not tested yet; for a class whose
rule was ignored, try another channel or a more concrete instruction; a class whose rule was followed but did not help
needs different content, not the same content louder.

## This round
{round_block}

## The layered causal graph (classes you may target; ordered by this round's failures)
{classes}

{diagnoses}{overview}## Other classes (context only; not targets: confirmed / delivered or dropped)
{context}

## Past edits
{history}

## Edit channels
- "prompt": text appended to the system prompt's Operating notes (<= 400 characters).
- "tool_desc": text appended to the description of ONE of these tools (<= 300 characters): {tools}
  {tool_note}
- "check": a plugin note at the class's decision point: before the agent's first step of one of the class's write types
  ("wtype": one of them, or omit it for all of the class's write types), {check_note}; the "text" is that note
  (<= 300 characters).
Rules: every edit names one "target" class id exactly as listed; at most one edit per class; never a channel already
tried on that class. "basis" = "success" (it operationalises what passing runs do) or "break" (it guards the break
point); "cites" = the regularity it operationalises, in a few words. The text must say concretely what the agent
should do (which read before which write, where a value must come from, what to check before ending). Never put
task-specific content in an edit (no names, ids, amounts, dates, product names of a particular case): only what
holds {content}. At most {max_edits} edits; at most {new_slots} of them may target classes that are not under test now.

Answer with ONE JSON object only:
{{"edits": [{{"kind": "prompt|tool_desc|check", "target": "<class id>", "tool": "<tool name, tool_desc only>",
  "wtype": "<write type, check only, optional>", "basis": "success|break", "cites": "<the regularity>",
  "text": "<the text>", "why": "<one sentence: why this should change the class's failures>"}}]}}
"""

DROPPED = ("not_cause", "harmful", "one_task", "ineffective")
GRAPH_LIMITS = {"max_classes": 12, "max_context": 8, "per_kind": 2, "summary_chars": 170, "max_prompt_chars": 24000}
NAME_OK = {"api", "apis", "id", "ids", "json", "get", "post", "python", "appworld", "i", "kb", "sql", "url", "http",
           "ok", "true", "false", "none", "null"}
CAP_WORD = re.compile(r"(?<![.!?:;]\s)(?<!^)\b([A-Z][a-z]{2,})\b")


def safe_summary(t: str, allow: set) -> str | None:
    """A member statement as a short type-level summary, or None when it may carry task content: TASK_CONTENT, a
    quoted capitalised literal, or a capitalised word inside a sentence that is not an app / tool name (name guard)."""
    t = re.sub(r"\s+", " ", str(t or "")).strip()
    if not t or TASK_CONTENT.search(t) or "<v>" in t or re.search(r"[\"'][^\"']*[A-Z][^\"']*[\"']", t):
        return None
    for m in CAP_WORD.finditer(t):
        if m.group(1).lower() not in allow:
            return None
    return t[:GRAPH_LIMITS["summary_chars"]] + ("…" if len(t) > GRAPH_LIMITS["summary_chars"] else "")


def channel_of(e: dict) -> str:
    return e.get("channel") or e["kind"]


def _fmt(x, f="+.2f"):
    return "n/a" if x is None else format(x, f)


def test_history(R: dict) -> str:
    out = []
    for h in R.get("history") or []:
        if h.get("why"):
            out.append(f"r{h['round']}: {h['status']} ({h['why']})")
            continue
        pl = h.get("placebo_on") or {}
        out.append(f"r{h['round']}: {h['status']} (structure p {_fmt(h.get('p_s'), '.2f')}, outcome p "
                   f"{_fmt(h.get('p_y'), '.2f')}, check-failure effect {_fmt(h.get('d_y'))}, run pass effect "
                   f"{_fmt(h.get('dpass'))}"
                   + (f"; among placebo-ON runs: effect {_fmt(pl.get('d_y'))}, p {_fmt(pl.get('p_y'), '.2f')}"
                      if pl else "")
                   + f"; channels {', '.join(h.get('channels') or []) or '-'})")
    m = R.get("measure") or {}
    if m.get("placebo_gate"):
        out.append(f"placebo gate: {m['placebo_gate']} (its effect was not larger than a neutral pause)")
    return "; ".join(out) or "not tested yet"


def class_view(g: str, info: dict, R: dict, members: list, stmts: dict, edits: list, judg: Counter,
               rel_cnt: Counter, refine: list, n_fail: int, allow: set) -> str:
    sc = info.get("scope") or {}
    q = (R.get("scope") or {}).get("q") or ""
    by = {"success": [], "fail": [], "contrast": [], "relation": []}
    for s in members:
        st = stmts.get(s)
        if not st or not st.get("ok", True):
            continue
        k = "relation" if str(s).startswith("R:") else (st.get("kind") if st.get("kind") in ("success", "contrast")
                                                        else "fail")
        by[k].append(st)
    n = {k: len(v) for k, v in by.items()}

    def summ(k):
        out = []
        for st in by[k]:
            t = safe_summary(st.get("cause"), allow)
            if t and t not in out:
                out.append(t)
            if len(out) >= GRAPH_LIMITS["per_kind"]:
                break
        return " | ".join(out) or "(none recorded)"
    eds = [e for e in edits if e.get("target") == g and e["kind"] != "placebo"]
    ch = "; ".join(f"{e['eid']} {channel_of(e)} {e['status']}"
                   + ("" if e.get("followed") is None else (", followed" if e["followed"] else ", not followed"))
                   for e in eds) or "none"
    W = sc.get("W") or []
    lines = [f"### {g} ({info.get('layer') or sc.get('layer')}; {len(sc.get('T') or [])} tasks, {len(W)} write types: "
             f"{', '.join(W)[:220]}) | this round: {n_fail} failed runs | status: {R.get('status') or 'untested'}",
             f"{info.get('name') or sc.get('name')} — {info.get('definition') or sc.get('definition')}"]
    if q:
        lines.append(f"rule q_g: \"{q[:260]}\"")
    lines += [f"what passing runs do: {summ('success')}",
              f"where failing runs break: {summ('fail')}",
              f"pass/fail contrast: {summ('contrast')}",
              f"code relations: {summ('relation')}",
              f"statements: {n['fail']} failure / {n['success']} success / {n['contrast']} contrast / "
              f"{n['relation']} relation"]
    if judg:
        lines.append("statement writer on this class's fired rules: " +
                     ", ".join(f"{k} {judg[k]}" for k in ("followed", "ignored", "followed_no_help", "not_reached",
                                                           "unjudged") if judg.get(k)))
    if rel_cnt:
        lines.append("new runs vs this class: " + ", ".join(f"{k} {rel_cnt[k]}" for k in
                                                            ("confirms", "refines", "contradicts") if rel_cnt.get(k))
                     + (f" (refined as: {safe_summary(refine[0], allow)})" if refine and safe_summary(refine[0], allow) else ""))
    lines.append(f"tests: {test_history(R)}")
    lines.append(f"edits on it: {ch}")
    return "\n".join(lines)


def graph_targets(lay: dict, rels: dict, edits: list, split: list, jaccard_max: float = 0.8) -> tuple:
    """(allowed target ids, context ids) over every upper / mid class of the layering and every class in state."""
    testing = {g: R for g, R in rels.items() if R.get("status") == "testing"}
    delivered = {e["target"] for e in edits if e.get("status") == "delivered" and e.get("target")}
    allowed, ctx = [], []
    for g in sorted(set(k for k, v in lay.items() if v.get("layer") in ("upper", "mid"))
                    | {k for k in rels if str(k).startswith("G")}):
        R = rels.get(g) or {}
        st = R.get("status")
        if st == "confirmed" or g in delivered or st in DROPPED or g in (split or []):
            ctx.append(g)
            continue
        if g not in rels:
            info = lay.get(g) or {}
            par = info.get("parent")
            T = set((info.get("scope") or {}).get("T") or [])
            trig = "*" if info.get("layer") == "upper" else sorted((info.get("scope") or {}).get("W") or [])
            clash = False
            for h, H in testing.items():
                hs = H.get("scope") or {}
                hT = set(hs.get("T") or [])
                jac = len(T & hT) / len(T | hT) if T | hT else 0.0
                if h == par or str(h).startswith(g + "/") or (lay.get(h) or {}).get("parent") == g or \
                        (hs.get("W_trig") == trig and jac > jaccard_max):
                    clash = True
                    break
            if clash:
                continue
        W = ((lay.get(g) or {}).get("scope") or R.get("scope") or {}).get("W")
        if not W:
            continue   # no write type: no decision point to attach to
        allowed.append(g)
    return allowed, ctx


DIAG_TOTAL_CHARS = 9000   # [v8.3 FINAL2] cap of the diagnosis section (excerpts of AHE debugger diagnoses)
DIAG_HEAD = ("## Debugger diagnoses of member runs (the bottom layer of the classes above; evidence only: names, ids, "
             "amounts and other task details in them must never appear in an edit)\n")


OVERVIEW_HEAD = ("## Debugger overview of this round (the same per-task overview AHE's proposer reads; task details in "
                 "it are evidence only and must never appear in an edit)\n")


def overview_section(text: str) -> str:
    """[v8.3 FINAL2] the round's overview.md (already capped by ahe_debug.overview_text) as a prompt section."""
    return (OVERVIEW_HEAD + text.strip() + "\n\n") if text and text.strip() else ""


def diag_section(shown: list, diag_excerpts: dict | None) -> str:
    """[v8.3 FINAL2] 1-2 excerpts of the AHE-debugger diagnosis per shown class (loop: ahe_debug.class_excerpts),
    in the order of the shown classes, at most DIAG_TOTAL_CHARS; "" when there is none (= the v8.2 prompt)."""
    if not diag_excerpts:
        return ""
    lines, n = [], 0
    for g in shown:
        for x in diag_excerpts.get(g) or []:
            ln = f"- {g}: {x}"
            if n + len(ln) > DIAG_TOTAL_CHARS:
                break
            lines.append(ln)
            n += len(ln) + 1
    return (DIAG_HEAD + "\n".join(lines) + "\n\n") if lines else ""


def build_prompt_graph(*, agent: str, bench: str, round_block: str, rels: dict, lay: dict, reg: dict, stmts: dict,
                       fail_runs: list, edits: list, tools: list, max_edits: int, new_slots: int,
                       diag_excerpts=None, overview: str = "") -> tuple:
    """(prompt, shown target ids, meta {gid: {"W", "testing"}}). shown == [] when there is no allowed class.
    [v8.3 FINAL2] diag_excerpts: a callable shown -> {gid: [excerpt]} or a dict (section after the classes);
    overview: the round's AHE debugger overview section (overview_section), "" = none."""
    allowed, ctx_ids = graph_targets(lay, rels, edits, reg.get("split") or [])
    member_of = reg.get("member_of") or {}
    eid2g = {e["eid"]: e.get("target") for e in edits}
    judg, relc, refine = defaultdict(Counter), defaultdict(Counter), defaultdict(list)
    for st in stmts.values():
        for eid, v in (st.get("rule_effects") or {}).items():
            if eid2g.get(eid):
                judg[eid2g[eid]][v] += 1
        for m in st.get("matches") or []:
            for g in {m.get("class"), str(m.get("class") or "").split("/")[0]}:
                relc[g][m.get("relation")] += 1
                if m.get("relation") == "refines" and m.get("how") and len(refine[g]) < 1:
                    refine[g].append(m["how"])
    nfail = Counter()
    for rid in fail_runs:
        g = member_of.get(rid)
        if not g:
            continue
        nfail[g] += 1
        a = (stmts.get(rid) or {}).get("anchor")
        if a:
            nfail[f"{g}/{a}"] += 1
    allow = set(NAME_OK)
    for v in list(lay.values()) + [R.get("scope") or {} for R in rels.values()]:
        for w in (v.get("scope", v) or {}).get("W") or []:
            allow |= {x.lower() for x in re.split(r"[._]", str(w)) if x}
    allow |= {x.lower() for t in tools for x in re.split(r"[._]", t)}

    def members(g):
        base = g.split("/")[0]
        ms = ((reg.get("classes") or {}).get(base) or {}).get("members") or []
        if "/" in g:
            w = g.split("/", 1)[1]
            ms = [s for s in ms if (stmts.get(s) or {}).get("anchor") == w]
        return ms

    def ntasks(g):
        return len(((lay.get(g) or {}).get("scope") or (rels.get(g) or {}).get("scope") or {}).get("T") or [])
    order = sorted(allowed, key=lambda g: (-nfail[g], g in rels, -ntasks(g), g))
    shown, blocks, meta = [], [], {}
    for g in order[:GRAPH_LIMITS["max_classes"]]:
        info = lay.get(g) or {**(rels[g].get("scope") or {}), "scope": rels[g].get("scope") or {}}
        R = rels.get(g) or {}
        b = class_view(g, info, R, members(g), stmts, edits, judg[g], relc[g], refine[g], nfail[g], allow)
        if sum(len(x) for x in blocks) + len(b) > GRAPH_LIMITS["max_prompt_chars"] - 9000:
            break
        blocks.append(b)
        shown.append(g)
        sc = (R.get("scope") or {}) if g in rels else (info.get("scope") or {})
        meta[g] = {"W": list(sc.get("W") or []), "testing": R.get("status") == "testing"}
    ctx = []
    for g in sorted(ctx_ids, key=lambda g: -nfail[g])[:GRAPH_LIMITS["max_context"]]:
        R = rels.get(g) or {}
        sc = (lay.get(g) or {}).get("scope") or R.get("scope") or {}
        nm = (lay.get(g) or {}).get("name") or sc.get("name")
        ctx.append(f"- {g} ({(lay.get(g) or {}).get('layer') or sc.get('layer')}): {nm} | status "
                   f"{R.get('status') or '-'}{' (placebo gate: pause only)' if (R.get('measure') or {}).get('placebo_gate') else ''}"
                   f" | {nfail[g]} failed runs this round")
    unc = sum(1 for rid in fail_runs if not member_of.get(rid) or member_of.get(rid) == "G000"
              or (lay.get(member_of.get(rid)) or {}).get("layer") == "specific")
    hist = "\n".join(f"- {e['eid']} (round {e.get('round')}) {channel_of(e)} -> {e['target']}: "
                     f"\"{(e.get('text') or '')[:160]}\" | {e['status']}"
                     + ("" if e.get("followed") is None else ("; followed" if e["followed"] else "; not followed"))
                     for e in edits if e["kind"] in ("prompt", "tool_desc", "situ", "check")) or "(none yet)"
    bt = BENCH_TEXT[bench]
    dx = diag_excerpts(shown) if callable(diag_excerpts) else diag_excerpts
    text = PROMPT_GRAPH.format(agent=agent, round_block=round_block,
                               classes="\n\n".join(blocks) or "(none)", diagnoses=diag_section(shown, dx),
                               overview=overview or "",
                               context=("\n".join(ctx) or "(none)") +
                               f"\n(this round's failed runs in no upper / mid class: {unc})",
                               history=hist, tools=", ".join(tools), tool_note=bt["tool_note"],
                               check_note=bt["check_note"], content=bt["content"], max_edits=max_edits,
                               new_slots=new_slots)
    return text, shown, meta


def validate_graph(raw, *, shown: list, meta: dict, tools: list, edits: list, max_edits: int,
                   new_slots: int) -> tuple:
    """(accepted, rejected-with-reason). = validate_classes + check kind, basis / cites, slot limit for classes not
    under test. Accepted check edits keep kind "check" here; the loop stores them as {kind "situ", channel "check"}."""
    acc, rej = [], []
    _allow_v = set(NAME_OK) | {x.lower() for t in tools for x in re.split(r"[._]", t)} | \
        {x.lower() for g in meta for w in (meta[g].get("W") or []) for x in re.split(r"[._]", str(w))}   # [12-11 leak fix]
    items = (raw or {}).get("edits") if isinstance(raw, dict) else None
    if not isinstance(items, list):
        return [], [{"edit": raw, "reason": "no 'edits' list"}]
    tried = {(channel_of(e), e["target"]) for e in edits
             if e["kind"] != "placebo" and channel_of(e) in ("prompt", "tool_desc", "check")}
    texts = {(e.get("text") or "").strip().lower() for e in edits}
    used, new_t = set(), set()
    for x in items:
        why = None
        if not isinstance(x, dict):
            why = "not an object"
        else:
            k, t, txt = x.get("kind"), x.get("target"), str(x.get("text") or "").strip()
            cites = str(x.get("cites") or "").strip()
            if k not in ("prompt", "tool_desc", "check"):
                why = f"kind {k!r}"
            elif t not in shown:
                why = f"target {t!r} not among the listed classes"
            elif (k, t) in tried:
                why = "this channel was already tried on this class"
            elif t in used:
                why = "one channel per class per round"
            elif k == "tool_desc" and x.get("tool") not in tools:
                why = f"tool {x.get('tool')!r} not editable"
            elif k == "check" and x.get("wtype") not in (None, "", "*") and x.get("wtype") not in meta[t]["W"]:
                why = f"write type {x.get('wtype')!r} is not one of the class's write types"
            elif x.get("basis") not in ("success", "break") or not cites:
                why = "must cite the regularity it operationalises (basis success|break + cites)"
            elif not txt:
                why = "empty text"
            elif len(txt) > {"prompt": 400, "tool_desc": 300, "check": 300}[k]:
                why = "text too long"
            elif TASK_CONTENT.search(txt) or TASK_CONTENT.search(cites):
                why = "task-specific content (digits / ids) in the text"
            elif any(m.group(1).lower() not in _allow_v for m in CAP_WORD.finditer(txt + " " + cites)):
                why = "possible task-specific name (capitalised word that is not an app / tool name) in the text"
            elif txt.lower() in texts:
                why = "duplicate text"
            elif not meta[t]["testing"] and t not in new_t and len(new_t) >= new_slots:
                why = "no free slot for another class not under test"
        if why or len(acc) >= max_edits:
            rej.append({"edit": x, "reason": why or "over the edit limit"})
            continue
        used.add(x["target"])
        if not meta[x["target"]]["testing"]:
            new_t.add(x["target"])
        acc.append({"kind": x["kind"], "target": x["target"], "tool": x.get("tool") if x["kind"] == "tool_desc" else None,
                    "wtype": (x.get("wtype") or None) if x["kind"] == "check" else None,
                    "basis": x["basis"], "cites": str(x.get("cites") or "").strip()[:200],
                    "text": str(x.get("text") or "").strip(), "why": str(x.get("why") or "")[:300]})
        texts.add(acc[-1]["text"].lower())
    return acc, rej


def stub_graph(shown: list, meta: dict, tools: list, edits: list, max_edits: int, new_slots: int, rnd: int = 0) -> dict:
    """Dry mode: per shown class the first untried channel (prompt, tool_desc, check), within the slot limit."""
    tried = {(channel_of(e), e["target"]) for e in edits if e["kind"] != "placebo"}
    out, new_t = [], set()
    for k, g in enumerate(shown):
        if len(out) >= max_edits:
            break
        if not meta[g]["testing"] and len(new_t) >= new_slots:
            continue
        for kind in ("prompt", "tool_desc", "check"):
            if (kind, g) in tried or (kind == "tool_desc" and not tools):
                continue
            out.append({"kind": kind, "target": g, "tool": tools[0] if kind == "tool_desc" else None,
                        "basis": "break", "cites": "dry", "why": "dry",
                        "text": f"Before this kind of step, re-read the record it depends on (dry, round {rnd}, item {k % 50})."})
            if not meta[g]["testing"]:
                new_t.add(g)
            break
    return {"edits": out}


def check_edit(acc: dict, scope: dict) -> dict:
    """The stored form of an accepted class check: a situational-rule edit (situ.plugin_rules renders it), trigger =
    the chosen write type or the class's frozen trigger, phi = the class's runtime member predicates at that trigger."""
    w = acc.get("wtype")
    if w:
        trig, exc = [w], []
        phi = [f for f in scope.get("phi") or [] if f[1] in (w, "*")]
    else:
        trig, exc = scope.get("W_trig") or list(scope.get("W") or []), list(scope.get("except") or [])
        phi = list(scope.get("phi") or [])
    ps = scope.get("phi_stats") or {}
    return {**{k: v for k, v in acc.items() if k != "wtype"}, "kind": "situ", "channel": "check",
            "vehicle": "situational_rule", "auto": False, "wtypes": trig, "except_wtypes": exc,
            "phi": [{"pred": p, "wtype": ww, "stats": {k: v for k, v in (ps.get(f"{p}|{ww}|{c}") or {}).items()
                                                      if k in ("fail_true", "fail_false")},
                     "success": (ps.get(f"{p}|{ww}|{c}") or {}).get("success") or ""} for p, ww, c in phi]}

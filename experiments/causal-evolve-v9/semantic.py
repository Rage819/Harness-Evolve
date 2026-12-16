"""[v8 2026-12-11] Causal statements and causal classes (mainline/method.md §3.3.3 / §3.3.4; README.md "v8").
[v8.2 FINAL 2026-12-11 18:30, semantic.py.final, for FRESH runs only (12-11)] the debugger (the
statement writer) READS THE PLUGIN. Changes against semantic.py.next (marked [v8.2]):
  - every failure / success statement prompt also gets (a) the current layered causal graph, top-down (upper classes,
    then mid; id, name, definition, rule text q_g, status; <= GRAPH_MAX_CLASSES classes, <= GRAPH_MAX_CHARS characters,
    ordered by layer then number of tasks) and (b) the run's plugin fire log (per fire: rule id, its class, ON in this
    run, write type, the shown text, and what the agent did around its next executed call of that write type, type
    level; <= FIRE_MAX fires). The writer first says which listed classes the run's causal chain matches, layer by
    layer, and whether it confirms / refines / contradicts each, or is new; and for every fired rule whether it was
    followed / ignored / followed_no_help. Structured fields on the statement: "matches" [{class, layer, relation,
    how}], "new" bool, "rule_effects" {eid: followed | ignored | followed_no_help | not_reached | unjudged}
    (not_reached = a plugin-rule edit ON in this run that never fired; set by code), "graph_sha". With no class and
    no fire the prompts are exactly the v8.1 ones (old behaviour, same cache ids).
  - contrast statements get the graph and each run's fires (matches / new only).
  - cache: Haiku call ids carry a hash of the graph excerpt + fire log, so a changed graph never reuses an old answer;
    API failures are never cached (unchanged).
  - grouping: a new statement whose matches name an existing class with confirms / refines (and no contradicts) is
    routed to that class by code (the last = most specific listed match; split children "G/w" -> their class G);
    only new / contradicting / unmatched statements go through the semantic grouping call. Fresh runs only: no
    v81_regrouped full-regroup path (a fresh run's first grouping already sees every statement).
  - review fix (a): success / contrast step writes exclude SPECIAL (end / hand-off steps) from W(g).
[v8.1 DRAFT 2026-12-11 17:30, .next candidate, NOT in use until swapped in] statements from BOTH passing and failing
runs (12-11): v8 layering = code-built run graphs + semantic extraction of shared causal regularities from
passing AND failing runs. Changes against semantic.py (marked [v8.1]):
  - success statements: one per PASSING graded run, at most SUCC_PER_TASK per task (earliest round / run id first;
    stage "succ", no thinking): what caused the success (which reads gave which values to which writes, in what
    order) + structured steps [{write, sources{arg: read type | customer}}] (write types checked against the run's own
    writes). Prompt = sims/success_procedure_1211/sem.py P_SUCC (validated 12-11), run description from the record's
    events + typed argument sources (slot arg_src, else value provenance), no values;
  - contrast statements: one per task with >= 1 passing and >= 1 failing graded run ("C:<task>", stage "contrast"):
    what the passing runs did that the failing ones did not (<= 3 + 3 earliest runs), = sem.py P_CONTRAST;
  - failure statements: unchanged (P_STATEMENT, cached in the same statements.json);
  - grouping: ONE full regroup of all statements (failure + success + contrast + code relations) the first time this
    module runs on a run dir (reg["v81_regrouped"]), with the sem.py P_GROUP prompt (statement kinds tagged); a new
    class keeps the id of the old class whose members it mostly holds (Jaccard over the old class's members >=
    KEEP_ID_JACCARD, greedy, best first), else a fresh id above every id ever used (old ids of classes under test are
    never reused for other content; tested classes keep their frozen scope in state.json anyway). After that,
    incremental as before (new statements into existing or new classes);
  - scope: T = tasks of all members; W = failure anchors + the write types of success / contrast steps; W_out = W;
    layer rule unchanged (upper |T| >= 3 and |W| >= 2; mid |T| >= 2);
  - rule text q_g (stage "qtext"): states the shared regularity (what passing runs do) plus where it breaks (from the
    failure / contrast members), type level; the plugin instantiates it with the run's own write and its argument
    lineage (middleware .next, situ.py.next "inst").
Original header:
Statements (§3.3.3): for every FAILED graded run, one Haiku call (stage "statements", no thinking) reads the run's
code-extracted node sequence (kind, tool type, error flag; no argument values) and its failed checks (check type, write
type, missing / unwanted / content, the grader's check text with long digit runs masked) and writes ONE type-level
cause anchored to a decision point (one of the run's failed write types or an end / hand-off step present in the run).
Cached per run_id (out/semantic/statements.json). Structural relations that pass the observational filter (relations
mid) are added as statements "R:<rid>" with a fixed one-line description (no LLM).
Grouping (§3.3.4): per round, one Haiku call per batch of <= GROUP_BATCH new statements (stage "group") assigns each
new statement to an existing class or a new one (name + one-line definition). Existing classes keep name and
definition; every statement belongs to exactly one class (invalid / missing answers -> G000 "unassigned", never a
class). Everything is logged (out/semantic/classes.json + calls/).
Scope and layer: T(g) = tasks of the members, W(g) = their anchors (end / hand-off are special write types);
upper |T| >= 3 and |W| >= 2; mid |T| >= 2 (and not upper); specific otherwise (logged only).
Check sentence q_g (§3.4.1): one Haiku call per class when it is first scheduled (stage "qtext"), filtered by the same
task-content regex as the proposer; frozen in the class.
Dry mode: deterministic stubs (no API): statement = anchor + failure detail; class key = (detail, anchor app).
"""
from __future__ import annotations

import hashlib
import json
import re
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor

from haiku import jl, wj

SPECIAL = {"supervisor.complete_task", "transfer_to_human_agents", "finish"}   # end / hand-off steps (all benches)
GROUP_BATCH = 150
UNASSIGNED = "G000"
TASK_CONTENT = re.compile(r"\d{3,}|txn_|dsp_|@|\b[0-9a-f]{8,}\b", re.I)   # = proposer.TASK_CONTENT
LAYER = {"upper_tasks": 3, "upper_wtypes": 2, "mid_tasks": 2}
SUCC_PER_TASK = 3        # [v8.1] success statements per task (earliest graded passing runs)
CONTRAST_RUNS = 3        # [v8.1] passing / failing runs shown per contrast statement (earliest)
KEEP_ID_JACCARD = 0.5    # [v8.1] a regrouped class keeps an old id when it holds most of that class's members
GRAPH_MAX_CLASSES = 12   # [v8.2] classes shown to the statement writer (upper first, then mid; by number of tasks)
GRAPH_MAX_CHARS = 2600   # [v8.2] graph excerpt cap
FIRE_MAX = 4             # [v8.2] fires shown per run
FIRE_TEXT = 160          # [v8.2] characters of a fired rule's text
EFFECTS = ("followed", "ignored", "followed_no_help")
RELATIONS = ("confirms", "refines", "contradicts")

P_STATEMENT = """You analyse one FAILED run of {agent}.
Below are the code-extracted steps of the run (no argument values) and the grader checks that failed.
{desc}

Write the most likely cause at the level of a reusable type, e.g. "wrote X without first reading the record it depends
on", "ended the task before completing all required writes", "made an extra write the user did not ask for". No
task-specific values, identifiers or names of people.
"anchor" = the decision point where the agent should have acted differently: one of {anchors}.
Return JSON only: {{"cause": "<one sentence>", "kind": "omission|wrong_action|extra_action|premature_end|error_loop|other", "anchor": "<one of the listed decision points>"}}"""

P_GROUP = """Below are type-level causal statements about runs of {agent}, one per line:
[success] = what made a successful run succeed (its procedure); [fail] = what made a failed run fail; [contrast] = what
the passing runs of a task did that its failing runs did not; [relation] = a statistical relation found by code.
Group them by the SAME underlying causal mechanism (semantic similarity of the mechanism, not of the tool or app
names): e.g. "looked up the recipient among the contacts before paying" and "searched the library for the song before
adding it to the playlist" share the mechanism "the key argument of a write was taken from a lookup of the target
record"; a failure "paid without looking up the recipient" and a contrast "passing runs looked the recipient up first"
belong to that same mechanism.

Existing classes (keep them; put a statement into one of them when it has the same mechanism):
{existing}

New statements (id: statement):
{lines}

Assign EVERY new statement id to exactly one class: an existing class id, or a new class you define ("new1", "new2",
...; give it a short name and a one-sentence definition of the mechanism, type level, no task-specific values).
Return JSON only: {{"assign": {{"<statement id>": "<class id or newK>", ...}}, "new": {{"newK": {{"name": "...", "definition": "..."}}, ...}}}}"""

# [v8.1] = sims/success_procedure_1211/sem.py P_SUCC / P_CONTRAST (validated 12-11), unchanged wording
P_SUCC = """You analyse one SUCCESSFUL run of {agent}.
Task given to the agent (digits masked):
{task}

Below are the code-extracted steps of the run (no argument values; for each write, where each argument value came
from: "customer" = the task / customer text, otherwise the earlier read whose result contained the value).
{desc}

Write the procedure that caused the success at the level of a reusable type: which reads produced which values, which
writes used them, in what order (e.g. "looked up the recipient among the contacts, then paid them the amount stated in
the task"). No task-specific values, identifiers or names of people.
Return JSON only: {{"cause": "<one or two sentences>", "steps": [{{"write": "<a write type of this run>", "sources": {{"<argument>": "<read type or customer>"}}}}]}}"""

P_CONTRAST = """You compare runs of {agent} on the SAME task: some passed, some failed.
Task given to the agent (digits masked):
{task}

Code-extracted steps of each run (no argument values; for each write, where each argument value came from:
"customer" = the task / customer text, otherwise the earlier read whose result contained the value).
{runs}

Write what the PASSING runs did that the FAILING runs did not do (or did differently), at the level of a reusable type
(which reads, which values, which writes, which order). No task-specific values, identifiers or names of people.
Return JSON only: {{"cause": "<one or two sentences>", "steps": [{{"write": "<write type the passing runs did right>", "sources": {{"<argument>": "<read type or customer>"}}}}]}}"""

# [v8.2] appended to P_STATEMENT / P_SUCC when the graph or the fire log is non-empty
P_PLUGIN = """
Current layered causal graph of this agent (top-down; upper = the same mechanism in several tasks and several kinds of
steps, mid = several tasks, one kind of step; "rule" = the check sentence the plugin shows before such a step):
{graph}

Plugin notes fired in this run (a fired note stopped the call once, before it ran, and showed its text; the agent then
decided what to do; the stopped attempt itself is not in the step list):
{fires}

Before writing the cause, go through the graph top-down (upper, then mid) and decide which listed classes this run's
causal chain matches, and for each whether the run CONFIRMS it (same mechanism), REFINES it (same mechanism, but the
run shows a more precise condition or step: say how in "how"), or CONTRADICTS it ({contra}). If no class matches, the
run is NEW. For every fired note, judge
from the steps after it: followed (the agent did what the note asked), ignored (it repeated the call unchanged or did
something else), followed_no_help (it did what the note asked, but the run still {outcome}).
Add to the JSON: "matches": [{{"class": "<listed class id>", "relation": "confirms|refines|contradicts", "how": "<short, for refines / contradicts>"}}] (top-down order; [] if none), "new": true|false, "rule_effects": {{"<fired rule id>": "followed|ignored|followed_no_help"}}"""

P_PLUGIN_CONTRAST = """
Current layered causal graph of this agent (top-down; upper = several tasks and kinds of steps, mid = several tasks,
one kind of step):
{graph}

Decide, top-down, which listed classes the difference between passing and failing runs matches, and whether it
CONFIRMS, REFINES (say how) or CONTRADICTS each; NEW if none matches.
Add to the JSON: "matches": [{{"class": "<listed class id>", "relation": "confirms|refines|contradicts", "how": "<short>"}}], "new": true|false"""

P_QTEXT = """{agent}: a causal regularity found across several tasks, in its successful AND failed runs.
  name: {name}
  mechanism: {definition}
  what successful runs did: {succ}
  what failed runs did / what passing runs did that failing runs did not: {fail}
  decision points (write types) where it applies: {wtypes}
Write ONE instruction the agent will see right before such a step: the regularity (what to do, in which order, where
the values must come from) and where it breaks ("Before <this kind of action>, <do / check ...>; runs fail when ...").
Type level only: no task-specific values, identifiers, names, numbers. At most 280 characters.
Return JSON only: {{"q": "<the instruction>"}}"""


# ------------------------------------------------------------------ inputs
def mask(text: str) -> str:
    return re.sub(r"\d{3,}", "<n>", str(text or ""))


def anchors_of(r: dict) -> list:
    """Allowed anchors = write types of the run's failed checks (method.md §3.3.3: a statement is anchored to the node
    its failed check belongs to; end / hand-off nodes count as special write types when a check belongs to them)."""
    return sorted({s["wtype"] for s in r["slots"] if not s["passed"]}) or ["(none)"]


def describe(r: dict, max_steps: int = 45) -> str:
    ev = [e for e in r.get("events") or [] if e.get("actor") == "agent" or e.get("type") == "customer"]
    lines = []
    for e in ev[-max_steps:]:
        if e.get("type") == "customer":
            lines.append(f"{e.get('i')}: [user message, turn {e.get('turn')}]")
        else:
            lines.append(f"{e.get('i')}: {e.get('op')} {e.get('wtype')}{' ERROR' if e.get('error') else ''}")
    fl = []
    for s in r["slots"]:
        if s["passed"]:
            continue
        head = f"; check text: {mask(s['head'])[:200]}" if s.get("head") else ""
        fl.append(f"- check type {s['ctype']} on write type {s['wtype']} (node {s.get('node')}): {s.get('detail')}{head}")
    return ("Agent steps (index: operation tool-type):\n" + "\n".join(lines) + f"\nTermination: {r.get('termination')}"
            + "\nFailed checks:\n" + ("\n".join(fl) or "(none attributed)"))


def failed_runs(recs: list) -> list:
    return [r for r in recs if r["passed"] == 0 and r.get("basis") and any(not s["passed"] for s in r["slots"])]


def clean_cause(t: str) -> str:
    return TASK_CONTENT.sub("<v>", re.sub(r"\s+", " ", str(t or "")).strip())[:300]


# ------------------------------------------------------------------ [v8.1] success / contrast inputs (no values)
def _labels(labs) -> list:
    out = set()
    for x in labs or []:
        x = str(x)
        x = x[len("result:"):] if x.startswith("result:") else x
        x = x[:-5] if x.endswith("=same") else x
        if not x.startswith("api_docs."):
            out.add(x)
    return sorted(out)


def describe_v(r: dict, max_lines: int = 60) -> str:
    """The run's agent steps without values (api_docs reads dropped, identical consecutive steps folded); for each write,
    where each argument value came from: the slot's typed arg_src when the write has a slot, else the provenance of
    its values (value k <- read types / customer). = sims/success_procedure_1211/sem.py describe on graph records."""
    by_node = {}
    for s in r.get("slots") or []:
        if s.get("node") is not None and s.get("arg_src"):
            by_node.setdefault(s["node"], s["arg_src"])
    lines, prev, n = [], None, 0
    for e in r.get("events") or []:
        if e.get("type") == "customer" or e.get("actor", "agent") != "agent":
            continue
        wt = str(e.get("wtype"))
        if wt.startswith("api_docs."):
            continue
        err = " ERROR" if e.get("error") else ""
        if e.get("op") == "write":
            srcs = by_node.get(e.get("i"))
            if srcs:
                src = "; ".join(f"{k} <- {' | '.join(_labels(v)) or 'no source'}" for k, v in sorted(srcs.items()))
            else:
                src = "; ".join(f"value {j + 1} <- {' | '.join(_labels(v)) or 'no source'}"
                                for j, v in enumerate((e.get("prov") or {}).values()))
            s = f"write {wt}{err}" + (f"  ({src})" if src else "")
        else:
            s = f"{e.get('op')} {wt}{err}"
        if s == prev:
            n += 1
            lines[-1] = f"{s}  x{n + 1}"
            continue
        prev, n = s, 0
        lines.append(s)
    if len(lines) > max_lines:
        lines = lines[:15] + [f"... ({len(lines) - max_lines} steps omitted) ..."] + lines[-(max_lines - 15):]
    return "\n".join(f"{i + 1}. {x}" for i, x in enumerate(lines)) + f"\nTermination: {r.get('termination')}"


def failed_checks(r: dict) -> str:
    fl = [f"- {s['ctype']} check on {s['wtype']}: {s.get('detail')}"
          + (f"; check text: {mask(s['head'])[:160]}" if s.get("head") else "") for s in r["slots"] if not s["passed"]]
    return "\n".join(fl) or "(none attributed)"


def _read_task_text(trial_dir) -> str:
    """The task / first customer message the agent saw (test-time information): AppWorld agent/episode.json
    run_message ("Task:" part); τ³ agent/tau2_simulation.json first user text message. "" when unavailable."""
    from pathlib import Path
    if not trial_dir:
        return ""
    tr = Path(str(trial_dir))
    try:
        ep = tr / "agent/episode.json"
        if ep.exists():
            txt = json.loads(ep.read_text()).get("run_message") or ""
            m = re.search(r"Task:\s*(.*)", txt, re.S)
            return (m.group(1) if m else txt).strip()
        sim = tr / "agent/tau2_simulation.json"
        if sim.exists():
            for m in json.loads(sim.read_text()).get("messages") or []:
                if m.get("role") == "user" and not m.get("tool_calls") and str(m.get("content") or "").strip():
                    return str(m["content"]).strip()
    except Exception:  # noqa: BLE001
        return ""
    return ""


def task_texts(c: dict, recs: list) -> dict:
    """task -> task text (digits masked), cached in out/semantic/task_text.json (earliest run of the task)."""
    p = c["out"] / "semantic" / "task_text.json"
    have = jl(p, {})
    new = False
    for r in sorted(recs, key=lambda x: (x.get("round") or 0, x["run_id"])):
        if r["task"] not in have and r.get("trial_dir"):
            txt = _read_task_text(r["trial_dir"])
            if txt:
                have[r["task"]] = mask(txt)[:1500]
                new = True
    if new:
        wj(p, have)
    return have


def graded_runs(recs: list, passed: int) -> list:
    return sorted([r for r in recs if r["passed"] == passed and r.get("basis")],
                  key=lambda r: (r.get("round") or 0, r["run_id"]))


def steps_of(j, allowed: set) -> list:
    """Structured steps of a success / contrast answer, writes restricted to real write types (allowed)."""
    out = []
    for s in (j or {}).get("steps") or [] if isinstance(j, dict) else []:
        if isinstance(s, dict) and isinstance(s.get("write"), str):
            w = s["write"].split("(")[0].strip()
            if w not in allowed:
                continue
            src = s.get("sources") if isinstance(s.get("sources"), dict) else {}
            out.append({"write": w, "sources": {str(k)[:60]: clean_cause(v)[:80] for k, v in src.items()}})
    return out[:12]


def _writes(rs: list) -> set:
    return {str(e.get("wtype")) for r in rs for e in r.get("events") or []
            if e.get("op") == "write" and e.get("actor", "agent") == "agent"}


def _stage(hk, stage: str) -> str:
    """[v8.1] own stage caps when the config has them, else the statements stage (and its cap)."""
    caps = (getattr(hk, "h", None) or {}).get("stage_caps") or {}
    return stage if (stage in caps or not caps) else "statements"


# ------------------------------------------------------------------ [v8.2] what the plugin knows: graph + fire log
def _h(text: str) -> str:
    return hashlib.sha256(str(text).encode()).hexdigest()[:8]


def plugin_context(c: dict) -> dict:
    """The current layered causal graph (classes.json + statements so far + state.json rule texts / statuses) and the
    edits by id, read from the run dir. {} on a fresh run (no class yet)."""
    out = c["out"]
    reg = jl(out / "semantic" / "classes.json", {"classes": {}, "member_of": {}})
    st_ = {**jl(out / "semantic" / "statements.json", {}), **jl(out / "semantic" / "rel_statements.json", {})}
    state = jl(out / "state.json", {"edits": [], "relations": {}})
    lay = layered(reg, st_) if reg.get("classes") else {}
    return {"lay": lay, "rels": state.get("relations") or {}, "edits": {e["eid"]: e for e in state.get("edits") or []}}


def graph_excerpt(ctx: dict, max_classes: int = GRAPH_MAX_CLASSES, max_chars: int = GRAPH_MAX_CHARS) -> tuple:
    """(text, {gid: layer}) of the upper then mid classes, by number of tasks; "" when there is none."""
    lay, rels = ctx.get("lay") or {}, ctx.get("rels") or {}
    cl = sorted([(v["layer"] != "upper", -len(v["scope"]["T"]), g) for g, v in lay.items()
                 if v["layer"] in ("upper", "mid")])[:max_classes]
    lines, shown = [], {}
    for _u, _n, g in cl:
        v = lay[g]
        R = rels.get(g) or {}
        q = (R.get("scope") or {}).get("q") or ""
        ln = (f"- {g} [{v['layer']}, {len(v['scope']['T'])} tasks; steps {', '.join(v['scope']['W'])[:120]}]: "
              f"{clean_cause(v['name'])[:70]} — {clean_cause(v['definition'])[:170]}"
              + (f" | rule: \"{clean_cause(q)[:170]}\"" if q else "")
              + (f" | test status: {R['status']}" if R.get("status") else ""))
        if sum(len(x) + 1 for x in lines) + len(ln) > max_chars:
            break
        lines.append(ln)
        shown[g] = v["layer"]
    return "\n".join(lines), shown


def _agent_steps(r: dict) -> list:
    out = []
    for e in r.get("events") or []:
        if e.get("type") == "customer":
            out.append({"i": e.get("i"), "s": "[user message]", "wtype": None})
        elif e.get("actor", "agent") == "agent" and not str(e.get("wtype")).startswith("api_docs."):
            out.append({"i": e.get("i"), "wtype": e.get("wtype"),
                        "s": f"{e.get('op')} {e.get('wtype')}{' ERROR' if e.get('error') else ''}"})
    return out


def fire_log(r: dict, edits: dict, max_fires: int = FIRE_MAX) -> tuple:
    """(text, fired eids, not_reached eids) for one run. Placebo fires are left out (no content to judge). The stopped
    attempt is not in the events, so 'what the agent did' is the steps before and after its next EXECUTED call of the
    fired write type (or 'never made that call again')."""
    steps = _agent_steps(r)
    on = set(r.get("on_edits") or [])
    lines, fired, used = [], [], Counter()
    for f in r.get("fired") or []:
        ids = [x for x in (str(y) for y in f.get("rules") or []) for x in x.split("+")]
        ids = [x for x in ids if x in edits and edits[x].get("kind") != "placebo"]
        if not ids:
            continue
        w = f.get("wtype")
        k = used[w]
        used[w] += 1
        pos = [j for j, x in enumerate(steps) if x["wtype"] == w]
        for eid in ids:
            if eid not in fired:
                fired.append(eid)
        if len(lines) >= max_fires:
            continue
        if k < len(pos):
            j = pos[k]
            before = " -> ".join(x["s"] for x in steps[max(0, j - 4):j]) or "(nothing)"
            after = " -> ".join(x["s"] for x in steps[j + 1:j + 3]) or "(end of run)"
            did = f"steps before its next executed {w} call: {before}; then {steps[j]['s']}; then {after}"
        else:
            did = f"the agent never made a {w} call after the note; its last steps: " + \
                  (" -> ".join(x["s"] for x in steps[-4:]) or "(none)")
        who = ", ".join(f"rule {eid} (class {edits[eid].get('target')}, {'ON' if eid in on else 'OFF'} in this run)"
                        for eid in ids)
        notes = "; ".join(f"{eid}: \"{clean_cause(edits[eid].get('text'))[:FIRE_TEXT]}\"" for eid in ids)
        lines.append(f"- {who} fired before a {w} call; note shown: {notes}; {did[:600]}")
    nr = sorted(x for x in on if x in edits and edits[x].get("kind") in ("situ", "check") and x not in fired)
    return "\n".join(lines), fired, nr


def parse_plugin(j, shown: dict, fired: list, not_reached: list, with_effects: bool = True) -> dict:
    """Structured fields of a statement answer: matches (listed classes, valid relations), new, rule_effects."""
    j = j if isinstance(j, dict) else {}
    ms = []
    for m in j.get("matches") or [] if isinstance(j.get("matches"), list) else []:
        if isinstance(m, dict) and m.get("class") in shown and m.get("relation") in RELATIONS:
            ms.append({"class": m["class"], "layer": shown[m["class"]], "relation": m["relation"],
                       "how": clean_cause(m.get("how"))[:160]})
    out = {"matches": ms, "new": bool(j.get("new")) or not ms}
    if with_effects:
        ef = j.get("rule_effects") if isinstance(j.get("rule_effects"), dict) else {}
        out["rule_effects"] = {**{e: "not_reached" for e in not_reached},
                               **{e: (ef.get(e) if ef.get(e) in EFFECTS else "unjudged") for e in fired}}
    return out


# ------------------------------------------------------------------ statements
def _stub_statement(r: dict) -> dict:
    fs = [s for s in r["slots"] if not s["passed"]]
    a = fs[0]["wtype"]
    return {"cause": f"(dry) {fs[0].get('detail') or 'failed'} check at a {a} step", "kind": "other", "anchor": a}


def statements(c: dict, rnd: int, recs: list, hk, agent: str, dry: bool, threads: int = 6) -> dict:
    """sid (= run_id) -> statement, for every failed graded run in recs (cached; new ones are written)."""
    p = c["out"] / "semantic" / "statements.json"
    have = jl(p, {})
    todo = [r for r in failed_runs(recs) if r["run_id"] not in have]
    ctx = plugin_context(c)   # [v8.2] the graph as it stands before this round's grouping
    graph, shown = graph_excerpt(ctx)

    def one(r):
        anc = anchors_of(r)
        fires, fired, nr = fire_log(r, ctx["edits"])
        prompt = P_STATEMENT.format(agent=agent, desc=describe(r), anchors=", ".join(anc))
        cid = r["run_id"].replace("/", "_")
        if graph or fires:   # [v8.2] the debugger reads the plugin; else exactly the v8.1 prompt and cache id
            prompt += P_PLUGIN.format(graph=graph or "(no class yet)", fires=fires or "(none fired)",
                                      outcome="failed",
                                      contra="the run did what the class's rule asks at that step and still failed there")
            cid += "_" + _h(graph + fires)
        if dry:
            res = _stub_statement(r)
            res["matches"] = [{"class": g, "relation": "confirms"} for g in list(shown)[:1]
                              if res["anchor"] in (ctx["lay"][g]["scope"]["W"])]
            res["rule_effects"] = {e: "ignored" for e in fired}
        else:
            q = hk.ask("statements", rnd, cid, prompt, est_out=500 if (graph or fires) else 300, max_tokens=2000,
                       thinking=False)
            if not q.get("ok") and not q.get("text"):   # [review 12-11 #4; verify 12-11] API failure only: never
                return r["run_id"], None                      # cached, the relay retries; an unparsable answer = invalid
            res = q.get("parsed")
        res = res if isinstance(res, dict) and res.get("cause") else {"cause": "", "kind": "other", "anchor": None}
        a = res.get("anchor") if res.get("anchor") in anc else anc[0]
        st = {"sid": r["run_id"], "task": r["task"], "round": r["round"], "anchor": a,
              "fail_wtypes": sorted({s["wtype"] for s in r["slots"] if not s["passed"]}),
              "cause": clean_cause(res.get("cause")), "kind": str(res.get("kind") or "other")[:20],
              "ok": bool(res.get("cause"))}
        if graph or fires or nr:   # [v8.2]
            st.update(parse_plugin(res, shown, fired, nr), graph_sha=_h(graph))
        return r["run_id"], st

    failed = []
    try:
        with ThreadPoolExecutor(max(1, threads)) as ex:
            for sid, st in ex.map(one, todo):
                if st is None:
                    failed.append(sid)
                else:
                    have[sid] = st   # ok=False only for a valid API answer without a usable cause (never grouped)
    finally:
        wj(p, have)
    if failed:
        raise SystemExit(f"statements r{rnd}: {len(failed)} Haiku call(s) failed after 3 attempts (e.g. {failed[0]}); "
                         "the relay retries this stage (done ones are cached)")
    return success_statements(c, rnd, recs, hk, agent, dry, threads, have)


def success_statements(c: dict, rnd: int, recs: list, hk, agent: str, dry: bool, threads: int, have: dict) -> dict:
    """[v8.1] success statements (<= SUCC_PER_TASK earliest passing runs per task) and one contrast statement per task
    with both outcomes, into the same cache (kind "success" / "contrast"; failure statements have no kind = "fail")."""
    p = c["out"] / "semantic" / "statements.json"
    tt = task_texts(c, recs) if not dry else {}
    ctx = plugin_context(c)   # [v8.2]
    graph, shown = graph_excerpt(ctx)
    by = defaultdict(list)
    for r in recs:
        by[r["task"]].append(r)
    jobs = []
    for t, rs in sorted(by.items()):
        ps = graded_runs(rs, 1)
        fs = [r for r in graded_runs(rs, 0) if any(not s["passed"] for s in r["slots"])]
        for r in ps[:SUCC_PER_TASK]:
            if r["run_id"] not in have:
                jobs.append(("success", t, r))
        if ps and fs and f"C:{t}" not in have:
            jobs.append(("contrast", t, (ps[:CONTRAST_RUNS], fs[:CONTRAST_RUNS])))

    def one(job):
        kind, t, x = job
        extra, fired, nr = {}, [], []
        if kind == "success":
            sid, allowed = x["run_id"], _writes([x])
            fires, fired, nr = fire_log(x, ctx["edits"])
            prompt = P_SUCC.format(agent=agent, task=tt.get(t, "(not available)"), desc=describe_v(x))
            cid = sid.replace("/", "_")
            if graph or fires:   # [v8.2]
                prompt += P_PLUGIN.format(graph=graph or "(no class yet)", fires=fires or "(none fired)",
                                          outcome="passed",
                                          contra="the run did what the class says makes runs fail, and still passed")
                cid += "_" + _h(graph + fires)
            if dry:
                ws = sorted(allowed)
                j = {"cause": f"(dry) success: wrote {', '.join(ws) or 'nothing'} after reading", "steps":
                     [{"write": w, "sources": {}} for w in ws], "rule_effects": {e: "followed" for e in fired}}
            else:
                q = hk.ask(_stage(hk, "succ"), rnd, cid, prompt,
                           est_out=600 if (graph or fires) else 400, max_tokens=3000, thinking=False)
                if not q.get("ok") and not q.get("text"):
                    return sid, None
                j = q.get("parsed")
            rnd_ = x.get("round")
        else:
            ps, fs = x
            sid, allowed = f"C:{t}", _writes(ps)
            if dry:
                j = {"cause": f"(dry) contrast: passing runs wrote {', '.join(sorted(allowed)) or 'nothing'}",
                     "steps": [{"write": w, "sources": {}} for w in sorted(allowed - _writes(fs))]}
            else:
                def fl(r):   # [v8.2] each run's fires (at most 2 lines)
                    f = fire_log(r, ctx["edits"], 2)[0]
                    return f"\nPlugin notes fired:\n{f}" if f else ""
                runs = "\n\n".join([f"PASSED run P{i + 1}:\n{describe_v(r, 40)}{fl(r)}" for i, r in enumerate(ps)]
                                     + [f"FAILED run F{i + 1}:\n{describe_v(r, 40)}{fl(r)}\nFailed checks:\n"
                                        f"{failed_checks(r)}" for i, r in enumerate(fs)])
                prompt = P_CONTRAST.format(agent=agent, task=tt.get(t, "(not available)"), runs=runs)
                cid = f"C_{t}"
                if graph or "Plugin notes fired" in runs:   # [v8.2]
                    prompt += P_PLUGIN_CONTRAST.format(graph=graph or "(no class yet)")
                    cid += "_" + _h(graph + runs)
                q = hk.ask(_stage(hk, "contrast"), rnd, cid, prompt,
                           est_out=600, max_tokens=3000, thinking=False)
                if not q.get("ok") and not q.get("text"):
                    return sid, None
                j = q.get("parsed")
            rnd_ = max(r.get("round") or 0 for r in ps + fs)
        j = j if isinstance(j, dict) else {}
        st = {"sid": sid, "task": t, "round": rnd_, "kind": kind, "anchor": None, "fail_wtypes": [],
              "cause": clean_cause(j.get("cause")), "steps": steps_of(j, allowed), "ok": bool(j.get("cause"))}
        if graph or fired or nr:   # [v8.2]
            st.update(parse_plugin(j, shown, fired, nr, with_effects=(kind == "success")), graph_sha=_h(graph))
        return sid, st

    failed = []
    try:
        with ThreadPoolExecutor(max(1, threads)) as ex:
            for sid, st in ex.map(one, jobs):
                if st is None:
                    failed.append(sid)
                else:
                    have[sid] = st
    finally:
        wj(p, have)
    if failed:
        raise SystemExit(f"success/contrast statements r{rnd}: {len(failed)} Haiku call(s) failed after 3 attempts "
                         f"(e.g. {failed[0]}); the relay retries this stage (done ones are cached)")
    return have


def kind_of(st: dict) -> str:
    """[v8.1] fail (failure statements carry no kind field) | success | contrast | relation."""
    if str(st.get("sid", "")).startswith("R:"):
        return "relation"
    k = st.get("kind")
    return k if k in ("success", "contrast") else "fail"


def relation_statements(an: dict, recs: list, pred_desc: dict) -> dict:
    """'R:<rid>' -> statement for every mid relation of this analysis (no LLM); tasks = where the structure held and
    the check failed."""
    out = {}
    for rid in an.get("mid") or []:
        r = an["relations"][rid]
        p, w, c = rid.split("|")
        s = r["stats"]
        base = p.split("@")[0].lstrip("!")
        desc = pred_desc.get(base) or pred_desc.get(base.split(":")[0]) or base
        tasks = sorted({x["task"] for x in recs if x["passed"] is not None for sl in x["slots"]
                        if sl["wtype"] == w and sl["ctype"] == c and not sl["passed"]
                        and (sl.get("preds") or {}).get(p) is True})
        ft = "n/a" if s.get("fail_true") is None else f"{s['fail_true']:.0%}"
        ff = "n/a" if s.get("fail_false") is None else f"{s['fail_false']:.0%}"
        out["R:" + rid] = {"sid": "R:" + rid, "rid": rid, "tasks": tasks, "anchor": w, "fail_wtypes": [w],
                           "cause": clean_cause(f"(code relation) at a {w} step, {desc}; its {c} check then fails "
                                                f"more often ({ft} vs {ff})"), "kind": "relation", "ok": True}
    return out


# ------------------------------------------------------------------ grouping
def _stub_key(st: dict) -> tuple:
    if st["sid"].startswith("R:"):
        return ("relation", st["rid"].split("|")[0])
    if kind_of(st) in ("success", "contrast"):   # [v8.1]
        w = (st.get("steps") or [{}])[0].get("write") or "none"
        return (kind_of(st), str(w).split(".")[0])
    d = st["cause"].split(" check at")[0].replace("(dry) ", "")
    return (d, str(st["anchor"]).split(".")[0])


def _num_id(g: str) -> int:
    return int(g[1:4]) if isinstance(g, str) and g[:1] == "G" and g[1:4].isdigit() else 0


def _assign(reg: dict, new: list, stmts: dict, hk, agent: str, rnd: int, dry: bool, stage: str, tag: str,
            p) -> None:
    """Assign the statements `new` (in this order) to classes of reg (existing or new), in place. New ids are above
    every id in reg["classes"] and reg["id_floor"]."""
    cls = reg["classes"]

    def next_id():
        return f"G{max([_num_id(g) for g in cls] + [int(reg.get('id_floor') or 0)]) + 1:03d}"

    if dry:
        keys = {}
        for g, C in cls.items():
            if g != UNASSIGNED:
                keys[tuple(C.get("_key") or ())] = g
        for s in new:
            k = _stub_key(stmts[s])
            if k not in keys:
                g = next_id()
                cls[g] = {"name": f"dry {k[0]} / {k[1]}", "definition": f"(dry) {k[0]} at {k[1]} steps",
                          "members": [], "created_round": rnd, "_key": list(k)}
                keys[k] = g
            cls[keys[k]]["members"].append(s)
            reg["member_of"][s] = keys[k]
        return
    for b in range(0, len(new), GROUP_BATCH):
        batch = new[b:b + GROUP_BATCH]
        short = {f"s{j + 1}": s for j, s in enumerate(batch)}
        existing = "\n".join(f"- {g}: {C['name']} — {C['definition']} ({len(C['members'])} statements)"
                             for g, C in sorted(cls.items()) if g != UNASSIGNED) or "(none yet)"
        lines = "\n".join(f"{k}: [{kind_of(stmts[s])}] {stmts[s]['cause']}" for k, s in short.items())
        bh = hashlib.sha256("|".join(batch).encode()).hexdigest()[:10]   # [verify 12-11] cache id = batch content
        q = hk.ask(stage, rnd, f"{tag}_b{b // GROUP_BATCH}_{bh}", P_GROUP.format(agent=agent, existing=existing,
                                                                              lines=lines),
                   est_out=6000, max_tokens=24000)
        if not q.get("ok") and not q.get("text"):   # [review 12-11 #4; verify 12-11] API failure only (no answer
            # text): the relay retries (earlier batches kept / cached); an unparsable answer falls through to G000
            if p is not None:
                wj(p, reg)
            raise SystemExit(f"{tag} r{rnd} batch {b // GROUP_BATCH}: Haiku call failed after 3 attempts: "
                             f"{str(q.get('error'))[:200]}")
        ans = q.get("parsed")
        ans = ans if isinstance(ans, dict) else {}
        newdef = ans.get("new") if isinstance(ans.get("new"), dict) else {}
        made = {}
        for k, s in short.items():
            g = (ans.get("assign") or {}).get(k) if isinstance(ans.get("assign"), dict) else None
            if isinstance(g, str) and g in cls and g != UNASSIGNED:
                pass
            elif isinstance(g, str) and g in newdef and isinstance(newdef[g], dict):
                if g not in made:
                    nd = newdef[g]
                    gid = next_id()
                    cls[gid] = {"name": clean_cause(nd.get("name"))[:80] or gid,
                                "definition": clean_cause(nd.get("definition"))[:300], "members": [],
                                "created_round": rnd}
                    made[g] = gid
                g = made[g]
            else:
                g = UNASSIGNED
                cls.setdefault(UNASSIGNED, {"name": "unassigned", "definition": "statements the grouping did not "
                                            "place (never a class)", "members": [], "created_round": rnd})
            cls[g]["members"].append(s)
            reg["member_of"][s] = g
        reg.setdefault("log", []).append({"round": rnd, "stage": tag, "batch": b // GROUP_BATCH, "n": len(batch),
                                          "new_classes": made,
                                          "unassigned": sum(1 for s in batch if reg["member_of"][s] == UNASSIGNED),
                                          "ok": bool(q.get("ok"))})


KIND_ORDER = {"fail": 0, "success": 1, "contrast": 2, "relation": 3}


def regroup(reg: dict, stmts: dict, hk, agent: str, rnd: int, dry: bool) -> dict:
    """[v8.1] One full regroup of every usable statement (all kinds), statements ordered by (task, kind, id) so each
    batch mixes success / failure / contrast statements of the same tasks. Old ids are kept for the regrouped class
    that holds most of an old class's members (Jaccard over statements that existed before >= KEEP_ID_JACCARD, greedy
    best first, one to one); other new classes get ids above every id ever used. Returns the new registry."""
    old = reg
    old_ids = [g for g in old["classes"] if g != UNASSIGNED]
    floor = max([_num_id(g) for g in old_ids] + [int(old.get("id_floor") or 0)])
    fresh = {"classes": {}, "member_of": {}, "log": list(old.get("log") or []), "id_floor": floor + 100}

    def tkey(s):
        st = stmts[s]
        task = st.get("task") or ((st.get("tasks") or [""])[0])
        return (str(task), KIND_ORDER.get(kind_of(st), 9), s)
    allst = sorted([s for s in stmts if stmts[s].get("ok")], key=tkey)
    _assign(fresh, allst, stmts, hk, agent, rnd, dry, _stage(hk, "regroup"), "regroup", None)
    before = set(old["member_of"])
    pairs = []
    for g in old_ids:
        Mg = set(old["classes"][g]["members"])
        for h, C in fresh["classes"].items():
            if h == UNASSIGNED:
                continue
            Mh = set(C["members"]) & before
            u = Mg | Mh
            j = len(Mg & Mh) / len(u) if u else 0.0
            if j >= KEEP_ID_JACCARD:
                pairs.append((-j, g, h))
    ren, used_g = {}, set()
    for _j, g, h in sorted(pairs):
        if g in used_g or h in ren:
            continue
        ren[h] = g
        used_g.add(g)
    nxt = floor
    for h in sorted(fresh["classes"], key=_num_id):
        if h == UNASSIGNED or h in ren:
            continue
        nxt += 1
        ren[h] = f"G{nxt:03d}"
    out = {"classes": {}, "member_of": {}, "log": fresh["log"], "id_floor": max(nxt, floor),
           "split": [g for g in old.get("split") or [] if g in used_g]}
    for h, C in fresh["classes"].items():
        g = ren.get(h, h)
        C2 = dict(C)
        if g in old["classes"] and g != UNASSIGNED:
            C2["prev"] = {"name": old["classes"][g]["name"], "definition": old["classes"][g]["definition"],
                          "members": len(old["classes"][g]["members"])}
            C2["created_round"] = old["classes"][g].get("created_round", C.get("created_round"))
        out["classes"][g] = C2
        for s in C["members"]:
            out["member_of"][s] = g
    out["v81_regrouped"] = {"round": rnd, "kept": {g: g for g in sorted(used_g)},
                            "dropped": sorted(set(old_ids) - used_g),
                            "new": sorted(g for h, g in ren.items() if g not in used_g),
                            "n_statements": len(allst),
                            "kinds": dict(Counter(kind_of(stmts[s]) for s in allst))}
    return out


def group(c: dict, rnd: int, stmts: dict, hk, agent: str, dry: bool) -> dict:
    """Assign every statement not yet in a class; returns the class registry
    {"classes": {gid: {name, definition, members, created_round}}, "member_of": {sid: gid}}.
    [v8.1] The first call on a run dir regroups ALL statements (regroup); later calls are incremental."""
    p = c["out"] / "semantic" / "classes.json"
    reg = jl(p, {"classes": {}, "member_of": {}, "log": []})
    # [v8.2] fresh runs: no full-regroup path; matched statements are routed by code, the rest grouped semantically
    new = [s for s in sorted(stmts) if s not in reg["member_of"] and stmts[s].get("ok")]
    rest = route(reg, new, stmts, rnd)
    _assign(reg, rest, stmts, hk, agent, rnd, dry, "group", "group", p)
    wj(p, reg)
    return reg


def route_target(st: dict, classes: dict) -> str | None:
    """[v8.2] the class a statement is routed to: the last (most specific) confirms / refines match whose class
    exists (a split child 'G/w' -> G); None when it is new, contradicts a class, or names no existing class."""
    ms = st.get("matches") or []
    if st.get("new") or any(m.get("relation") == "contradicts" for m in ms):
        return None
    for m in reversed(ms):
        g = str(m.get("class") or "").split("/")[0]
        if m.get("relation") in ("confirms", "refines") and g in classes and g != UNASSIGNED:
            return g
    return None


def route(reg: dict, new: list, stmts: dict, rnd: int) -> list:
    """[v8.2] assigns routed statements in place; returns the statements left for the grouping call."""
    rest, n = [], Counter()
    for s in new:
        g = route_target(stmts[s], reg["classes"])
        if g is None:
            rest.append(s)
            continue
        reg["classes"][g]["members"].append(s)
        reg["member_of"][s] = g
        n[g] += 1
    if new:
        reg.setdefault("log", []).append({"round": rnd, "stage": "route", "routed": sum(n.values()),
                                          "by_class": dict(n), "to_grouping": len(rest)})
    return rest


# ------------------------------------------------------------------ scope and layers
def scope(members: list, stmts: dict) -> dict:
    T, W, Wout, tc, phi, kinds = set(), set(), set(), Counter(), [], Counter()
    for s in members:
        st = stmts.get(s)
        if not st:
            continue
        ts = st.get("tasks") or [st.get("task")]
        T |= {t for t in ts if t}
        tc.update(t for t in ts if t)
        if st.get("anchor"):
            W.add(st["anchor"])
            Wout.add(st["anchor"])   # outcome slots = W(g) (method.md §3.4.3)
        for x in st.get("steps") or []:   # [v8.1] write types of success / contrast procedures
            # [v8.2 review fix (a)] end / hand-off steps never enter W(g) through a procedure step: only a failure
            # anchored there puts them in (else rules fire where the placebo never fires, and |W| >= 2 is automatic)
            if x.get("write") and x["write"] not in SPECIAL:
                W.add(x["write"])
                Wout.add(x["write"])
        kinds[kind_of(st)] += 1
        if st.get("rid"):
            phi.append(st["rid"])
    return {"T": sorted(T), "W": sorted(W), "W_out": sorted(Wout), "tcount": dict(tc), "phi_rids": sorted(phi),
            "kinds": dict(kinds)}


def layer_of(sc: dict) -> str:
    if not sc.get("W", ["?"]):   # [v8.1] no write type = no decision point a rule could attach to (success / contrast
        return "specific"        # members whose steps named no real write)
    if len(sc["T"]) >= LAYER["upper_tasks"] and len(sc["W"]) >= LAYER["upper_wtypes"]:
        return "upper"
    if len(sc["T"]) >= LAYER["mid_tasks"]:
        return "mid"
    return "specific"


def layered(reg: dict, stmts: dict) -> dict:
    """gid -> {name, definition, n_members, layer, scope} for every class (G000 excluded); plus split children
    ("<gid>/<anchor>", mid only) of uppers listed in reg["split"]."""
    out = {}
    for g, C in sorted(reg["classes"].items()):
        if g == UNASSIGNED:
            continue
        sc = scope(C["members"], stmts)
        out[g] = {"name": C["name"], "definition": C["definition"], "n_members": len(C["members"]),
                  "layer": layer_of(sc), "scope": sc}
    for g in reg.get("split") or []:
        C = reg["classes"].get(g)
        if not C:
            continue
        by = defaultdict(list)
        for s in C["members"]:
            st = stmts.get(s)
            if st and st.get("anchor"):
                by[st["anchor"]].append(s)
        for w, ms in sorted(by.items()):
            sc = scope(ms, stmts)
            sc["W"], sc["W_out"] = [w], sorted(set(sc["W_out"]) | {w})
            if len(sc["T"]) >= LAYER["mid_tasks"]:
                out[f"{g}/{w}"] = {"name": f"{C['name']} (at {w})", "definition": C["definition"],
                                   "n_members": len(ms), "layer": "mid", "scope": sc, "parent": g}
    return out


# ------------------------------------------------------------------ check sentence q_g
def qtext(c: dict, rnd: int, gid: str, info: dict, stmts: dict, members: list, hk, agent: str, dry: bool) -> str | None:
    """[v8.1] the class's rule sentence: the shared regularity (success members) + where it breaks (failure /
    contrast members), type level."""
    if dry:
        return f"Before this kind of step, follow '{info['name'][:60]}'; runs fail when it is skipped (dry {rnd})."
    ms = [s for s in members if s in stmts and not s.startswith("R:")]
    succ = [stmts[s]["cause"] for s in ms if kind_of(stmts[s]) == "success"][:4]
    fail = ([stmts[s]["cause"] for s in ms if kind_of(stmts[s]) == "contrast"][:3]
            + [stmts[s]["cause"] for s in ms if kind_of(stmts[s]) == "fail"][:3])
    if not succ and not fail:
        fail = [stmts[s]["cause"] for s in members if s in stmts][:3] or ["(code relations only)"]
    prompt = P_QTEXT.format(agent=agent[0].upper() + agent[1:], name=info["name"], definition=info["definition"],
                            succ=" | ".join(succ) or "(none recorded)", fail=" | ".join(fail) or "(none recorded)",
                            wtypes=", ".join(info["scope"]["W"]))
    for k in (1, 2):
        q = hk.ask("qtext", rnd, f"q81_{gid.replace('/', '_')}_{k}", prompt, est_out=1500, max_tokens=8000)
        if not q.get("ok") and not q.get("text"):   # [review 12-11 #4; verify 12-11] API failure only: relay retries
            raise SystemExit(f"qtext r{rnd} {gid}: Haiku call failed after 3 attempts: {str(q.get('error'))[:200]}")
        t = re.sub(r"\s+", " ", str(((q.get("parsed") or {}) if q.get("ok") else {}).get("q") or "")).strip()
        if t and len(t) <= 300 and not TASK_CONTENT.search(t):
            return t
    return None


def summary(lay: dict) -> dict:
    n = Counter(v["layer"] for v in lay.values())
    return {"classes": len(lay), **{k: n.get(k, 0) for k in ("upper", "mid", "specific")}}

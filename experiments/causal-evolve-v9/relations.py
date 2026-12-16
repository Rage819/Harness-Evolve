"""Cross-graph causal relations at type level (draft §3). Deterministic, logged, no LLM.

A relation = (predicate p, write type w, check type c): "structure p present at a write node of type w -> its check c
fails". Constants never appear: p is a structural predicate (middleware/v6_plugin.py), w a tool type, c a check type.
An instance is one attached check (slot) of type c on a node of type w where p is defined; "p true and the check
failed" or "p false and the check passed" are the instances that agree with the relation.

Step 1, candidates: every (p, w, c) with p true at least once. Statistics: fail rate when p true vs false
  - pooled over all tasks (a task that never passed is compared with the others' successes this way);
  - within-task contrasts (tasks that have p-true and p-false instances), weighted 2x (README "实现时定下的读法");
  effect E = (sum_t 2*m_t*d_t + M_x*d_pooled) / (sum_t 2*m_t + M_x), m_t = min(#true_t, #false_t), M_x = #p-true
  instances in tasks without a within-task contrast.
Step 2, filters (observational): E >= min_effect; >= min_true p-true and >= min_false p-false instances; p-true failures in >= 2 tasks;
  leave-task-out: for every task t, rates fitted on the other tasks predict t's check outcomes better (Brier) with p
  than without; the summed gain must be > 0 over >= 1 evaluated task and no evaluated task may get worse (12-10).
Layers = scope:
  mid   = a relation that passes step 2 (holds across >= 2 tasks for one write type);
  upper = the same p and c shared by >= 2 mid relations of different write types; its statistics are recomputed over
          every write type (w = '*') and must pass step 2 again.
Step 3 (intervention confirmation) is interventions.py; only confirmed relations are delivered or promoted.
Run-level contrast for "unwanted": per graded run and per write type w that some run of the same task wrote without
an expected action, p = "this run made an unwanted w write", c = "db" (the run's DB check / reward).
Relations with a negative effect (p true -> fewer failures) are kept in the log but never become mid / upper.
"""
from __future__ import annotations

from collections import defaultdict

DEFAULTS = {"min_effect": 0.15, "min_true": 4, "min_false": 3, "min_fail_tasks": 2, "min_lto_tasks": 1}
# Definitional / restatement structures (12-10, user): "the required write is missing" vs the check "that write
# happened", and "an unwanted write was made" vs the DB check that this write changes. They restate the check, so they
# are logged as candidates but never become mid / upper relations, targets or layers.
DEFINITIONAL = {"missing", "unwanted"}
# 12-10 (rule: the cause = an action or omission of the agent; the task type is a condition only).
# Decision points: besides ordinary writes, the terminal call (AppWorld supervisor.complete_task) is a node where
# run-level / answer checks may attach; there (and only there) db / db_run check types may form mid / upper relations.
DECISION_WTYPES = {"supervisor.complete_task"}
RUN_CTYPES = ("db", "db_run", "episode")   # run-level outcomes (episode = AppWorld's run slot at complete_task)
CONDITION_PREFIX = "ctx_"          # ctx_question / ctx_operation: conditions, never a cause on their own
# A predicate that is literally its own check's event, with no condition: (pred, ctype, wtype or '*').
SELF_EVENT = {("answer_given", "action", "supervisor.complete_task")}
# Decision-point predicates coded as "the agent did X" whose omission can be the fault ("!X"); the others are already
# coded with the fault side True (no_write_yet, last_exec_error, target_app_unwritten, no_read_*, ...).
NEGATABLE = {"answer_given"}
# Predicates about ENDING the task (computed at complete_task only); rules on them have wtype complete_task. Every
# other '*' rule must not fire at complete_task (plugin: '*' rules also match it), see star_except.
ENDING_PREDS = {"answer_given", "no_write_yet", "last_exec_error", "target_app_unwritten"}
# Predicates a veto itself changes (review #8): the veto's error output IS a failed execution, so last_exec_error can
# never show compliance under a check rule. Discovery features only, never auto-rule targets.
NO_VETO = {"last_exec_error"}


def star_except(p: str, w: str) -> list:
    """except_wtypes a rule (p, w) needs by default: a '*' rule that is not about ending skips complete_task."""
    return sorted(DECISION_WTYPES) if w == "*" and split_pred(p)[0] not in ENDING_PREDS else []


def is_definitional(p: str, c: str, w: str = "*") -> bool:
    """Explicit rule (12-10): definitional = the structure restates its own check:
      - its base predicate is "missing" (check = that write happened) or "unwanted" (DB check changed by that write),
        conditioned or not; or
      - it is literally the check's own event with NO condition (SELF_EVENT, e.g. answer_given vs the answer check).
    A conditioned predicate p@ctx (p only where the task-type condition holds) is otherwise NOT definitional: the
    condition does the work (answer_given@ctx_operation vs the answer check is a real decision)."""
    base, _neg, cx = split_pred(p)
    if base in DEFINITIONAL:
        return True
    if cx is not None:
        return False
    return any(b == base and cc == c and (ww in (w, "*") or w == "*") for b, cc, ww in SELF_EVENT)


def is_condition(p: str) -> bool:
    return p.startswith(CONDITION_PREFIX)


def split_pred(p: str) -> tuple:
    """Composite predicate "[!]base[@ctx]" -> (base, negated, ctx or None)."""
    base, _, cx = p.partition("@")
    neg = base.startswith("!")
    return base.lstrip("!"), neg, (cx or None)


def eval_pred(p: str, preds: dict):
    """Value of a (composite) predicate from a node's base predicates; the plugin evaluates delivered rules with this
    same rule: "!b" = not b (omission, decision points only); "b@ctx" = b where ctx is True, None (not applicable)
    elsewhere. None stays None."""
    base, neg, cx = split_pred(p)
    v = preds.get(base)
    if v is None:
        return None
    v = (not v) if neg else bool(v)
    if cx is not None:
        return v if preds.get(cx) is True else None
    return v


def runtime_ok(p: str, runtime) -> bool:
    base, _neg, cx = split_pred(p)
    return base in runtime and (cx is None or cx in runtime)


def add_conditions(records: list) -> None:
    """Materialise composite predicates in place (idempotent), from each slot's base predicates:
      - at a decision-point node (complete_task) the omission "!b" of each NEGATABLE action predicate b (ending
        without an answer);
      - for every ctx_* condition on the node, "b@ctx" and (decision points) "!b@ctx".
    Base predicates = the agent's actions / omissions: never ctx_*, never missing / unwanted (definitional)."""
    for r in records:
        for s in r.get("slots") or []:
            pr = s.get("preds")
            if not pr:
                continue
            ctx = [k for k in pr if is_condition(k)]
            base = [k for k in pr if not is_condition(k) and "@" not in k and not k.startswith("!")
                    and k not in DEFINITIONAL]
            forms = list(base)
            if s.get("wtype") in DECISION_WTYPES:
                forms += [f"!{b}" for b in base if b in NEGATABLE]
            for f in forms:
                for k in [f] + [f"{f}@{cx}" for cx in ctx]:
                    if k not in pr:
                        pr[k] = eval_pred(k, pr)


def layer_allowed(p: str, w: str, c: str) -> bool:
    """Which (p, w, c) may become mid / upper relations, targets and auto-rules:
      - never definitional (is_definitional);
      - a bare context condition ctx_* only against the write-level DB check ("db": e.g. ctx_question|*|db = writing
        in a question task makes the no-changes check fail; the cause is the write act itself, the task type its
        condition), never at the decision point (completing a task of some type is not a cause);
      - run-level check types (db / db_run / episode) otherwise only at the decision point (complete_task);
      - omissions "!b" only at the decision point."""
    if is_definitional(p, c, w) or (p.startswith("!") and w not in DECISION_WTYPES):
        return False
    if is_condition(p):
        return c == "db" and w not in DECISION_WTYPES
    return c not in RUN_CTYPES or w in DECISION_WTYPES


def instances(records: list) -> dict:
    """(p, w, c) -> [(task, p_val, fail)] over graded records; also (p, '*', c) pooled over write types."""
    out = defaultdict(list)
    by_task_unw = defaultdict(set)
    for r in records:
        if r["passed"] is None or not r.get("basis"):
            continue
        for s in r["slots"]:
            fail = not s["passed"]
            for p, v in (s.get("preds") or {}).items():
                if v is None or p == "unwanted":
                    continue
                out[(p, s["wtype"], s["ctype"])].append((r["task"], bool(v), fail))
                out[(p, "*", s["ctype"])].append((r["task"], bool(v), fail))
            if s["unwanted"]:
                by_task_unw[r["task"]].add(s["wtype"])
    for r in records:   # run-level unwanted contrast
        if r["passed"] is None or not r.get("basis"):
            continue
        dbs = [s["passed"] for s in r["slots"] if s["ctype"] == "db"]
        db_ok = all(dbs) if dbs else bool(r.get("db_ok", r["passed"]))
        mine = {s["wtype"] for s in r["slots"] if s["unwanted"]}
        for w in by_task_unw.get(r["task"], ()):
            out[("unwanted", w, "db_run")].append((r["task"], w in mine, not db_ok))
            out[("unwanted", "*", "db_run")].append((r["task"], w in mine, not db_ok))
    return out


def _rate(xs):
    return sum(xs) / len(xs) if xs else None


def stats(inst: list, params: dict) -> dict:
    t_ = [f for _, v, f in inst if v]
    f_ = [f for _, v, f in inst if not v]
    s = {"n_true": len(t_), "n_false": len(f_), "fail_true": _rate(t_), "fail_false": _rate(f_)}
    s["d_pooled"] = (s["fail_true"] - s["fail_false"]) if t_ and f_ else None
    per = defaultdict(lambda: ([], []))
    for task, v, f in inst:
        per[task][0 if v else 1].append(f)
    num = den = 0.0
    mx = 0
    within = 0
    for task, (a, b) in per.items():
        if a and b:
            m = min(len(a), len(b))
            num += 2 * m * (_rate(a) - _rate(b))
            den += 2 * m
            within += 1
        elif a:
            mx += len(a)
    if s["d_pooled"] is not None:
        num += mx * s["d_pooled"]
        den += mx
    s["effect"] = (num / den) if den else s["d_pooled"]
    s["within_tasks"] = within
    s["tasks_true"] = len({t for t, v, _ in inst if v})
    s["fail_tasks_true"] = len({t for t, v, f in inst if v and f})
    s["lto"] = lto(inst)
    return s


def lto(inst: list) -> dict:
    """Leave-task-out Brier gain of "p-conditional fail rate" over "overall fail rate", both fitted on the other
    tasks; only tasks with >= 1 p-true instance are evaluated."""
    tasks = sorted({t for t, v, _ in inst if v})
    gain, n_eval, per = 0.0, 0, {}
    for t in tasks:
        tr = [(v, f) for tt, v, f in inst if tt != t]
        te = [(v, f) for tt, v, f in inst if tt == t]
        a = [f for v, f in tr if v]
        b = [f for v, f in tr if not v]
        if not a or not b:
            continue
        pa, pb, base = _rate(a), _rate(b), _rate([f for _, f in tr])
        g = sum((base - f) ** 2 - ((pa if v else pb) - f) ** 2 for v, f in te)
        per[t] = round(g, 4)
        gain += g
        n_eval += 1
    return {"gain": round(gain, 4), "n_eval": n_eval, "per_task": per}


def passes(s: dict, params: dict) -> bool:
    return (s["effect"] is not None and s["effect"] >= params["min_effect"] and s["n_true"] >= params["min_true"]
            and s["n_false"] >= params.get("min_false", 0)
            and s["fail_tasks_true"] >= params["min_fail_tasks"] and s["lto"]["n_eval"] >= params["min_lto_tasks"]
            and s["lto"]["gain"] > 0 and all(g >= 0 for g in s["lto"]["per_task"].values()))
    # 12-10 (revised): >= 1 evaluated task (was 2) and no evaluated task may get worse; when only one task ever
    # passes, holding it out leaves nothing to contrast with, so 2 evaluated tasks were unreachable. This filter only
    # selects targets; the randomised intervention is the causal guard.


def rid(p, w, c) -> str:
    return f"{p}|{w}|{c}"


def components(p: str) -> int:
    """Number of parts of a (composite) predicate: base 1, + negation, + condition."""
    base, neg, cx = split_pred(p)
    return 1 + int(neg) + int(cx is not None)


def supports(records: list) -> dict:
    """[v7 review 1] (p, w, c) -> set of (record index, node) where the structure p is True (graded records; a missing
    write = "m:<sid>"); (p, '*', c) pooled. Two relations with the same support veto exactly the same calls."""
    add_conditions(records)   # composites materialised (idempotent; analyse does the same)
    out = defaultdict(set)
    for ri, r in enumerate(records):
        if r["passed"] is None or not r.get("basis"):
            continue
        for si, s in enumerate(r["slots"]):
            nk = (ri, s["node"] if s.get("node") is not None else f"m:{s['sid']}" if s.get("sid") else f"slot{si}")
            for p, v in (s.get("preds") or {}).items():
                if v is True and p != "unwanted":
                    out[(p, s["wtype"], s["ctype"])].add(nk)
                    out[(p, "*", s["ctype"])].add(nk)
    return out


def jaccard(a, b) -> float:
    a, b = set(map(tuple, a)), set(map(tuple, b))
    return len(a & b) / len(a | b) if a | b else 0.0


def dedupe(rels: dict, sup: dict) -> None:
    """[v7 review 1a] Relations of the same (write-type scope, check type) with IDENTICAL structure support are one
    relation: the form with the fewest components (b over b@ctx / !b), then the shorter name, is kept; the others get
    "alias_of" (and the kept one "aliases") and never become mid / upper / candidates for interventions."""
    groups = defaultdict(list)
    for k, r in rels.items():
        sp = sup.get((r["pred"], r["wtype"], r["ctype"]))
        if sp:
            groups[(r["wtype"], r["ctype"], frozenset(sp))].append(k)
    for ks in groups.values():
        if len(ks) < 2:
            continue
        ks.sort(key=lambda k: (components(rels[k]["pred"]), len(rels[k]["pred"]), k))
        for k in ks[1:]:
            rels[k]["alias_of"] = ks[0]
        rels[ks[0]]["aliases"] = ks[1:]


def analyse(records: list, params: dict = DEFAULTS) -> dict:
    add_conditions(records)
    inst = instances(records)
    rels = {}
    for (p, w, c), xs in inst.items():
        if not any(v for _, v, _ in xs):
            continue
        s = stats(xs, params)
        rels[rid(p, w, c)] = {"rid": rid(p, w, c), "pred": p, "wtype": w, "ctype": c, "stats": s,
                              "definitional": is_definitional(p, c, w), "layer": "candidate"}
    sup = supports(records)
    dedupe(rels, sup)   # [v7 review 1a]
    mid = [r for r in rels.values() if r["wtype"] != "*" and layer_allowed(r["pred"], r["wtype"], r["ctype"])
           and not r.get("alias_of") and passes(r["stats"], params)]
    for r in mid:
        r["layer"] = "mid"
    groups = defaultdict(list)
    for r in mid:
        groups[(r["pred"], r["ctype"])].append(r["rid"])
    upper = []
    for (p, c), members in groups.items():
        if len(members) < 2:
            continue
        u = rels.get(rid(p, "*", c))
        if u and not u.get("alias_of") and passes(u["stats"], params):
            u["layer"] = "upper"
            u["members"] = sorted(members)
            upper.append(u)
    for r in mid + upper:
        r["success"] = success_side(records, r)
    # [v7 review 1b] structure support of every non-alias relation (record index, node), for the scheduler's overlap check
    support = {k: sorted([ri, str(n)] for ri, n in sup[(r["pred"], r["wtype"], r["ctype"])])
               for k, r in rels.items() if not r.get("alias_of") and sup.get((r["pred"], r["wtype"], r["ctype"]))}
    return {"params": params, "n_records": len(records), "relations": rels,
            "mid": sorted(r["rid"] for r in mid), "upper": sorted(u["rid"] for u in upper), "support": support}


COND_TEXT = {"ctx_question": "tasks that ask a question", "ctx_operation": "tasks that ask for changes"}
# [v7 review 4] success-side wording at the END step, per benchmark: these defaults are AppWorld's (complete_task); other
# benchmarks replace them at start-up from their adapter (adapters/tau3.py END_HINTS via benches.py). v = {where, ans,
# nowr, wrote, top, cx, ok_last}; keys "[!]<base>", "write" (no_write_yet-like bases or when writes were seen), "*".
END_WRITE_PREDS = {"no_write_yet", "target_app_unwritten"}
END_HINTS = {
    "answer_given": lambda v: f"{v['where']}, complete_task was called without an answer ({1 - v['ans']:.0%}).",
    "!answer_given": lambda v: (f"{v['where']}, the agent returned the answer via complete_task(answer=...) "
                                f"({v['ans']:.0%})" + (f" and made no changes ({v['nowr']:.0%})."
                                                        if v["cx"] == "ctx_question" else ".")),
    "last_exec_error": lambda v: f"{v['where']}, the last call before complete_task had succeeded ({v['ok_last']:.0%}).",
    "write": lambda v: (f"{v['where']}, the agent wrote to the app(s) the task names before completing ({v['wrote']:.0%}"
                        + (f"; most often {' / '.join(v['top'])})." if v["top"] else ").")),
    "*": lambda v: (f"{v['where']}, the agent {'gave' if v['ans'] >= 0.5 else 'did not give'} an answer when completing "
                    f"({v['ans']:.0%})."),
}


def _decision(ev: dict, node) -> dict:
    """What the run did up to a decision point (complete_task node): writes made, answer given, last call failed."""
    before = [e for i, e in sorted(ev.items(), key=lambda kv: int(kv[0])) if int(i) < int(node)
              and e.get("actor", "agent") == "agent"]
    me = ev.get(node) or {}
    return {"writes": sorted({e["name"] for e in before if e.get("op") == "write"}),
            "apps": sorted({e.get("obj") or e["name"].split(".")[0] for e in before if e.get("op") == "write"}),
            "answered": bool(me.get("values")), "last_err": bool(before and before[-1].get("error") in (True, "True"))}


def success_side(records: list, rel: dict) -> str:
    """What the passing side did (type level, from the graphs): over slots of the relation's write / check type where
    the structure was absent and the check passed. Used in the plugin's note next to the instantiated violation.
    Composite predicates (12-10): the condition is named ("In passing runs of tasks that ask a question, ..."); at a
    decision point (complete_task) the hint says what passing runs did before completing (answer given, writes made)."""
    p, w = rel["pred"], rel["wtype"]
    base, neg, cx = split_pred(p)
    where = f"In passing runs of {COND_TEXT.get(cx, cx)}" if cx else "In runs where this check passed"
    cnt, n, dec = defaultdict(int), 0, []
    for r in records:
        if r["passed"] is None:
            continue
        ev = {e["i"]: e for e in r.get("events") or []}
        for s in r["slots"]:
            if s["ctype"] != rel["ctype"] or w not in ("*", s["wtype"]) or s.get("node") is None:
                continue
            if (s.get("preds") or {}).get(p) is not False or not s["passed"]:
                continue
            node = ev.get(s["node"]) or {}
            n += 1
            if s["wtype"] in DECISION_WTYPES:
                dec.append(_decision(ev, s["node"]))
            elif base in ("no_provenance", "customer_only_value"):
                for src in {x for v in (node.get("prov") or {}).values() for x in v if x.startswith("result:")}:
                    cnt[src[len("result:"):]] += 1
            elif base.startswith("no_read_"):
                o = node.get("obj") if base == "no_read_target" else base[len("no_read_"):]
                for nm in {e["name"] for i, e in ev.items() if i < s["node"] and e.get("op") == "read" and e.get("obj") == o}:
                    cnt[nm] += 1
    if not n:
        return ""
    if dec:   # decision point: what passing runs did before complete_task
        k = len(dec)
        ans = sum(d["answered"] for d in dec) / k
        nowr = sum(not d["writes"] for d in dec) / k
        apps = defaultdict(int)
        for d in dec:
            for a in d["apps"]:
                apps[a] += 1
        top = [a for a, _ in sorted(apps.items(), key=lambda kv: (-kv[1], kv[0]))[:2]]
        v = {"where": where, "ans": ans, "nowr": nowr, "wrote": 1 - nowr, "top": top, "cx": cx,
             "ok_last": sum(not d["last_err"] for d in dec) / k}
        key = ("!" if neg else "") + base   # [v7 review 4] end-step wording comes from the benchmark (END_HINTS)
        if key in END_HINTS:
            return END_HINTS[key](v)
        if base in END_WRITE_PREDS or top:
            return END_HINTS["write"](v)
        return END_HINTS["*"](v)
    top = [k for k, _ in sorted(cnt.items(), key=lambda kv: (-kv[1], kv[0]))[:2]]
    share = (max(cnt.values()) / n) if cnt else 0.0
    if base in ("no_provenance", "customer_only_value") and top:
        return f"{where}, the written values came from the results of {' / '.join(top)} ({share:.0%})."
    if base.startswith("no_read_") and top:
        return f"{where}, the agent first called {' / '.join(top)} ({share:.0%})."
    if base.startswith("lacks:"):   # data-driven source feature (discover.py); the plugin's hint states it too
        from core import CORE
        _, key, label = base.split(":", 2)
        return f"{where}, the '{key}' value came from {CORE.label_text(label)}."
    if base == "no_policy_since_turn":
        return f"{where}, the agent consulted the policy source after the customer's last message."
    if base == "repeated_failing":
        return f"{where}, the earlier tool calls had not returned errors."
    if base == "incomplete_listing":
        return f"{where}, the agent continued the listing before writing."
    return ""


def holds(rel: dict, slot: dict) -> bool:
    """Is the failure-side structure of rel present at this slot?"""
    if rel["ctype"] == "db_run":
        return slot["unwanted"] and rel["wtype"] in ("*", slot["wtype"])
    if rel["ctype"] != slot["ctype"] or rel["wtype"] not in ("*", slot["wtype"]):
        return False
    return (slot.get("preds") or {}).get(rel["pred"]) is True


def violated(records_round: list, analysis: dict, extra_rids=()) -> dict:
    """rid -> number of failed slots of this round's runs where the mid / upper relation's structure is present;
    plus "uncovered" = failed slots where none is."""
    keep = list(analysis["mid"]) + list(analysis["upper"]) + [x for x in extra_rids if x in analysis["relations"]]
    cnt = defaultdict(int)
    tasks = defaultdict(set)
    unc = 0
    for r in records_round:
        if r["passed"] is None:
            continue
        for s in r["slots"]:
            if s["passed"]:
                continue
            hit = [k for k in keep if holds(analysis["relations"][k], s)]
            for k in hit:
                cnt[k] += 1
                tasks[k].add(r["task"])
            unc += not hit
    return {"by_relation": {k: {"failed_slots": v, "tasks": len(tasks[k])} for k, v in
                            sorted(cnt.items(), key=lambda kv: -kv[1])}, "uncovered_failed_slots": unc}


def summary(a: dict, top: int = 12) -> str:
    rels = a["relations"]
    n_alias = sum(1 for r in rels.values() if r.get("alias_of"))
    lines = [f"records {a['n_records']}; candidates {len(rels)} ({n_alias} aliases, {len(rels) - n_alias} after dedupe); "
             f"mid {len(a['mid'])}; upper {len(a['upper'])}"]
    for k in a["upper"] + a["mid"][:top]:
        s = rels[k]["stats"]
        lines.append(f"  {rels[k]['layer']:5s} {k}: E {s['effect']:+.2f} fail {s['fail_true']:.2f} vs "
                     f"{s['fail_false']:.2f} (n {s['n_true']}/{s['n_false']}, tasks {s['tasks_true']}, within "
                     f"{s['within_tasks']}, LTO {s['lto']['gain']:+.2f}/{s['lto']['n_eval']})")
    return "\n".join(lines)

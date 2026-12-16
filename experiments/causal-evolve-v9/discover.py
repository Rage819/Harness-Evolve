"""Data-driven relation discovery from pass/fail contrast (draft §3 step 1-2; added 12-10).

The fixed predicate family (middleware/v6_plugin.py RunGraph.predicates) only asks pre-written questions ("was there
any source?", "was any record of type o read?"). This module finds the structure the PASSING runs share and the
failing runs lack, per write type and per argument, from the typed provenance the bottom layer stores on every slot
(slot["arg_src"]: argkey -> labels "customer" | "<read tool>" | "<read tool>=same", see RunGraph.arg_sources).

Steps (deterministic, no LLM, constants never appear: keys and tool types only):
  1. success side: for each (write type W, argument key k), the labels found in PASSED action slots. A label is a
     candidate if it appears in >= min_share of the passed slots of (W, k), in >= min_tasks distinct tasks (default 1:
     a task that never passed is compared with the other tasks' successes, draft §3; whether the relation holds
     across tasks is decided later by relations.py: failures in >= 2 tasks and leave-task-out).
  2. abstraction ladder per source R: "R=same" (same record) -> "R" (any lookup of that kind) -> "any_result" (any
     lookup) ; "customer" stands alone. For each rung, the feature "lacks:k:label" = the slot's value of k does NOT
     carry that label. Contrast = fail rate when it lacks the label - fail rate when it has it (pooled; within-task
     contrasts weighted 2x, the same weighting as relations.py).
  3. keep only what matters: on each ladder, the MOST GENERAL rung whose contrast is within `tie` of the best rung
     (a detail that can be dropped without losing the outcome difference is dropped); then keep the rungs with
     contrast >= min_effect, at most max_per_key per (W, k).
  4. write the kept features into every action slot of type W as preds["lacks:k:label"] (None when the slot has no
     value for k, e.g. a missing write): relations.py then applies the SAME filters as to every other structure
     (effect, counts, failures in >= 2 tasks, leave-task-out) and the layers; interventions confirm causality.
The returned feature list goes into the plugin data spec["src_feats"], so the plugin computes exactly these
predicates at test time, and its hint states the success side ("in runs where this call succeeded, k came from ...").
"""
from __future__ import annotations

from collections import defaultdict

DEFAULTS = {"min_share": 0.5, "min_tasks": 1, "min_passed": 4, "tie": 0.05, "min_effect": 0.10, "max_per_key": 2}


def _has(labels: list, label: str) -> bool:
    if label == "any_result":
        return any(x != "customer" for x in labels)
    return label in labels


def _slots(records: list):
    for r in records:
        if r.get("passed") is None:
            continue
        for s in r.get("slots") or []:
            if s.get("ctype") == "action" and not s.get("missing") and isinstance(s.get("arg_src"), dict):
                yield r["task"], s


def contrast(rows: list) -> tuple[float | None, int, int]:
    """rows: [(task, lacks: bool, fail: bool)] -> (weighted effect, n_lacks, n_has). Same weighting as relations.py:
    tasks with both kinds of instance contribute their within-task difference with weight 2*min(n_lacks_t, n_has_t);
    the rest enters through the pooled difference with weight = their number of lacks-instances."""
    nt = sum(1 for _, v, _ in rows if v)
    nf = len(rows) - nt
    if nt == 0 or nf == 0:
        return None, nt, nf
    pooled = (sum(f for _, v, f in rows if v) / nt) - (sum(f for _, v, f in rows if not v) / nf)
    by = defaultdict(list)
    for t, v, f in rows:
        by[t].append((v, f))
    num = den = 0.0
    mx = 0
    for t, xs in by.items():
        a = [f for v, f in xs if v]
        b = [f for v, f in xs if not v]
        if a and b:
            m = min(len(a), len(b))
            num += 2 * m * (sum(a) / len(a) - sum(b) / len(b))
            den += 2 * m
        else:
            mx += len(a)
    num += mx * pooled
    den += mx
    return (num / den if den else pooled), nt, nf


def ladder(label: str) -> list:
    if label == "customer":
        return ["customer"]
    base = label[:-5] if label.endswith("=same") else label
    return [base + "=same", base, "any_result"] if label.endswith("=same") else [base, "any_result"]


def discover(records: list, cfg: dict | None = None) -> list:
    """-> kept features [{wtype, key, label, effect, n_lacks, n_has, share_passed, tasks_passed, rung_effects}]."""
    c = {**DEFAULTS, **(cfg or {})}
    by = defaultdict(list)   # (W, k) -> [(task, labels, passed)]
    for task, s in _slots(records):
        for k, labs in s["arg_src"].items():
            by[(s["wtype"], k)].append((task, labs, bool(s["passed"])))
    feats = []
    for (w, k), xs in sorted(by.items()):
        passed = [(t, labs) for t, labs, ok in xs if ok]
        if len(passed) < c["min_passed"] or all(ok for _, _, ok in xs):
            continue
        cnt, tasks = defaultdict(int), defaultdict(set)
        for t, labs in passed:
            for lab in set(labs) | ({"any_result"} if any(x != "customer" for x in labs) else set()):
                cnt[lab] += 1
                tasks[lab].add(t)
        cands = [lab for lab in cnt if cnt[lab] / len(passed) >= c["min_share"] and len(tasks[lab]) >= c["min_tasks"]]
        seen, kept = set(), []
        covered = any(lab not in ("any_result", "customer") for lab in cands)
        for lab in sorted(cands, key=lambda x: (x == "any_result", x)):
            if lab == "any_result" and covered:
                continue   # already the top rung of the ladders of the concrete sources
            rungs = [r for r in ladder(lab) if r in cands or r == lab]
            key = tuple(rungs)
            if key in seen:
                continue
            seen.add(key)
            eff = {}
            for r in rungs:
                e, nt, nf = contrast([(t, not _has(labs, r), not ok) for t, labs, ok in xs])
                if e is not None and nt >= 1:
                    eff[r] = (e, nt, nf)
            if not eff:
                continue
            best = max(v[0] for v in eff.values())
            # most general rung within `tie` of the best (rungs are ordered specific -> general)
            pick = [r for r in rungs if r in eff and eff[r][0] >= best - c["tie"]][-1]
            e, nt, nf = eff[pick]
            if e >= c["min_effect"]:
                kept.append({"wtype": w, "key": k, "label": pick, "effect": round(e, 4), "n_lacks": nt, "n_has": nf,
                             "share_passed": round(cnt.get(pick, 0) / len(passed), 3),
                             "tasks_passed": len(tasks.get(pick, ())),
                             "rung_effects": {r: round(v[0], 4) for r, v in eff.items()}})
        uniq = {}
        for f in kept:   # the same picked rung can come from several ladders
            uniq.setdefault(f["label"], f)
        feats += sorted(uniq.values(), key=lambda f: -f["effect"])[:c["max_per_key"]]
    return dedupe(records, feats)


def dedupe(records: list, feats: list) -> list:
    """Features of one write type with the same lacks-pattern over its slots (e.g. address / email / phone all
    "lack a user-information lookup" in the same runs) are ONE structure: keep the strongest, list the others as
    aliases."""
    sig = {}
    for f in feats:
        v = []
        for r in records:
            if r.get("passed") is None:
                continue
            for s in r.get("slots") or []:
                if s.get("wtype") == f["wtype"] and s.get("ctype") == "action" and not s.get("missing"):
                    src = s.get("arg_src") or {}
                    v.append(None if f["key"] not in src else not _has(src[f["key"]], f["label"]))
        sig.setdefault((f["wtype"], tuple(v)), []).append(f)
    out = []
    for fs in sig.values():
        fs = sorted(fs, key=lambda f: (-f["effect"], f["key"]))
        top = dict(fs[0])
        top["aliases"] = [f"{f['key']}:{f['label']}" for f in fs[1:]]
        out.append(top)
    return sorted(out, key=lambda f: (f["wtype"], -f["effect"]))


def apply(records: list, feats: list) -> None:
    """Write preds["lacks:k:label"] into every action slot of the feature's write type (None = not applicable)."""
    from_w = defaultdict(list)
    for f in feats:
        from_w[f["wtype"]].append(f)
    for r in records:
        for s in r.get("slots") or []:
            fs = from_w.get(s.get("wtype"))
            if not fs:
                continue
            src = s.get("arg_src") if isinstance(s.get("arg_src"), dict) else {}
            preds = s.setdefault("preds", {})
            for f in fs:
                name = f"lacks:{f['key']}:{f['label']}"
                if s.get("missing") or f["key"] not in src:
                    preds[name] = None
                else:
                    preds[name] = not _has(src[f["key"]], f["label"])


def augment(records: list, cfg: dict | None = None) -> list:
    """discover + apply; returns the feature list for the plugin data (spec["src_feats"])."""
    feats = discover(records, cfg)
    apply(records, feats)
    return feats


def spec_feats(feats: list) -> list:
    """The minimal form the plugin needs."""
    return [{"wtype": f["wtype"], "key": f["key"], "label": f["label"]} for f in feats]

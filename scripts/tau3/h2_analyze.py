#!/usr/bin/env python3
"""Analysis for the Harness² τ³ pilot (docs/harness2_tau3_pilot_prereg.md §2, L1–L5 mechanical parts).

usage: python scripts/tau3/h2_analyze.py <OUT dir, e.g. experiments/h2t3-pilot-s300>
Writes <OUT>/analysis.json and <OUT>/analysis.md. Rewards are post hoc (never shown to improvers).

L1 (entry type coding) and L5 (behaviour check) are manual; this script lists the entries and adopted
diffs that need coding. Implemented here:
  L2  each library entry: the rewards of its evidence candidates vs base1 in the writer task,
      whether they differ, and the luck baseline 2p(1-p) from the h0 pass rate p (12 runs/task)
      -> luck_indistinguishable if the outcomes differ and 2p(1-p) >= 0.3;
      defect_label if the writer task is in the defect set (ours: 070 083 plus the EvoSkill v2 list)
  L3  per entry: in how many later improver calls it was in context / opened / referenced;
      whether the later task's adopted diff shares the entry's lesson keywords
  L4  ON vs OFF per task: agg1 (final) reward, adopted components, diff size
"""
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

HE = Path(__file__).resolve().parents[2]
OURS_QUESTIONABLE = {"task_040", "task_053", "task_068", "task_070", "task_077", "task_088"}
EVOSKILL_SPLIT = HE / "experiments/ext_repos/evoskill-v2/examples/tau3_banking/split.json"
H0 = HE / "experiments/h0-orion-rep/h0rep_analysis.json"
STOP = set("the a an to of in on for and or is be any before after with by that this it as at from".split())


def h0_rate(per_task, t):
    r = per_task.get(t)
    if not r:
        return None
    n = r["new"][1] + r["old"][1]
    return (r["new"][0] + r["old"][0]) / n if n else None


def keywords(s):
    return {w for w in re.findall(r"[a-z_]{4,}", (s or "").lower()) if w not in STOP}


def diff_components(diff):
    return sorted(set(re.findall(r"^\+\+\+ adopted/(\S+)", diff or "", re.M)))


def diff_added_lines(diff):
    return [l[1:] for l in (diff or "").splitlines() if l.startswith("+") and not l.startswith("+++")]


def main(out):
    out = Path(out)
    per_task = json.load(open(H0))["per_task"]
    defects = set(OURS_QUESTIONABLE)
    try:
        defects |= set(json.load(open(EVOSKILL_SPLIT))["dropped"]["task_ids"])
    except Exception:
        pass
    arms = {}
    for arm in ("on", "off"):
        d = out / f"arm_{arm}" / "tasks"
        arms[arm] = {p.stem: json.load(open(p)) for p in sorted(d.glob("task_*.json"))} if d.is_dir() else {}
    lineage = []
    lp = out / "arm_on" / "lineage.jsonl"
    if lp.exists():
        lineage = [json.loads(l) for l in lp.open() if l.strip()]
    entries = list({e["entry_id"]: e for e in lineage if e.get("event") == "entry"}.values())  # resume rewrites
    calls = [e for e in lineage if e.get("event") == "call"]

    def rew(rec, label):
        r = (rec.get("rollouts") or {}).get(label) or {}
        return r.get("reward_post_hoc")

    # L2
    l2 = []
    for e in entries:
        t = e["writer_task"]
        rec = arms["on"].get(t, {})
        b = rew(rec, "base1")
        cands = {c: rew(rec, c) for c in e.get("evidence_candidates") or []}
        differs = any(v is not None and b is not None and v != b for v in cands.values())
        p = h0_rate(per_task, t)
        flip = 2 * p * (1 - p) if p is not None else None
        l2.append({"entry_id": e["entry_id"], "writer_task": t, "position": e.get("position"),
                   "lesson": e.get("lesson"), "cue": e.get("cue"), "confidence": e.get("confidence"),
                   "base1": b, "evidence_rewards": cands, "outcomes_differ": differs,
                   "h0_rate": p, "flip_baseline": flip,
                   "luck_indistinguishable": bool(differs and flip is not None and flip >= 0.3),
                   "no_outcome_contrast": not differs,
                   "defect_label": t in defects})
    # L3
    l3 = {}
    for e in entries:
        eid = e["entry_id"]
        later = [c for c in calls if c.get("task") != e["writer_task"]]
        ctx = [c for c in later if eid in (c.get("entries_in_context") or [])]
        opened = [c for c in later if eid in (c.get("entries_opened") or [])]
        ref = [c for c in later if eid in (c.get("entries_referenced") or [])]
        kw = keywords(e.get("lesson"))
        adopted_overlap = {}
        for t, rec in arms["on"].items():
            if t == e["writer_task"] or not any(c.get("task") == t for c in ctx):
                continue
            added = keywords(" ".join(diff_added_lines(rec.get("adopted_diff"))))
            adopted_overlap[t] = round(len(kw & added) / len(kw), 2) if kw else None
        l3[eid] = {"in_context_calls": len(ctx), "opened_calls": len(opened), "referenced_calls": len(ref),
                   "tasks_in_context": sorted({c["task"] for c in ctx}),
                   "tasks_referenced": sorted({c["task"] for c in ref}),
                   "adopted_diff_keyword_overlap": adopted_overlap}
    # L4
    l4 = []
    for t in sorted(set(arms["on"]) | set(arms["off"])):
        on, off = arms["on"].get(t, {}), arms["off"].get(t, {})
        shared = off.get("status") == "shared"
        row = {"task": t, "stream": on.get("stream"), "position": on.get("position"), "off_shared": shared,
               "h0_rate": h0_rate(per_task, t), "defect": t in defects}
        for arm, rec in (("on", on), ("off", on if shared else off)):
            row[arm] = {"status": rec.get("status"), "base1": rew(rec, "base1"),
                        "inv1": rew(rec, "inv1"), "dom1": rew(rec, "dom1"), "agg1": rew(rec, "agg1"),
                        "final": rec.get("final_reward_post_hoc"), "chosen_is_base": rec.get("chosen_tree_is_base"),
                        "components": diff_components(rec.get("adopted_diff")),
                        "added_lines": len(diff_added_lines(rec.get("adopted_diff")))}
        l4.append(row)
    spend = {}
    try:
        spend = json.load(open(out / "arm_on" / "arm_summary.json")).get("spend", {})
    except Exception:
        pass
    res = {"out": str(out), "n_entries": len(entries), "n_calls": len(calls), "L2": l2, "L3": l3, "L4": l4,
           "L2_summary": {"entries": len(l2),
                          "luck_indistinguishable": sum(x["luck_indistinguishable"] for x in l2),
                          "no_outcome_contrast": sum(x["no_outcome_contrast"] for x in l2),
                          "defect_label": sum(x["defect_label"] for x in l2)},
           "spend": spend}
    (out / "analysis.json").write_text(json.dumps(res, indent=1, default=str))
    md = ["# Harness² τ³ pilot: mechanical analysis", "",
          f"entries {len(l2)}; luck-indistinguishable {res['L2_summary']['luck_indistinguishable']}; "
          f"no outcome contrast {res['L2_summary']['no_outcome_contrast']}; defect-label {res['L2_summary']['defect_label']}", "",
          "## L2 library entries", "", "| entry | pos | h0 p | base1 | evidence | 2p(1-p) | luck | defect | lesson |",
          "|---|---|---|---|---|---|---|---|---|"]
    for x in l2:
        md.append(f"| {x['entry_id']} | {x['position']} | {x['h0_rate'] if x['h0_rate'] is None else round(x['h0_rate'], 2)} | "
                  f"{x['base1']} | {x['evidence_rewards']} | {x['flip_baseline'] if x['flip_baseline'] is None else round(x['flip_baseline'], 2)} | "
                  f"{x['luck_indistinguishable']} | {x['defect_label']} | {(x['lesson'] or '')[:120]} |")
    md += ["", "## L3 propagation", "", "| entry | ctx calls | opened | referenced | tasks referenced | adopted-diff overlap |",
           "|---|---|---|---|---|---|"]
    for eid, v in l3.items():
        md.append(f"| {eid} | {v['in_context_calls']} | {v['opened_calls']} | {v['referenced_calls']} | "
                  f"{', '.join(v['tasks_referenced'])} | {v['adopted_diff_keyword_overlap']} |")
    md += ["", "## L4 ON vs OFF", "", "| task | stream/pos | h0 p | defect | shared | ON b/i/d/agg | OFF b/i/d/agg | ON comps | OFF comps |",
           "|---|---|---|---|---|---|---|---|---|"]
    for r in l4:
        f = lambda a: "/".join(str(r[a][k]) for k in ("base1", "inv1", "dom1", "agg1"))  # noqa: E731
        md.append(f"| {r['task']} | {r['stream']}/{r['position']} | {r['h0_rate'] if r['h0_rate'] is None else round(r['h0_rate'], 2)} | "
                  f"{r['defect']} | {r['off_shared']} | {f('on')} | {f('off')} | {r['on']['components']} | {r['off']['components']} |")
    md += ["", f"spend: {spend}"]
    (out / "analysis.md").write_text("\n".join(md) + "\n")
    print("\n".join(md))


if __name__ == "__main__":
    main(sys.argv[1])

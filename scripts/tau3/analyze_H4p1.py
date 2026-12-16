"""H4 Pilot 1 metrics and pre-registered decisions (docs/tau3_H4_pilot1_prereg.md sections 4 and 6).

Input: <dir>/annotations.jsonl (+ retest.jsonl, sample.json, usage.jsonl) from annotate_failures.py.
Usage: analyze_H4p1.py experiments/tau3-H4p1 [--boot 10000] [--seed 20261112] [--out FILE]
"""
import argparse
import json
import random
import statistics as st
from collections import Counter, defaultdict
from pathlib import Path

RECOV_TYPES = {"S1", "S2", "S3", "S4", "S5"}


def load(p):
    return [json.loads(l) for l in open(p) if l.strip()] if p.exists() else []


def cluster_boot(items, stat, boot, rng):
    """Task-clustered bootstrap of stat(list_of_items)."""
    by = defaultdict(list)
    for it in items:
        by[it["task_id"]].append(it)
    tasks = sorted(by)
    vals = []
    for _ in range(boot):
        smp = [x for _ in tasks for x in by[rng.choice(tasks)]]
        v = stat(smp)
        if v is not None:
            vals.append(v)
    vals.sort()
    return [vals[int(.025 * (len(vals) - 1))], vals[int(.975 * (len(vals) - 1))]] if vals else None


def kappa(a, b):
    n = len(a)
    if not n:
        return None
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(a) | set(b)) / (n * n)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=20261112)
    ap.add_argument("--out")
    ap.add_argument("--exclude-cause", default="R9", help="'not the agent's fault' category (R9 on tau3, C9 on ScienceWorld)")
    args = ap.parse_args()
    d = Path(args.dir)
    rng = random.Random(args.seed)
    ann = load(d / "annotations.jsonl")
    res = {"n_failures_annotated": len(ann)}
    usable = [a for a in ann if a.get("annotatable") and a.get("root_cause") != args.exclude_cause]
    res["excluded"] = {"unannotatable": sum(not a.get("annotatable") for a in ann),
                       "R9": sum(a.get("root_cause") == args.exclude_cause for a in ann if a.get("annotatable"))}
    res["R9_share"] = res["excluded"]["R9"] / max(1, sum(bool(a.get("annotatable")) for a in ann))
    res["n_usable"] = len(usable)
    res["truncated_items"] = sum(bool(a.get("truncated_msgs")) for a in ann)
    res["phaseA_dropped_quotes"] = sum(a.get("phaseA_bad_quotes", 0) for a in ann)

    def p1(xs):
        return sum(x["recoverable"] for x in xs) / len(xs) if xs else None

    def pcp(xs):
        return sum((not x["recoverable"]) and x["checkpoint_window"] for x in xs) / len(xs) if xs else None

    res["P1"] = {"value": p1(usable), "ci95": cluster_boot(usable, p1, args.boot, rng)}  # = level 1+2 (S1-S5)

    def share(key):
        return lambda xs: sum(bool(x.get(key)) for x in xs) / len(xs) if xs else None
    res["P1_levels"] = {"L1_env_error": {"value": share("recoverable_L1")(usable),
                                         "ci95": cluster_boot(usable, share("recoverable_L1"), args.boot, rng)},
                        "L12_plus_visible_inconsistency": res["P1"],
                        "L123_plus_revealing_checkpoint": {"value": share("recoverable_L3")(usable),
                                                           "ci95": cluster_boot(usable, share("recoverable_L3"), args.boot, rng)}}
    rec = [a for a in usable if a["recoverable"]]
    res["P1_cp"] = {"value": pcp(usable), "ci95": cluster_boot(usable, pcp, args.boot, rng)}
    res["lock_rule_counts"] = dict(Counter(a["lock_rule"] for a in usable))
    res["root_cause_counts"] = dict(Counter(a["root_cause"] for a in usable))
    res["signal_type_counts_recoverable"] = dict(Counter(a["signal_type"] for a in rec))
    table = defaultdict(Counter)
    for a in rec:
        table[a["signal_type"]][a["root_cause"]] += 1
    res["table_signal_x_rootcause_recoverable"] = {s: dict(c) for s, c in table.items()}
    big_rc = {rc for rc, n in Counter(a["root_cause"] for a in rec).items() if n >= 3}
    shared = {s: sorted(rc for rc, n in c.items() if rc in big_rc and n >= 3) for s, c in table.items()}
    shared = {s: rcs for s, rcs in shared.items() if len(rcs) >= 2}
    covered = [a for a in rec if a["signal_type"] in shared and a["root_cause"] in shared[a["signal_type"]]]
    res["P2"] = {"shared_signal_types": shared, "value": len(covered) / len(rec) if rec else None,
                 "n_recoverable": len(rec)}
    # Q2 actionability: among L12-recoverable failures, is the corrective action generic, and shared across causes?
    gen = [a for a in rec if a.get("generic_executable")]
    ca_tab = defaultdict(Counter)
    for a in gen:
        ca_tab[a["corrective_action"]][a["root_cause"]] += 1
    big_rc_g = {rc for rc, n in Counter(a["root_cause"] for a in gen).items() if n >= 3}
    shared_ca = {ca: sorted(rc for rc, n in c.items() if rc in big_rc_g and n >= 3) for ca, c in ca_tab.items()}
    shared_ca = {ca: rcs for ca, rcs in shared_ca.items() if len(rcs) >= 2}
    gen_shared = [a for a in gen if a["corrective_action"] in shared_ca and a["root_cause"] in shared_ca[a["corrective_action"]]]
    res["Q2"] = {"generic_share_of_recoverable": len(gen) / len(rec) if rec else None,
                 "shared_corrective_actions": shared_ca,
                 "generic_and_shared_share_of_recoverable": len(gen_shared) / len(rec) if rec else None,
                 "table_action_x_rootcause_generic": {k: dict(v) for k, v in ca_tab.items()},
                 "corrective_action_counts_all": dict(Counter(a.get("corrective_action") for a in usable))}
    # per-task root-cause distribution (input to Notion experiment B grouping)
    per_task = {}
    for t in sorted({a["task_id"] for a in usable}):
        c = Counter(a["root_cause"] for a in usable if a["task_id"] == t)
        top, n = c.most_common(1)[0]
        per_task[t] = {"n_fail": sum(c.values()), "dist": dict(c), "dominant": top, "dominant_share": n / sum(c.values())}
    res["per_task_root_causes"] = per_task
    res["reversible_nongold_writes_total"] = sum(a.get("reversible_nongold_writes", 0) for a in usable)
    # P3: same task, >= 2 failures, different root causes
    by = defaultdict(list)
    for a in usable:
        by[a["task_id"]].append(a["root_cause"])
    multi = {t: v for t, v in by.items() if len(v) >= 2}
    res["P3_same_task_diff_cause"] = {"tasks_with_2plus": len(multi),
                                      "share_with_differing_causes": (sum(len(set(v)) > 1 for v in multi.values()) / len(multi)) if multi else None}
    # P1-w: window length in messages from the signal to the lock step
    if rec:
        w = [a["t_lock"] - a["t_signal"] for a in rec]
        res["P1_window_msgs"] = {"median": st.median(w), "min": min(w), "max": max(w)}
    # agreement with retest
    rt = {r["key"]: r for r in load(d / "retest.jsonl")}
    both = [(a, rt[a["key"]]) for a in ann if a["key"] in rt and a.get("annotatable") and rt[a["key"]].get("annotatable")]
    if both:
        res["agreement"] = {"n": len(both),
                            "root_cause_kappa": kappa([x["root_cause"] for x, _ in both], [y["root_cause"] for _, y in both]),
                            "recoverable_agreement": sum(x["recoverable"] == y["recoverable"] for x, y in both) / len(both)}
    u = load(d / "usage.jsonl")
    res["usage"] = {"calls": len(u), "input": sum(x["input"] for x in u), "output": sum(x["output"] for x in u),
                    "usd": round(sum(x["usd"] for x in u), 4), "calls_over_100k": sum(x["input"] > 100_000 for x in u)}
    # pre-registered decisions (section 6)
    dec = {}
    ag = res.get("agreement")
    dec["annotation_reliable"] = (None if not ag else
                                  bool(ag["recoverable_agreement"] >= 0.7 and (ag["root_cause_kappa"] or 0) >= 0.4))
    v = res["P1"]["value"]
    dec["P1"] = None if v is None else ("premise_fails" if v < .20 else "partial" if v < .40 else "holds")
    v3 = res["P1_levels"]["L123_plus_revealing_checkpoint"]["value"]
    dec["weak_Y_only_via_checkpoints"] = bool(v is not None and v < .20 and v3 is not None and v3 >= .40)
    q2 = res["Q2"]
    dec["Q2"] = (None if q2["generic_share_of_recoverable"] is None else
                 "holds" if q2["generic_share_of_recoverable"] >= .5 and q2["shared_corrective_actions"] else "fails")
    p2 = res["P2"]["value"]
    dec["P2_Q1"] = None if p2 is None else ("convergence_holds" if shared and p2 >= 1 / 3 else "signals_cause_specific")
    dec["P1cp_ge_P1"] = (res["P1_cp"]["value"] is not None and v is not None and res["P1_cp"]["value"] >= v)
    dec["R9_needs_manual_review"] = res["R9_share"] > 0.10
    res["decisions"] = dec
    print(json.dumps(res, indent=1, ensure_ascii=False))
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()

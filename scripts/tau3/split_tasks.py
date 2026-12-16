"""Stratified three-way split of the 97 τ³-Banking tasks: evolution / diagnostic / final test.

Uses only the task definitions (tasks.json), never any run outcome. Stratum = business topic, derived from the
gold write actions by the first matching rule below (tasks have no family label; `purpose` is just the id).
Within each stratum the order is shuffled with a fixed seed; then tasks are dealt one at a time, stratum by
stratum, to the split furthest below its target share, so every split gets a proportional slice of every topic
and the sizes come out exactly as requested.

Usage: split_tasks.py [--tasks .../banking_knowledge/tasks.json] [--sizes 30 35 32] [--seed 20261112] [--out FILE]
"""
import argparse
import json
import random
from collections import OrderedDict

RULES = OrderedDict([  # first match wins; patterns are substrings of gold action / discoverable tool names
    ("credit_limit", ["credit_limit_increase"]),
    ("card_closure", ["credit_card_closure_reason", "close_credit_card_account"]),
    ("debit_card", ["debit_card", "debit_dispute"]),
    ("cc_dispute", ["file_credit_card_transaction_dispute", "order_replacement_credit_card", "get_card_last_4_digits",
                    "get_user_dispute_history"]),
    ("cashback_dispute", ["submit_cash_back_dispute", "update_transaction_rewards"]),
    ("account_credit", ["apply_savings_account_credit", "apply_checking_account_credit",
                        "interest_discrepancy", "apply_statement_credit"]),
    ("open_close_account", ["open_bank_account", "close_bank_account", "deposit_check"]),
    ("card_application", ["apply_for_credit_card"]),
    ("referral", ["submit_referral", "get_referral_link"]),
    ("transfer", ["transfer_to_human", "human_agent_transfer", "credit_bureau_incident"]),
])
DEFAULT_TASKS = "/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau2-bench/data/tau2/domains/banking_knowledge/tasks.json"


def action_names(task):
    out = []
    for a in (task.get("evaluation_criteria") or {}).get("actions") or []:
        args = a.get("arguments") or {}
        out.append(a["name"])
        for k in ("agent_tool_name", "discoverable_tool_name"):
            if args.get(k):
                out.append(str(args[k]))
    return out


def stratum(task):
    names = action_names(task)
    for s, pats in RULES.items():
        if any(p in n for n in names for p in pats):
            return s
    return "other"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", default=DEFAULT_TASKS)
    ap.add_argument("--sizes", type=int, nargs=3, default=[30, 35, 32], metavar=("EVOL", "DIAG", "TEST"))
    ap.add_argument("--seed", type=int, default=20261112)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    tasks = json.load(open(args.tasks))
    if sum(args.sizes) != len(tasks):
        raise SystemExit(f"sizes {args.sizes} do not add up to {len(tasks)} tasks")
    names = ["evolution", "diagnostic", "test"]
    target = dict(zip(names, args.sizes))
    by = OrderedDict()
    for t in sorted(tasks, key=lambda x: x["id"]):
        by.setdefault(stratum(t), []).append(t["id"])
    rng = random.Random(args.seed)
    for ids in by.values():
        rng.shuffle(ids)
    split = {n: [] for n in names}
    dealt = 0
    for s in sorted(by, key=lambda k: (-len(by[k]), k)):
        for tid in by[s]:
            dealt += 1
            # the split with the largest deficit against its target share after this many tasks
            n = max(names, key=lambda n: (target[n] * dealt / len(tasks) - len(split[n]),
                                          target[n] - len(split[n]), -names.index(n)))
            if len(split[n]) >= target[n]:
                n = next(m for m in names if len(split[m]) < target[m])
            split[n].append(tid)
    strata = {s: len(ids) for s, ids in by.items()}
    table = {s: {n: sum(1 for t in split[n] if t in set(by[s])) for n in names} for s in by}
    out = {"seed": args.seed, "sizes": target, "rules": RULES, "strata_sizes": strata,
           "strata_by_split": table, "stratum_of": {t: s for s, ids in by.items() for t in ids},
           **{n: sorted(split[n]) for n in names}}
    text = json.dumps(out, indent=1)
    if args.out:
        open(args.out, "w").write(text + "\n")
    print(json.dumps({"strata_by_split": table, "sizes": {n: len(split[n]) for n in names}}, indent=1))


if __name__ == "__main__":
    main()

"""Every $ / % / bare number in each F fact must appear verbatim in the cited document (PREREG §3). $0."""
import json, re, sys
sys.path.insert(0, 'rt'); import present as P
DOCS = "/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau2-bench/data/tau2/domains/banking_knowledge/documents"
bad = 0
for acct, facts in P.FACTS:
    for fact, src in facts:
        if src is None:
            print(f"  [no source] {acct}: {fact}"); continue
        c = json.load(open(f"{DOCS}/doc_checking_accounts_{src}.json"))["content"]
        for tok in re.findall(r"\$[\d,]+(?:\.\d+)?|\d+(?:\.\d+)?%|\b\d+\b", fact):
            if tok not in c:
                bad += 1; print(f"  MISSING {tok!r} in {src}: {acct}: {fact}")
print("F body chars", len(P.F_BODY), "| facts with missing numbers:", bad)
print(P.F_BODY)

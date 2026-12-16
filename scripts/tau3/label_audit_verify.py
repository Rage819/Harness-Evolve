"""Verbatim check of every quote in experiments/tau3-v2/label_audit/out/*.json (docs/label_audit_all_prereg.md §5).
Whitespace-normalised substring match against the cited doc's title+content (or tools.py for doc_id 'tools.py');
also checks that scenario facts appear in the task's user scenario. CPU, $0."""
import json, re, glob
from pathlib import Path
HE = Path(__file__).resolve().parents[2]
DOCS = Path("/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau2-bench/data/tau2/domains/banking_knowledge/documents")
TOOLS = Path("/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau2-bench/src/tau2/domains/banking_knowledge/tools.py").read_text()
DB = Path("/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau2-bench/data/tau2/domains/banking_knowledge/db.json").read_text()
TASKS = {t["id"]: t for t in json.load(open("/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau2-bench/data/tau2/domains/banking_knowledge/tasks.json"))}
n = lambda s: re.sub(r"\s+", " ", str(s or "")).strip().strip('"').strip()
strip_md = lambda s: re.sub(r"[*`_|]", "", n(s))


def main():
    rep = {}
    for f in sorted(glob.glob(str(HE / "experiments/tau3-v2/label_audit/out/*.json"))):
        a = json.load(open(f)); t = a["task"]; scen = n(TASKS[t]["user_scenario"]["instructions"])
        res = []
        for c in a.get("chain", []):
            q, d = c.get("quote"), c.get("doc_id")
            if d == "tools.py":
                src = n(TOOLS)
            else:
                p = DOCS / f"{d}.json"
                src = n(json.load(open(p))["title"] + " " + json.load(open(p))["content"]) if p.exists() else None
            qok = None if not q else (src is not None and (n(q) in src or strip_md(q) in strip_md(src)))
            fs, fact = c.get("fact_source"), c.get("fact")
            fok = None
            if fs == "scenario" and fact:
                fok = n(fact) in scen or strip_md(fact) in strip_md(scen)
            elif fs == "DB" and fact:
                fok = all(tok in DB for tok in re.findall(r"[A-Za-z0-9_.$-]{4,}", str(fact))[:6])
            res.append({"class": c.get("class"), "doc_id": d, "quote_ok": qok, "fact_ok": fok, "doc_exists": d == "tools.py" or (DOCS / f"{d}.json").exists()})
        rep[t] = {"label": a.get("label"), "classes": [c.get("class") for c in a.get("chain", [])],
                  "n_quotes": sum(r["quote_ok"] is not None for r in res), "bad_quotes": [i for i, r in enumerate(res) if r["quote_ok"] is False],
                  "bad_facts": [i for i, r in enumerate(res) if r["fact_ok"] is False], "missing_docs": [i for i, r in enumerate(res) if not r["doc_exists"]]}
    json.dump(rep, open(HE / "experiments/tau3-v2/label_audit/verify.json", "w"), indent=1, ensure_ascii=False)
    for t, r in rep.items():
        print(t, r["label"], r["classes"], "quotes", r["n_quotes"], "bad_q", r["bad_quotes"], "bad_f", r["bad_facts"], "missing", r["missing_docs"])


if __name__ == "__main__":
    main()

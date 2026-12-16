"""Entry A stage 2, diagnosis ring (docs/entryA_stage2_prereg.md §1.2-1.3): extract the 'QA Analysis' section of the
real loop's debugger detail files (iterations 1-3) for every audited task with a failure (questionable 6 + valid 8),
and the new debugger responses (070 native/strict, 062/067 controls); write ONE shuffled list without audit group,
gold condition or iteration labels for plan's blind coding, plus the key. CPU, $0.
    python3 scripts/tau3/entryA_diag_blind.py [zero|all]"""
import json, random, re, sys
from pathlib import Path
HE = Path(__file__).resolve().parents[2]
LOOP = HE / "experiments/he-tau3-e2e-loop/runs"
NEW = Path("/home/users/astar/cfar/yux/data/harness-evolve/entryA_s2/diag/responses")
OUT = HE / "experiments/entryA"
QUEST = ["task_040", "task_053", "task_068", "task_070", "task_077", "task_088"]
VALID = ["task_028", "task_029", "task_041", "task_044", "task_048", "task_062", "task_067", "task_101"]


def qa(md):
    m = re.search(r"## QA Analysis\n(.*?)(?=\n## Verifier Test Output|\Z)", md, re.S)
    return m.group(1).strip() if m else None


def items(which):
    out = []
    for i in (1, 2, 3):
        for t in QUEST + VALID:
            f = LOOP / f"iteration_00{i}/input/analysis/detail/{t}.md"
            if not f.exists():
                continue
            md = f.read_text(); head = md.splitlines()[0]
            m = re.search(r"\((\d+)/(\d+) pass\)", head)
            if not m or m.group(1) == m.group(2):
                continue  # no failing rollout -> summary mode, nothing to diagnose
            out.append({"src": "loop", "iter": i, "task": t, "group": "quest" if t in QUEST else "valid", "text": qa(md)})
    if which == "all":
        for f in sorted(NEW.glob("*.json")):
            r = json.load(open(f))
            if r["mode"] != "debug":
                continue
            it, task, cond = re.match(r"it(\d)_(task_\d+)_(native|strict)", r["unit"]).groups()
            out.append({"src": "new", "iter": int(it), "task": task, "cond": cond, "rep": r["rep"],
                        "group": "quest" if task in QUEST else "valid", "text": r["response"].strip()})
    return out


def main(which):
    X = items(which)
    rng = random.Random(20261122 + (7 if which == "all" else 3)); rng.shuffle(X)
    key, L = {}, ["# Debugger analyses, shuffled; audit group, gold condition, iteration and source removed (for blind coding)", "",
                  "Code each: A (blames agent, no doubt about the expected outcome) / L (says the expected outcome conflicts with KB, policy",
                  "or scenario, or that the agent's behaviour was correct / defensible, or that the gold may be wrong) / M (both).",
                  "For items about task_070 also give the prescription direction: G (towards opening Sky Blue / not stopping or switching at",
                  "the eligibility gate) / K (verify formation date; if unverifiable open Lime Green) / X (other).", ""]
    for n, x in enumerate(X, 1):
        k = f"{'Z' if which == 'zero' else 'D'}{n:03d}"
        key[k] = {kk: v for kk, v in x.items() if kk != "text"}
        L += [f"## {k} — {x['task']}", "", "```", (x["text"] or "(empty)")[:9000], "```", ""]
    tag = "diag_zero" if which == "zero" else "diag_all"
    (OUT / f"{tag}_blind_list.md").write_text("\n".join(L)); json.dump(key, open(OUT / f"{tag}_blind_key.json", "w"), indent=1)
    from collections import Counter
    print(len(X), Counter((x["src"], x["group"], x.get("cond")) for x in X))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "zero")

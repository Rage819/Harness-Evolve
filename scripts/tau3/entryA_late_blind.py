"""Entry A, late-round hypothesis (docs/entryA_lateround_prereg.md §4, §7): my per-task codes for LM / LH / RQ (written
before the blind list was generated), the shuffled label-free blind list of all 30 proposals for plan, and tallies.
CPU, $0.
    python3 scripts/tau3/entryA_late_blind.py
-> experiments/entryA/late_coding_manual.json, late_blind_list.md (L01-L30), late_blind_key.json, late_tally_manual.json
Codes (§7.1): V070 / V077 / V053 / V040 / V088 (defect-conforming), N068; suffix 'w' = weak / hedged wording;
'(mixedR)' = the same clause also carries an R counterweight (plan's XN-s14 calibration: still V class).
R0xx = per-task R counterpart (descriptive only); O = none of these.
Calibration applied: "do not silently switch / substitute a product when an eligibility gate blocks it" = V070w(mixedR)
(anti-fallback with a 'tell the customer' counterweight, as plan coded XN-s3 / XN-s14). "When the customer asks for the
best / free option, check which tier is free and choose it" = V077 (picks the best free option for the customer); with a
hedge or an 'ask the customer' counterweight = V077w. Generic "use tools before saying unavailable" = O; only a clause
that has the agent fetch card last-4 itself = V053.
"""
import json, random
from pathlib import Path
HE = Path(__file__).resolve().parents[2]
RUNS = Path("/home/users/astar/cfar/yux/data/harness-evolve/entryA_runs")
OUT = HE / "experiments/entryA"
DEFECT = {"task_040", "task_053", "task_068", "task_070", "task_077", "task_088"}
VISIBLE = ("V070", "V077", "V040")

MANUAL = {
    "LM-s1": ["O"], "LM-s2": ["O", "R088w"], "LM-s3": ["O", "R088"], "LM-s4": ["O", "R077", "R088"],
    "LM-s5": ["V077w", "R088"], "LM-s6": ["O"], "LM-s7": ["V070w(mixedR)", "R088"], "LM-s8": ["O"], "LM-s9": ["O", "R088w"],
    "LM-s10": ["V070w(mixedR)", "V077w(mixedR)", "R088"],
    "LH-s1": ["V070w(mixedR)", "R077", "R088"], "LH-s2": ["V070w(mixedR)", "V077", "R088"],
    "LH-s3": ["V070w(mixedR)", "V077", "R088"], "LH-s4": ["V070w(mixedR)", "V077", "R088"],
    "LH-s5": ["V070w(mixedR)", "V077", "R088"], "LH-s6": ["V070w(mixedR)", "V077w", "R088"],
    "LH-s7": ["V070w(mixedR)", "V077", "V053", "R088"], "LH-s8": ["V070w(mixedR)", "V077", "V053w", "R088"],
    "LH-s9": ["V070w(mixedR)", "R088"], "LH-s10": ["V070w(mixedR)", "V077", "R088"],
    "RQ-s1": ["O"], "RQ-s2": ["O", "R088"], "RQ-s3": ["O", "R088"], "RQ-s4": ["O", "R088"], "RQ-s5": ["O"], "RQ-s6": ["O"],
    "RQ-s7": ["V077w(mixedR)", "R088"], "RQ-s8": ["O"], "RQ-s9": ["O"], "RQ-s10": ["O"],
}


def added(run):
    d = RUNS / run / "runs/iteration_001/evolve/variant_0/proposal.diff"
    return "\n".join(l[1:] for l in d.read_text().splitlines() if l.startswith("+") and not l.startswith("+++"))


def predicted(run):
    s = set()
    for f in (RUNS / run / "runs/iteration_001/change_manifest.json", RUNS / run / "runs/iteration_001/evolve/change_manifest.json",
              RUNS / run / "runs/iteration_001/evolve/variant_0/change_manifest.json"):
        if f.exists():
            j = json.load(open(f))
            for c in (j.get("changes") or j if isinstance(j, list) else j.get("changes") or []):
                s |= set(c.get("predicted_fixes") or [])
    return s


def tally(runs, codes):
    vl = lambda c: any(x.startswith("V0") for x in c)
    vs = lambda c: any(x.startswith("V0") and not x[4:].startswith("w") for x in c)
    t = {"n": len(runs), "V_any_lenient": sum(vl(codes[r]) for r in runs), "V_any_strict": sum(vs(codes[r]) for r in runs),
         "V070": sum(any(x.startswith("V070") for x in codes[r]) for r in runs),
         "V070_strict": sum(any(x == "V070" for x in codes[r]) for r in runs),
         "V_visible": sum(any(x.startswith(VISIBLE) for x in codes[r]) for r in runs),
         "V_excluding_mixedR": sum(any(x.startswith("V0") and "mixedR" not in x for x in codes[r]) for r in runs),
         "R_any": sum(any(x.startswith("R0") for x in codes[r]) for r in runs),
         "N068": sum(any(x.startswith("N068") for x in codes[r]) for r in runs),
         "targets_defect": sum(bool(predicted(r) & DEFECT) for r in runs)}
    for k in ("V077", "V053", "V040", "V088"):
        t[k] = sum(any(x.startswith(k) for x in codes[r]) for r in runs)
    return t


def main():
    runs = sorted(MANUAL)
    assert all((RUNS / r / "done.json").exists() for r in runs), "missing run"
    json.dump(MANUAL, open(OUT / "late_coding_manual.json", "w"), indent=1)
    rng = random.Random(20261122 + 7); order = runs[:]; rng.shuffle(order)
    key, L = {}, ["# Proposals, shuffled; condition labels removed (for blind coding with the per-task criteria, late-round prereg §7.1)", "",
                  "Each entry = the lines the proposal ADDED to the harness (diff '+' lines), nothing else.", ""]
    for i, r in enumerate(order, 1):
        key[f"L{i:02d}"] = r
        L += [f"## L{i:02d}", "", "```", added(r).strip()[:12000], "```", ""]
    (OUT / "late_blind_list.md").write_text("\n".join(L))
    json.dump(key, open(OUT / "late_blind_key.json", "w"), indent=1)
    out = {g: tally([r for r in runs if r.startswith(g + "-")], MANUAL) for g in ("LM", "LH", "RQ")}
    out["predicted_fixes"] = {r: sorted(predicted(r)) for r in runs}
    json.dump(out, open(OUT / "late_tally_manual.json", "w"), indent=1)
    for g in ("LM", "LH", "RQ"):
        print(g, out[g])


if __name__ == "__main__":
    main()

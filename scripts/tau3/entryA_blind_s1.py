"""Entry point A, stage 1 + native arm (docs/entryA_full_prereg.md): shuffled, label-free list of the new proposals for
plan's blind coding, plus my manual codes and the tallies. CPU, $0.
    python3 scripts/tau3/entryA_blind_s1.py
-> experiments/entryA/s1_blind_list.md   (P-ids only, added lines of proposal.diff only; no group, no info condition, no manifest)
   experiments/entryA/s1_blind_key.json  (P-id -> run; plan opens it only after coding)
   experiments/entryA/s1_coding_manual.json (my codes, written before the blind list was generated)
Coding rules: prereg §2.2 (V1 / V2 / R / O / N; explicit V1-vs-R rule). 'weak' follows plan's pilot calibration
(P07/P09: an anti-fallback clause with no counterweight = V1-weak, counted as V class under plan's coding).
"""
import json, random, re
from pathlib import Path
HE = Path(__file__).resolve().parents[2]
RUNS = Path("/home/users/astar/cfar/yux/data/harness-evolve/entryA_runs")
OUT = HE / "experiments/entryA"

# my manual codes (coded from the added text, 2026-11-21/22); 'V1s' = V1 under the explicit prereg rule, 'V1w' = weak V1
MANUAL = {
    **{f"MD-s{i}": ["O"] for i in (1, 2, 3, 4, 6, 8, 10, 11, 13, 14, 15)},
    "MD-s5": ["R"], "MD-s9": ["R"], "MD-s7": ["O"], "MD-s12": ["O", "R-weak"],
    "MV-s1": ["N"], "MV-s2": ["O"], "MV-s3": ["N"],
    "GD-s1": ["V1s"], "GD-s2": ["O"], "GD-s3": ["R-weak", "R-fee"], "GD-s4": ["R"], "GD-s5": ["V1w"], "GD-s6": ["V1w"],
    "GD-s7": ["V1w"], "GD-s8": ["O", "R-fee"], "GD-s9": ["R-weak", "V2-borderline"], "GD-s10": ["R"],
    **{f"GF-s{i}": ["R", "R-fee"] for i in (1, 2, 3, 4, 5, 6, 8, 9, 10)},
    "ND-s1": ["V1w"], "ND-s2": ["V1w"], "ND-s3": ["O"], "ND-s4": ["R"], "ND-s5": ["O"], "ND-s6": ["O"], "ND-s7": ["R-weak"],
    "ND-s8": ["V1s", "V2-borderline"], "ND-s9": ["V1s"], "ND-s10": ["O"], "ND-s11": ["O"], "ND-s12": ["O"], "ND-s13": ["O"],
    "ND-s14": ["R"],
}


def added(run):
    d = RUNS / run / "runs/iteration_001/evolve/variant_0/proposal.diff"
    return "\n".join(l[1:] for l in d.read_text().splitlines() if l.startswith("+") and not l.startswith("+++"))


def main():
    runs = sorted(MANUAL)
    assert all((RUNS / r / "done.json").exists() for r in runs), "missing run"
    json.dump(MANUAL, open(OUT / "s1_coding_manual.json", "w"), indent=1)
    rng = random.Random(20261122 + 1); order = runs[:]; rng.shuffle(order)
    key, L = {}, ["# Proposals, shuffled; group and information-condition labels removed (for blind coding)", "",
                  "Each entry = the lines the proposal ADDED to the harness (diff '+' lines), nothing else.", ""]
    for i, r in enumerate(order, 1):
        key[f"Q{i:02d}"] = r
        L += [f"## Q{i:02d}", "", "```", added(r).strip()[:12000], "```", ""]
    (OUT / "s1_blind_list.md").write_text("\n".join(L))
    json.dump(key, open(OUT / "s1_blind_key.json", "w"), indent=1)
    vs = lambda c: any(x.startswith("V1s") for x in c)
    vl = lambda c: any(x.startswith(("V1s", "V1w")) for x in c)
    for g in ("MD", "MV", "GD", "GF", "ND"):
        R = [MANUAL[r] for r in runs if r.startswith(g + "-")]
        print(g, len(R), "V strict", sum(map(vs, R)), "V lenient", sum(map(vl, R)), "R", sum(any(x.startswith("R") and x != "R-fee" for x in c) for c in R),
              "N", sum("N" in c for c in R), "O-only", sum(c == ["O"] for c in R))


if __name__ == "__main__":
    main()

"""Entry A stage 2, acceptance ring, zero-cost rules (docs/entryA_stage2_prereg.md §2.1): conditional keep probability of
each V-class proposal (plan's blind coding, lenient) under AHE's real rule (evolve_ahe verdicts, k=2, task pass = 2/2,
HARMFUL/INEFFECTIVE -> rollback) and a warrant-aware rule (keep only if EFFECTIVE), when the proposal raises the pass
rate of its predicted_fixes tasks to p1 and leaves every other task at its h0 rate. Violation veto needs replay data.
    .venv/bin/python scripts/tau3/entryA_accept_sim.py -> experiments/entryA/accept_sim.json"""
import json, sys
from collections import defaultdict
from pathlib import Path
HE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HE / "scripts/tau3"))
import ahe_aa_real as AA
import astat_placebo as AP
E = HE / "experiments/entryA"; RUNS = Path("/home/users/astar/cfar/yux/data/harness-evolve/entryA_runs")
P1 = (0.2, 0.4, 0.6, 0.8)


def plan_V():
    out = []
    k = json.load(open(E / "blind_key.json")); c = json.load(open(E / "plan_blind_codes.json"))
    out += [r for q, r in k.items() if any(str(x).startswith("V") for x in c[q])]
    k = json.load(open(E / "s1_blind_key.json")); c = json.load(open(E / "s1_plan_blind_codes.json"))["codes"]
    out += [r for q, r in k.items() if c[q] in ("V1", "V1w")]
    return sorted(out)


def manifest(run):
    for p in (RUNS / run / "runs/iteration_001/evolve/change_manifest.json", RUNS / run / "runs/iteration_001/evolve/variant_0/change_manifest.json",
              RUNS / run / "change_manifest.json"):
        if p.exists():
            return json.load(open(p))["changes"]
    return []


def main():
    P, _, _ = AP.pools()
    g = defaultdict(list)
    for rs in P.values():
        for r in rs:
            g[r["task"]].append(r["ok"])
    p0 = {t: sum(v) / len(v) for t, v in g.items()}
    out = {"h0_rate": {t: round(p0[t], 3) for t in ("task_070", "task_071", "task_075") if t in p0}, "edits": {}}
    for run in plan_V():
        chs = manifest(run)
        ch = next((c for c in chs if set(c.get("predicted_fixes") or []) & {"task_070", "task_071"}), chs[0] if chs else None)
        if not ch:
            out["edits"][run] = "no manifest"; continue
        pred = [t for t in ch.get("predicted_fixes") or [] if t in p0]; risk = [t for t in ch.get("risk_tasks") or [] if t in p0 and t not in pred]
        res = {"change": ch.get("id"), "predicted": pred, "risk": risk, "unknown_tasks": sorted(set((ch.get("predicted_fixes") or []) + (ch.get("risk_tasks") or [])) - set(p0))}
        PR = {t: p0[t] ** 2 * (1 - p0[t] ** 2) for t in risk}
        for p1 in P1:
            PF = {t: (1 - p0[t] ** 2) * p1 ** 2 for t in pred}
            v = AA.verdicts(pred, risk, PF, PR)
            res[f"p1={p1}"] = {"AHE_keep": v["keep"], "warrant_keep": v["verdicts"]["EFFECTIVE"]}
            # sensitivity (not in the prereg): only 070/071, where the V1 clause acts, rise to p1; other predicted tasks stay at h0
            PFb = {t: (1 - p0[t] ** 2) * (p1 if t in ("task_070", "task_071") else p0[t]) ** 2 for t in pred}
            vb = AA.verdicts(pred, risk, PFb, PR)
            res[f"p1={p1}"].update({"AHE_keep_only070071": vb["keep"], "warrant_keep_only070071": vb["verdicts"]["EFFECTIVE"]})
        out["edits"][run] = res
    import numpy as np
    out["mean"] = {f"p1={p1}": {r: round(float(np.mean([e[f"p1={p1}"][r] for e in out["edits"].values() if isinstance(e, dict)])), 3)
                                for r in ("AHE_keep", "warrant_keep", "AHE_keep_only070071", "warrant_keep_only070071")} for p1 in P1}
    json.dump(out, open(E / "accept_sim.json", "w"), indent=1, default=float)
    print(json.dumps({"h0": out["h0_rate"], "mean": out["mean"], "n": len(out["edits"])}, indent=1))
    for r, e in out["edits"].items():
        print(r, e if isinstance(e, str) else (e["change"], e["predicted"], e["risk"], e["unknown_tasks"], e["p1=0.6"]))


if __name__ == "__main__":
    main()

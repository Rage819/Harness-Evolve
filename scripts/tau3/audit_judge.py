"""AHE decision audit (docs/ahe_audit_prereg_draft.md, frozen 23:32; chg-4 re-scoped 00:35). CPU, $0.
Paired by task on the 35 diagnostic tasks; Delta = mean of per-task differences; SE by two-level task-clustered
bootstrap (tasks, then runs within each arm; 20,000 draws, seed 20261121) and analytic (W = 0.119). 95% two-sided.
delta_min = +5pp.  chg-2 (kept): X2 - h0.  chg-4 (rolled back, 00:35): h2 - X2.  chg-1 (rolled back): h1 - X2.
"""
import json, random, sys
from pathlib import Path
import numpy as np
HE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HE / "scripts/tau3"))
import astat_placebo as AP
R = Path("/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau3-runs")
ARMS = {"h0": R / "E1v2-h0-diag/2026-11-12__23-01-46", "h2": R / "e2e-h2-heldout-diag/2026-11-21__00-07-03",
        "X2": R / "audit-X2-diag/2026-11-21__00-33-32"}
h1 = sorted((R / "audit-h1-diag").glob("2026*"))
if h1 and "--h1" in sys.argv:  # only after job 26325667 has finished
    ARMS["h1"] = h1[-1]
DMIN = 5.0


def ys(name):
    g = AP.by_task(AP.load(ARMS[name], "E1v2" if name == "h0" else name))
    return {t: [r["ok"] for r in x] for t, x in g.items()}


def compare(a, b, n=20000, seed=20261121, W=0.119):
    A, B = ys(a), ys(b); T = sorted(set(A) & set(B))
    d = np.array([np.mean(A[t]) - np.mean(B[t]) for t in T])
    rng = np.random.default_rng(seed); bs = np.empty(n)
    for i in range(n):
        ts = rng.integers(0, len(T), len(T))
        bs[i] = np.mean([np.mean(rng.choice(A[T[j]], len(A[T[j]]))) - np.mean(rng.choice(B[T[j]], len(B[T[j]]))) for j in ts])
    se_an = np.sqrt(np.mean([W * (1 / len(A[t]) + 1 / len(B[t])) for t in T]) / len(T))
    return dict(T=len(T), k=(sorted({len(A[t]) for t in T}), sorted({len(B[t]) for t in T})), pA=float(np.mean([np.mean(A[t]) for t in T])),
                pB=float(np.mean([np.mean(B[t]) for t in T])), delta_pp=100 * float(d.mean()),
                ci95_pp=[100 * float(np.percentile(bs, 2.5)), 100 * float(np.percentile(bs, 97.5))],
                se_boot_pp=100 * float(bs.std()), se_analytic_pp=100 * float(se_an))


def judge_kept(c):
    lo, hi = c["ci95_pp"]
    if hi < 0: return "有害"
    if lo > 0: return "确有收益"
    if lo <= 0 <= hi and hi < DMIN: return "运气 edit（可排除有意义的正效应）"
    return "不可判"


def judge_rejected(c):
    lo, hi = c["ci95_pp"]
    if lo > 0 and c["delta_pp"] >= DMIN: return "漏掉了好 edit"
    if hi < DMIN: return "排除了有意义的漏判"
    return "不可判"


if __name__ == "__main__":
    out = {}
    c = compare("X2", "h0"); c["verdict"] = judge_kept(c); out["chg-2 (kept): X2 - h0"] = c
    c = compare("h2", "X2"); c["verdict"] = judge_rejected(c); out["chg-4 (rolled back): h2 - X2"] = c
    if "h1" in ARMS:
        c = compare("h1", "X2"); c["verdict"] = judge_rejected(c); out["chg-1 (rolled back): h1 - X2"] = c
    json.dump(out, open(HE / "experiments/he-tau3-e2e-loop/audit_judge.json", "w"), indent=1, ensure_ascii=False)
    print(json.dumps(out, indent=1, ensure_ascii=False))

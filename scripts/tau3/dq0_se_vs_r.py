import json, sys, numpy as np
sys.path.insert(0, "scripts/tau3")
import dq0_null as Q
from collections import defaultdict
st = Q.nsfix_A0() + Q.pcb1_A0()
dF = np.array([float(s["k"][0]) - float(s["k"][1]) for s in st if not s["orig_ok"]])
dS = np.array([float(s["k"][0]) - float(s["k"][1]) for s in st if s["orig_ok"]])
# per-state variance of (mean of k E branches - mean of k A0 branches) under null, from single-branch pairs
vF1, vS1 = dF.var(), dS.var()            # Var of single-branch difference (k=1 each arm)
L = json.load(open("experiments/tau3-v2/labels_E1v2-h0-diag.json"))
by = defaultdict(list)
for r in L: by[r["task"]].append((r["reward"] or 0) >= 1)
v_task1 = np.mean([2*np.var(v)*4/3 for v in by.values()])   # Var of single-run difference per task (unbiased p(1-p)*2)
print(f"per-state single-pair diff var: F {vF1:.3f}  S {vS1:.3f}   per-task single-pair diff var {v_task1:.3f}")
c_branch, c_run = 7.5, 5.5   # SU
NT = 140; nT = 35
print("budget = A_ours with 20F+10S states, k=2 (120 branches, A0 counted) ->", 120*c_branch, "SU")
for rT in (0.1, 0.2, 0.3, 0.5, 0.8):
    rF = rT*91/140; rS = rT*49/140
    k = 2
    se_ours = np.sqrt(rF**2 * vF1/(20*k) + rS**2 * vS1/(10*k))
    se_ours_am = se_ours  # same SE; cost halves if A0 amortized
    runs = int(120*c_branch/c_run)          # A_stat runs at same SU (candidate side; H0 pool reused)
    kk = runs / nT
    se_stat = np.sqrt(v_task1/2 * (1/kk + 1/4) / nT) if kk > 0 else np.nan   # candidate kk runs vs 4 H0 runs per task
    print(f"trigger rate {rT:.1f}: SE A_ours {100*se_ours:.1f}pp | A_stat same SU ({runs} runs, k={kk:.1f}/task vs 4 H0) {100*se_stat:.1f}pp | ratio {se_stat/se_ours:.1f}")

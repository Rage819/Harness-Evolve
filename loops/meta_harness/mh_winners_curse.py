"""Zero-cost winner's-curse simulation for Meta-Harness-style selection (docs/e2e_loop_prereg_draft.md, phenomenon b/g).

Null model from E1v2-h0 (35 diagnostic tasks x 4 runs): each task has p_t = its 4-run pass rate. A "candidate" with
true effect 0 is scored on n tasks x k trials (Bernoulli(p_t)), like h0 itself. Meta-Harness keeps the candidate with
the highest search-set score (strict > over the frontier, meta_harness.py update_frontier). With N null candidates:
  E[max delta] (score inflation of the winner over h0), P(winner beats h0) (false frontier update),
  P(winner delta >= 4 / 8 pp), and its held-out delta (= 0 by construction).
With one true-effect candidate (+delta on every task's p, capped at 1) among N-1 nulls: P(the true one is selected).
Tasks resampled with replacement per draw (task-level uncertainty). 20,000 draws.
  $TAU/.venv/bin/python scripts/tau3/mh_winners_curse.py  -> experiments/tau3-DQ/mh_winners_curse.json
"""
import json
from collections import defaultdict
from pathlib import Path

import numpy as np

HE = Path(__file__).resolve().parents[2]
L = json.load(open(HE / "experiments/tau3-v2/labels_E1v2-h0-diag.json"))
by = defaultdict(list)
for r in L:
    by[r["task"]].append((r["reward"] or 0) >= 1)
P = np.array([np.mean(v) for v in by.values()])
rng = np.random.default_rng(20261120)


def sim(N, n=30, k=2, delta=0.0, B=20000):
    t = rng.integers(0, len(P), (B, n))
    p = P[t]                                          # B x n
    h0 = rng.binomial(k, p).sum(1) / (n * k)
    cand = rng.binomial(k, np.broadcast_to(p[:, None, :], (B, N, n))).sum(2) / (n * k)   # B x N
    if delta:
        pt = np.minimum(p + delta, 1.0)
        cand[:, 0] = rng.binomial(k, pt).sum(1) / (n * k)
    d = cand - h0[:, None]
    best = d.max(1)
    win = d.argmax(1)
    out = {"N": N, "E_max_delta_pp": round(100 * float(best.mean()), 2),
           "P_winner_beats_h0": round(float((best > 0).mean()), 3),
           "P_winner_delta_ge_4pp": round(float((best >= 0.04).mean()), 3),
           "P_winner_delta_ge_8pp": round(float((best >= 0.08).mean()), 3)}
    if delta:
        out["P_true_selected"] = round(float((win == 0).mean()), 3)
        out["P_true_selected_and_beats_h0"] = round(float(((win == 0) & (best > 0)).mean()), 3)
    return out


res = {"p_mean": round(float(P.mean()), 3), "tasks_deterministic": int(((P == 0) | (P == 1)).sum()),
       "note": "N=1 is also AHE's best-ever rule (strict >) applied to a single new version; AHE keeps the newest "
               "version as parent regardless of score (accept rate 100%)"}
for n, k, tag in ((30, 2, "search_30x2_ours_and_HarnessLens"), (89, 2, "search_89x2_MetaHarness_TB2_size")):
    res[tag] = {"null": [sim(N, n=n, k=k) for N in (1, 3, 5, 10)],
                "true_effect_5pp": [sim(N, n=n, k=k, delta=0.05) for N in (1, 3, 5, 10)],
                "true_effect_10pp": [sim(N, n=n, k=k, delta=0.10) for N in (1, 3, 5, 10)]}
(HE / "experiments/tau3-DQ").mkdir(parents=True, exist_ok=True)
(HE / "experiments/tau3-DQ/mh_winners_curse.json").write_text(json.dumps(res, indent=1))
print(json.dumps(res, indent=1))

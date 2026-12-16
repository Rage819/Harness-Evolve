"""Stage E analysis (docs/tau3_E_prereg.md): noise baseline of one fixed harness on τ³-Banking.

Input: one or more job dirs written by scripts/tau3/run_eval.py (the same harness, same tasks, r trials per task).
Exceptions (no verifier/reward.txt) are reported and excluded from the rates; they are not counted as failures.

Outputs (stdout + --out JSON):
  E.1 pass@1 with a task-bootstrap 95% CI; per-task p̂ = s/r; share of tasks with 0 < p̂ < 1 (informative).
  E.2 natural flip rate: P(two runs of the same task disagree) = mean over tasks of s(r-s)/C(r,2).
  E.3 variance decomposition of one trial's outcome: within-task (executor + customer simulator randomness)
      = mean s(r-s)/(r(r-1)); between-task = Var(p̂) - within/r (one-way ANOVA, method of moments).
  E.4 minimum detectable difference (80% power, two-sided α=0.05, paired by task, no version×task interaction
      assumed so it is a lower bound): MDE = 2.80 * sqrt(sum_i 2 p_i(1-p_i)/k) / n, for a grid of (n, k).
  E.5 null decision noise for an AHE-style comparison: two independent evaluations of the SAME harness on n tasks
      × k trials, each task's trials ~ Bernoulli(p_i) with p_i resampled per bootstrap draw (beta posterior from
      s, r with a Jeffreys prior); distribution of Δ in percentage points; its 95th percentile of |Δ| is the
      noise band d*. Reports P(Δ >= +x pp) for a grid of x.

Usage: analyze_E.py JOB_DIR [JOB_DIR ...] [--out E_results.json] [--boot 10000] [--seed 20261112]
       [--n-grid 30 35 65] [--k-grid 1 2 4 8] [--ahe-n 30 --ahe-k 2]
"""
import argparse
import json
import math
import random
import re
from collections import defaultdict
from pathlib import Path

TRIAL_RE = re.compile(r"^(.*)__[A-Za-z0-9]{6,}$")


def load(job_dirs):
    out, exc = defaultdict(list), defaultdict(int)
    for jd in job_dirs:
        for t in sorted(Path(jd).iterdir()):
            m = TRIAL_RE.match(t.name)
            if not (t.is_dir() and m and (t / "result.json").exists()):
                continue
            rw = t / "verifier" / "reward.txt"
            if rw.exists():
                out[m.group(1)].append(1 if float(rw.read_text().strip() or 0) >= 1.0 else 0)
            else:
                exc[m.group(1)] += 1
    return dict(out), dict(exc)


def pct(xs, q):
    xs = sorted(xs)
    i = min(len(xs) - 1, max(0, int(round(q * (len(xs) - 1)))))
    return xs[i]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("jobs", nargs="+")
    ap.add_argument("--out")
    ap.add_argument("--boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=20261112)
    ap.add_argument("--n-grid", type=int, nargs="+", default=[30, 35, 65])
    ap.add_argument("--k-grid", type=int, nargs="+", default=[1, 2, 4, 8])
    ap.add_argument("--ahe-n", type=int, default=30)
    ap.add_argument("--ahe-k", type=int, default=2)
    args = ap.parse_args()
    rng = random.Random(args.seed)
    data, exc = load(args.jobs)
    tasks = sorted(data)
    n = len(tasks)
    s = {t: sum(data[t]) for t in tasks}
    r = {t: len(data[t]) for t in tasks}
    p = {t: s[t] / r[t] for t in tasks}
    res = {"n_tasks": n, "trials": sum(r.values()), "exceptions": exc, "per_task": {t: [s[t], r[t]] for t in tasks}}

    # E.1
    mean_p = sum(p.values()) / n
    boots = [sum(p[rng.choice(tasks)] for _ in range(n)) / n for _ in range(args.boot)]
    res["E1_pass_at_1"] = {"mean": mean_p, "ci95": [pct(boots, .025), pct(boots, .975)],
                           "informative_share": sum(1 for t in tasks if 0 < p[t] < 1) / n,
                           "always_pass": sum(1 for t in tasks if p[t] == 1), "never_pass": sum(1 for t in tasks if p[t] == 0)}
    # E.2
    flip = {t: (s[t] * (r[t] - s[t]) / math.comb(r[t], 2)) if r[t] >= 2 else None for t in tasks}
    fl = [v for v in flip.values() if v is not None]
    fboot = []
    for _ in range(args.boot):
        smp = [flip[rng.choice(tasks)] for _ in range(n)]
        smp = [v for v in smp if v is not None]
        if smp:
            fboot.append(sum(smp) / len(smp))
    res["E2_flip_rate"] = {"mean": sum(fl) / len(fl), "ci95": [pct(fboot, .025), pct(fboot, .975)]}
    # E.3
    within = sum(s[t] * (r[t] - s[t]) / (r[t] * (r[t] - 1)) for t in tasks if r[t] >= 2) / n
    var_p = sum((p[t] - mean_p) ** 2 for t in tasks) / (n - 1)
    rbar = sum(r.values()) / n
    between = max(0.0, var_p - within / rbar)
    res["E3_variance"] = {"within": within, "between": between, "total": within + between,
                          "within_share": within / (within + between) if within + between else None}
    # E.4  (plug-in unbiased p(1-p) per task = s(r-s)/(r(r-1)))
    w = [s[t] * (r[t] - s[t]) / (r[t] * (r[t] - 1)) for t in tasks if r[t] >= 2]
    mean_w = sum(w) / len(w)
    res["E4_mde_pp"] = {f"n{nn}_k{kk}": 100 * 2.80 * math.sqrt(nn * 2 * mean_w / kk) / nn
                        for nn in args.n_grid for kk in args.k_grid}
    # E.5
    deltas = []
    for _ in range(args.boot):
        pick = [rng.choice(tasks) for _ in range(args.ahe_n)]
        a = b = 0
        for t in pick:
            pi = rng.betavariate(s[t] + .5, r[t] - s[t] + .5)
            a += sum(rng.random() < pi for _ in range(args.ahe_k))
            b += sum(rng.random() < pi for _ in range(args.ahe_k))
        deltas.append(100 * (b - a) / (args.ahe_n * args.ahe_k))
    absd = [abs(d) for d in deltas]
    res["E5_null_decision"] = {"n": args.ahe_n, "k": args.ahe_k, "d_star_pp": pct(absd, .95),
                               "sd_pp": (sum(d * d for d in deltas) / len(deltas)) ** .5,
                               "P_delta_ge": {x: sum(d >= x for d in deltas) / len(deltas) for x in (2, 4, 6, 8, 10)}}
    print(json.dumps({k: v for k, v in res.items() if k != "per_task"}, indent=1))
    if args.out:
        Path(args.out).write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

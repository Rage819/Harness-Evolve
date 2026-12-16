"""New-server consistency check (docs/orion_consistency_prereg.md): E1v2-h0-diag (A100) vs its replica on orion (H200).

  python3 scripts/tau3/orion_consistency.py <new job dir> [--ref <old job dir>] [--out experiments/orion-consistency/result.json]
Primary: mean over tasks of (new - old) pass rate, permutation test pooling each task's 8 runs into 4+4 splits.
Secondary (descriptive): exceptions, max_steps rate, assistant messages / actions / executor completion tokens per run,
user cost, 4/4 <-> 0/4 flips against the permutation expectation.
"""
import argparse
import json
import random
import re
import statistics
from collections import defaultdict
from pathlib import Path

DATA = Path("/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau3-runs")
REF = DATA / "E1v2-h0-diag/2026-11-12__23-01-46"
TOK = re.compile(r'"completion_tokens": ?(\d+)')


def load(job: Path):
    runs = []
    for d in sorted(p for p in job.iterdir() if p.is_dir() and (p / "result.json").exists()):
        r = json.load(open(d / "result.json"))
        rew = ((r.get("verifier_result") or {}).get("rewards") or {}).get("reward")
        a = d / "agent"
        n_msg = n_act = tok = None
        if (a / "tau2_simulation.json").exists():
            s = json.load(open(a / "tau2_simulation.json"))
            n_msg = sum(1 for m in s.get("messages", []) if m.get("role") == "assistant")
        if (a / "bridge_meta.json").exists():
            n_act = len(json.load(open(a / "bridge_meta.json")).get("actions", []))
        if (a / "nexau_in_memory_tracer.json").exists():
            tok = sum(map(int, TOK.findall((a / "nexau_in_memory_tracer.json").read_text())))
        runs.append(dict(task=r["task_name"], reward=rew, exc=r.get("exception_info") is not None,
                         term=r.get("termination_reason"), msgs=n_msg, actions=n_act, tok=tok,
                         user_cost=r.get("user_cost") or 0.0, dur=r.get("duration_sec")))
    return runs


def by_task(runs):
    t = defaultdict(list)
    for r in runs:
        t[r["task"]].append(1.0 if (r["reward"] or 0) >= 1 else 0.0)
    return t


def delta(new, old, tasks):
    return statistics.mean(statistics.mean(new[k]) - statistics.mean(old[k]) for k in tasks)


def flips(new, old, tasks):
    return sum(1 for k in tasks if {statistics.mean(new[k]), statistics.mean(old[k])} == {0.0, 1.0})


def mean_ci(xs, n_boot=5000, rng=None):
    xs = [x for x in xs if x is not None]
    if not xs:
        return None
    bs = sorted(statistics.mean(rng.choices(xs, k=len(xs))) for _ in range(n_boot))
    return dict(mean=round(statistics.mean(xs), 3), ci95=[round(bs[int(.025 * n_boot)], 3), round(bs[int(.975 * n_boot)], 3)], n=len(xs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("new", type=Path)
    ap.add_argument("--ref", type=Path, default=REF)
    ap.add_argument("--out", type=Path, default=Path(__file__).resolve().parents[2] / "experiments/orion-consistency/result.json")
    ap.add_argument("--n-perm", type=int, default=10000)
    a = ap.parse_args()
    rng = random.Random(20261122)
    old_runs, new_runs = load(a.ref), load(a.new)
    old, new = by_task(old_runs), by_task(new_runs)
    tasks = sorted(set(old) & set(new))
    missing = sorted(set(old) - set(new))
    obs = delta(new, old, tasks)
    obs_flips = flips(new, old, tasks)
    ge = 0
    perm_flips = []
    args_n = a.n_perm
    for _ in range(args_n):
        pn, po = {}, {}
        for k in tasks:
            pool = new[k] + old[k]
            rng.shuffle(pool)
            pn[k], po[k] = pool[:len(new[k])], pool[len(new[k]):]
        if abs(delta(pn, po, tasks)) >= abs(obs) - 1e-12:
            ge += 1
        perm_flips.append(flips(pn, po, tasks))
    p = ge / args_n
    verdict = "一致" if p >= 0.05 and abs(obs) <= 0.10 else ("不一致" if p < 0.05 else "不可判")

    def side(runs):
        n = len(runs)
        return dict(
            n_runs=n, n_pass=sum(1 for r in runs if (r["reward"] or 0) >= 1),
            pass_rate=round(sum(1 for r in runs if (r["reward"] or 0) >= 1) / n, 3) if n else None,
            exceptions=sum(r["exc"] for r in runs),
            max_steps=sum(1 for r in runs if r["term"] == "max_steps"),
            terminations=dict(sorted({t: sum(1 for r in runs if r["term"] == t) for t in {r["term"] for r in runs}}.items(), key=lambda kv: str(kv[0]))),
            assistant_msgs=mean_ci([r["msgs"] for r in runs], rng=rng),
            actions=mean_ci([r["actions"] for r in runs], rng=rng),
            exec_completion_tokens=mean_ci([r["tok"] for r in runs], rng=rng),
            user_cost_total=round(sum(r["user_cost"] for r in runs), 3),
        )

    res = dict(
        ref_dir=str(a.ref), new_dir=str(a.new), n_tasks=len(tasks), missing_tasks=missing,
        primary=dict(delta_pp=round(100 * obs, 2), perm_p=round(p, 4), n_perm=args_n, verdict=verdict),
        flips_4of4_0of4=dict(observed=obs_flips, perm_mean=round(statistics.mean(perm_flips), 2),
                             perm_p_ge=round(sum(1 for f in perm_flips if f >= obs_flips) / args_n, 4)),
        old=side(old_runs), new=side(new_runs),
        per_task={k: dict(old=f"{int(sum(old[k]))}/{len(old[k])}", new=f"{int(sum(new[k]))}/{len(new[k])}") for k in tasks},
    )
    a.out.parent.mkdir(parents=True, exist_ok=True)
    json.dump(res, open(a.out, "w"), indent=1, ensure_ascii=False)
    print(json.dumps({k: res[k] for k in ("n_tasks", "missing_tasks", "primary", "flips_4of4_0of4")}, ensure_ascii=False, indent=1))
    for s in ("old", "new"):
        print(s, json.dumps(res[s], ensure_ascii=False))


if __name__ == "__main__":
    main()

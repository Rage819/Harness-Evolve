"""Zero-SU check of the A_stat variance model (DQ prereg, plan request 2026-11-20 22:40).

A_stat: paired by task, accept if Delta_hat > 1.96 * SE_hat (one-sided).
Analytic model (frozen): Var(d_t) = W_task*(1/k_c + 1/k_h) + Var_t(delta_t), W_task = 0.119, SE = sqrt(mean Var(d_t)/T).

Checks on existing h0 full-run pools (same harness on both sides => true delta = 0):
  1) random split placebo: SD of Delta over 5,000 random within-task splits vs analytic SE (frozen W and pool's own W);
     false-acceptance rate of A_stat with data-based SE_hat (nominal 0.025).
  2) batch split (non-tautological): split by run batch / trial order (different jobs, different times), one realization
     each -> z = Delta / analytic SE; overdispersion across batches would show up as |z| >> 1.
  3) known-difference pool: h1 - h0 on the loop training set (it2 vs it1), analytic SE (frozen W + estimated tau^2)
     vs task-cluster bootstrap SE.
Excludes runs that ended in infrastructure errors. CPU only.
"""
import glob, json, random
from collections import defaultdict
from pathlib import Path
import numpy as np

HE = Path(__file__).resolve().parents[2]
RUNS = Path("/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau3-runs")
LOOP = HE / "experiments/he-tau3-e2e-loop/runs"
W_FROZEN = 0.119
OV = json.load(open(HE / "experiments/tau3-forkfix/E1v2-h0-orig_override.json"))


def load(root, tag):
    out = []
    for d in sorted(Path(root).glob("task_*")):
        f = d / "agent/tau2_simulation.json"
        if not f.exists():
            continue
        s = json.load(open(f)); s = s["simulations"][0] if "simulations" in s else s
        if "infrastructure" in str(s.get("termination_reason") or ""):
            continue
        rew = (s.get("reward_info") or {}).get("reward") or 0
        ok = bool(OV[d.name]) if (tag == "E1v2" and isinstance(OV.get(d.name), (bool, int, float))) else rew >= 1
        out.append(dict(task=d.name.split("__")[0], ok=int(ok), batch=tag, t=s.get("start_time") or ""))
    return out


def pools():
    e1 = load(RUNS / "E1v2-h0-diag/2026-11-12__23-01-46", "E1v2")
    it1 = sum((load(p, "it1") for p in glob.glob(str(LOOP / "iteration_001/input/benchmark/*"))), [])
    s301 = sum((load(p, "s301") for p in glob.glob(str(RUNS / "h0-evo-s301/*"))), [])
    dq = sum((load(p, "dq21") for p in glob.glob(str(RUNS / "dq21-pool-s302-tp4/*"))), [])
    it2 = sum((load(p, "it2") for p in glob.glob(str(LOOP / "iteration_002/input/benchmark/*"))), [])
    return dict(E1v2=e1, EVO=it1 + s301, DQ21=dq), it1, it2


def by_task(rs):
    g = defaultdict(list)
    for r in rs:
        g[r["task"]].append(r)
    return g


def own_W(g):
    v = [np.var([r["ok"] for r in x], ddof=1) for x in g.values() if len(x) >= 2]
    return float(np.mean(v))


def analytic_se(W, ks):  # ks: list of (k_a, k_b) per task, tau2 = 0
    return float(np.sqrt(np.mean([W * (1 / a + 1 / b) for a, b in ks]) / len(ks)))


def split_placebo(g, n=5000, seed=20261120):
    rng = random.Random(seed)
    tasks = [t for t, x in g.items() if len(x) >= 2]
    ks = [(len(g[t]) // 2, len(g[t]) - len(g[t]) // 2) for t in tasks]
    D, acc = [], 0
    for _ in range(n):
        d = []
        for t in tasks:
            y = [r["ok"] for r in g[t]]; rng.shuffle(y); h = len(y) // 2
            d.append(np.mean(y[:h]) - np.mean(y[h:]))
        d = np.array(d); D.append(d.mean())
        se_hat = d.std(ddof=1) / np.sqrt(len(d))
        acc += (se_hat > 0 and d.mean() > 1.96 * se_hat)
    return dict(T=len(tasks), runs=sum(len(g[t]) for t in tasks), sd_measured_pp=round(100 * float(np.std(D)), 2),
                se_pred_frozenW_pp=round(100 * analytic_se(W_FROZEN, ks), 2), own_W=round(own_W(g), 3),
                se_pred_ownW_pp=round(100 * analytic_se(own_W(g), ks), 2), false_accept=round(acc / n, 4), nominal=0.025)


def two_arm(ga, gb, W=W_FROZEN, boot=5000, seed=7):
    tasks = sorted(set(ga) & set(gb))
    d = np.array([np.mean([r["ok"] for r in ga[t]]) - np.mean([r["ok"] for r in gb[t]]) for t in tasks])
    ks = [(len(ga[t]), len(gb[t])) for t in tasks]
    noise = np.mean([W * (1 / a + 1 / b) for a, b in ks])
    tau2 = max(0.0, float(d.var(ddof=1)) - noise)
    se0 = np.sqrt(noise / len(tasks)); se1 = np.sqrt((noise + tau2) / len(tasks))
    rng = np.random.default_rng(seed); bs = []
    for _ in range(boot):  # two-level: resample tasks, then runs within each arm
        ts = rng.choice(len(tasks), len(tasks))
        v = []
        for i in ts:
            a = [r["ok"] for r in ga[tasks[i]]]; b = [r["ok"] for r in gb[tasks[i]]]
            v.append(np.mean(rng.choice(a, len(a))) - np.mean(rng.choice(b, len(b))))
        bs.append(np.mean(v))
    return dict(T=len(tasks), delta_pp=round(100 * d.mean(), 2), se_pred_tau0_pp=round(100 * se0, 2),
                tau2_est=round(tau2, 4), se_pred_pp=round(100 * se1, 2), se_boot_pp=round(100 * float(np.std(bs)), 2),
                z=round(d.mean() / se1, 2) if se1 > 0 else None)


def main():
    P, it1, it2 = pools()
    out = {"W_frozen": W_FROZEN, "random_split": {}, "batch_split": {}, "known_diff": {}}
    for k, rs in P.items():
        out["random_split"][k] = split_placebo(by_task(rs))
    # batch splits: EVO by job (it1 vs s301); E1v2 and DQ21 by run order within task (earlier half vs later half)
    out["batch_split"]["EVO_it1_vs_s301"] = two_arm(by_task(it1), by_task([r for r in P["EVO"] if r["batch"] == "s301"]))
    for k in ("E1v2", "DQ21"):
        ga, gb = defaultdict(list), defaultdict(list)
        for t, x in by_task(P[k]).items():
            x = sorted(x, key=lambda r: r["t"]); h = len(x) // 2
            if h:
                ga[t] += x[:h]; gb[t] += x[h:]
        out["batch_split"][k + "_early_vs_late"] = two_arm(ga, gb)
    out["known_diff"]["loop_train_h1_minus_h0"] = two_arm(by_task(it2), by_task(it1))
    z = [v["z"] for v in out["batch_split"].values() if v["z"] is not None]
    out["batch_split"]["sum_z2_(chi2_df%d)" % len(z)] = round(float(np.sum(np.square(z))), 2)
    json.dump(out, open(HE / "experiments/tau3-DQ/astat_placebo.json", "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

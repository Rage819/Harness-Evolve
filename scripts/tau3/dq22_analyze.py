"""DQ2-2 frozen analysis (docs/tau3_DQ_prereg_draft.md; run records 11-20 22:32 .. 11-21 12:28). CPU, $0.

Data: S_ob states (82 = 61 F + 21 S, 13 tasks), k = 1 per arm (user b1 decision: k1 not run).
  A0 / E+ (Ep) / E0 : dq22 + dq22b, forkfix-rescored (experiments/tau3-forkfix/dq22{,b}-<arm>.jsonl)
  T / C             : H4b (experiments/tau3-forkfix/h4b-<arm>.jsonl), S_ob part
Weights: r_F = 61/334, r_S = 21/334 (334 non-test source runs, same as h4b_analysis.json).
Bootstrap: two-level task-clustered (tasks, then states within task), 20,000 draws, seed 20261121.

Outputs experiments/tau3-DQ/dq22_analysis.json
  A. per arm X vs A0: Delta_F, Delta_S, net = r_F Delta_F + r_S Delta_S, SE (bootstrap SD)
  B. A_ours decision (Bonferroni z = 2.50 -> one-sided 0.621% percentile of net > 0)
  C. P judgment (22:32 table, T vs A0): Delta_F 95% CI and harm r_S Delta_S 95% CI
  D. decomposition (23:07): forcing ceiling Delta_F(E+), conversion loss Delta_F(E+) - Delta_F(T)
  E. H2: SE_stat (trigger-aware, analytic, W) / SE_ours at equal SU; sensitivities
  F. AHE rule on E+ / E0: strict-> rule (analytic) and the real k=2 rule (simulation)
  G. rho on S_ob, paired method
"""
import json, math, random, sys
from collections import defaultdict
from pathlib import Path
from statistics import NormalDist
import numpy as np

HE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HE / "scripts/tau3"))
N01 = NormalDist()
FF = HE / "experiments/tau3-forkfix"
NB, SEED = 20000, 20261121
Z_BONF = 2.50
Q_BONF = 100 * N01.cdf(-Z_BONF)  # 0.621


def arm(names):
    out = {}
    for n in names:
        for l in open(FF / f"{n}.jsonl"):
            r = json.loads(l); out[r["task_id"].rsplit("__k", 1)[0]] = float(r["new"] >= 1)
    return out


S = json.load(open(HE / "experiments/tau3-H4/b/states.json"))
ST = {s["state"]: s for s in S["states"] if s["set"] == "ob"}
nF, nS = S["summary"]["n"]["ob"]
# main weights = frozen 20:48 definition (p_final.json): representative pools only (E1v2-h0, loop it1, h0 s301; 256 runs),
# 25 F / 8 S of the 82 S_ob states come from them. Sensitivity: the H4b weights (all 334 non-test runs incl. DQ2-1).
WEIGHTS = {"rep256": (25 / 256, 8 / 256), "all334": (nF / 334, nS / 334)}
RF, RS = WEIGHTS["rep256"]
N_POOL = 256
Y = {"A0": arm(["dq22-A0", "dq22b-A0"]), "Ep": arm(["dq22-Ep", "dq22b-Ep"]), "E0": arm(["dq22-E0", "dq22b-E0"]),
     "T": arm(["h4b-T"]), "C": arm(["h4b-C"])}
for a in Y:
    Y[a] = {k: v for k, v in Y[a].items() if k in ST}


def rows_for(fn, exclude_tasks=()):
    by = defaultdict(list)
    for k, s in ST.items():
        if s["task"] in exclude_tasks:
            continue
        v = fn(k)
        if v is not None:
            by[s["task"]].append(("S" if s["ok"] else "F", v))
    return by


def stats(sample):
    acc = defaultdict(list)
    for items in sample:
        for g, v in items:
            acc[g].append(v)
    dF = float(np.mean(acc["F"])) if acc["F"] else np.nan
    dS = float(np.mean(acc["S"])) if acc["S"] else np.nan
    return {"dF": dF, "dS": dS, "harm": RS * dS, "net": RF * dF + RS * dS}


def boot(by, nb=NB, seed=SEED):
    tasks = sorted(by); rng = random.Random(seed); B = defaultdict(list)
    for _ in range(nb):
        smp = []
        for _ in tasks:
            it = by[tasks[rng.randrange(len(tasks))]]
            smp.append([it[rng.randrange(len(it))] for _ in it])
        for k, v in stats(smp).items():
            B[k].append(v)
    pt = stats([by[t] for t in tasks])
    out = {}
    for k in pt:
        b = np.array(B[k]); b = b[~np.isnan(b)]
        if not len(b):
            out[k] = None; continue
        out[k] = dict(pt=100 * pt[k], se=100 * float(b.std()), ci95=[100 * float(np.percentile(b, 2.5)), 100 * float(np.percentile(b, 97.5))],
                      lo_bonf=100 * float(np.percentile(b, Q_BONF)), ci90=[100 * float(np.percentile(b, 5)), 100 * float(np.percentile(b, 95))])
    out["n"] = {g: sum(1 for t in tasks for gg, _ in by[t] if gg == g) for g in ("F", "S")}
    out["n_tasks"] = len(tasks)
    return out


def diff(a, b):
    return lambda k: (Y[a][k] - Y[b][k]) if (k in Y[a] and k in Y[b]) else None


def raw(a):
    f = [Y[a][k] for k in Y[a] if not ST[k]["ok"]]; s = [Y[a][k] for k in Y[a] if ST[k]["ok"]]
    return dict(n=len(Y[a]), F=round(float(np.mean(f)), 3), S=round(float(np.mean(s)), 3), nF=len(f), nS=len(s))


def analytic_ours(by):
    d = defaultdict(list)
    for t in by:
        for g, v in by[t]:
            d[g].append(v)
    vF, vS = np.var(d["F"], ddof=1), np.var(d["S"], ddof=1)
    return 100 * math.sqrt(RF ** 2 * vF / len(d["F"]) + RS ** 2 * vS / len(d["S"])), float(vF), float(vS)


# ---------------- h0 pool on the 13 cluster tasks (for W and the A_stat bootstrap) ----------------
def h0_cluster():
    import astat_placebo as AP
    P, _, _ = AP.pools()
    tasks = set(S["summary"]["S_ob_tasks"])
    g = defaultdict(list)
    for name, rs in P.items():
        for r in rs:
            if r["task"] in tasks:
                g[r["task"]].append(r["ok"])
    return g, {name: AP.own_W({t: [r for r in rs if r["task"] == t] for t in tasks if any(r["task"] == t for r in rs)}) for name, rs in P.items()}


def se_stat_trig(W, su, c_run=6.0, kh=4.0, n_cl=13, n_tasks=65, tau2=0.0):
    kc = su / c_run / n_cl
    return 100 * math.sqrt(n_cl * (W * (1 / kc + 1 / kh) + tau2)) / n_tasks, kc


def se_stat_full(W, su, c_run=6.0, kh=4.0, n_tasks=65):
    kc = su / c_run / n_tasks
    return 100 * math.sqrt(W * (1 / kc + 1 / kh) / n_tasks), kc


def se_stat_boot(g, su, c_run=6.0, kh=4, n_tasks=65, nb=5000, seed=SEED):
    """null two-level bootstrap of the trigger-aware A_stat: per cluster task, kc 'candidate' and kh 'h0' runs drawn
    with replacement from that task's pooled h0 runs (tasks resampled first)."""
    tasks = sorted(g); kc = max(1, round(su / c_run / len(tasks))); rng = np.random.default_rng(seed); bs = []
    for _ in range(nb):
        v = []
        for i in rng.choice(len(tasks), len(tasks)):
            y = np.array(g[tasks[i]])
            v.append(rng.choice(y, kc).mean() - rng.choice(y, kh).mean())
        bs.append(np.sum(v) / n_tasks)
    return 100 * float(np.std(bs)), kc


# ---------------- AHE real rule with a measured effect (k = 2, EVO split + DQ21 runs on cluster tasks) ----------------
def ahe_real(dF, dS, n=5000, seed=SEED, n_pred=3, n_risk=4):
    import astat_placebo as AP, h4b_build as H
    from ahe_rule_sim import verdict
    P, _, _ = AP.pools()
    evo = AP.by_task(P["EVO"])
    dq = AP.by_task(P["DQ21"])
    g = {t: [r["ok"] for r in evo[t]] + [r["ok"] for r in dq.get(t, [])] for t in evo if len(evo[t]) >= 4}
    # per-task trigger shares: F_ob states / failed source runs, S_ob states / successful source runs
    test = set(json.load(open(HE / "experiments/tau3-split/split.json"))["test"])
    fail, succ = defaultdict(int), defaultdict(int)
    for d, s, ok in H.runs():
        if s["task_id"] in test:
            continue
        t = s["task_id"].split("__")[0]
        (succ if ok else fail)[t] += 1
    nFt, nSt = defaultdict(int), defaultdict(int)
    for k, s in ST.items():
        (nSt if s["ok"] else nFt)[s["task"]] += 1
    qF = {t: min(1, nFt[t] / fail[t]) * max(dF, 0) for t in g if fail[t]}
    qS = {t: min(1, nSt[t] / succ[t]) * max(-dS, 0) for t in g if succ[t]}
    rng = random.Random(seed); keep = acc = 0
    tasks = sorted(g)
    for _ in range(n):
        before, after = {}, {}
        for t in tasks:
            y = list(g[t]); rng.shuffle(y); before[t], a = y[:2], y[2:4]
            a = [1 if (v == 0 and rng.random() < qF.get(t, 0)) else (0 if (v == 1 and rng.random() < qS.get(t, 0)) else v) for v in a]
            after[t] = a
        bpass = [t for t in tasks if sum(before[t]) == 2]; bfail = [t for t in tasks if sum(before[t]) < 2]
        cl_fail = [t for t in bfail if nFt[t]]  # a targeted proposer predicts fixes on failing trigger tasks
        pool = cl_fail if len(cl_fail) >= n_pred else bfail
        pred = rng.sample(pool, min(n_pred, len(pool))); risk = rng.sample(bpass, min(n_risk, len(bpass)))
        flipped = {t for t in tasks if sum(before[t]) < 2 and sum(after[t]) == 2}
        regressed = {t for t in tasks if sum(before[t]) == 2 and sum(after[t]) < 2}
        keep += verdict(pred, risk, flipped, regressed) not in ("HARMFUL", "INEFFECTIVE")
        acc += sum(map(sum, after.values())) > sum(map(sum, before.values()))
    trig = sorted(t for t in tasks if qF.get(t, 0) > 0 or qS.get(t, 0) > 0)
    return dict(keep_real=round(keep / n, 3), accept_strict=round(acc / n, 3), n_tasks=len(tasks), trigger_tasks=trig,
                qF={t: round(qF[t], 3) for t in trig if t in qF}, qS={t: round(qS[t], 3) for t in trig if t in qS})


def main():
    global RF, RS
    out = {"weights": {"r_F": round(RF, 4), "r_S": round(RS, 4), "N_pool": N_POOL}, "raw": {a: raw(a) for a in Y},
           "Bonferroni": {"z": Z_BONF, "percentile": round(Q_BONF, 3)}}
    A = {}
    for x in ("Ep", "E0", "T", "C"):
        A[x] = boot(rows_for(diff(x, "A0")))
        A[x]["analytic_se_net_pp"], A[x]["varF"], A[x]["varS"] = analytic_ours(rows_for(diff(x, "A0")))
        A[x]["A_ours_accept"] = A[x]["net"]["lo_bonf"] > 0
    A["Ep_minus_T"] = boot(rows_for(lambda k: (Y["Ep"][k] - Y["T"][k]) if (k in Y["Ep"] and k in Y["T"]) else None))
    out["vs_A0"] = A
    t = A["T"]
    p_hold = t["dF"]["ci95"][0] > 0 and t["harm"]["ci95"][0] > -2
    p_fail = t["dF"]["ci95"][1] < 10 or t["harm"]["ci95"][1] < 0
    out["P_judgment"] = {"dF_T_pp": t["dF"], "harm_T_pp": t["harm"],
                         "verdict": "成立" if p_hold else ("不成立" if p_fail else "不可判")}
    out["decomposition"] = {"forcing_ceiling_dF_Ep": A["Ep"]["dF"], "dF_T": A["T"]["dF"],
                            "conversion_loss_dF_Ep_minus_T": A["Ep_minus_T"]["dF"], "post_hoc_dF_C": A["C"]["dF"]}
    # ---------------- H2 ----------------
    g, Wsrc = h0_cluster()
    Wpool = float(np.mean([np.var(v, ddof=1) for v in g.values() if len(v) >= 2]))
    kh_actual = float(np.mean([len(v) for v in g.values()]))
    H2 = {"W_by_source_13tasks": {k: round(v, 4) for k, v in Wsrc.items()}, "W_pooled_13tasks": round(Wpool, 4),
          "h0_runs_per_task": {t: len(v) for t, v in sorted(g.items())}, "kh_actual_mean": round(kh_actual, 2)}
    for x in ("Ep", "E0"):
        se_o = A[x]["net"]["se"]; se_oa = A[x]["analytic_se_net_pp"]
        n_br = A[x]["n"]["F"] + A[x]["n"]["S"]
        res = {"SE_ours_boot_pp": round(se_o, 3), "SE_ours_analytic_pp": round(se_oa, 3), "n_branches": 2 * n_br}
        grid = {}
        for cb in (6.0, 4.0, 7.5, 7.25):
            su = 2 * n_br * cb
            for wn, W in (("0.079", 0.079), ("pooled", Wpool), ("0.091", 0.091), ("0.119", 0.119)):
                for kn, kh in (("kh=4", 4.0), ("kh=actual", kh_actual)):
                    ss, kc = se_stat_trig(W, su, kh=kh)
                    grid[f"c_branch={cb} W={wn} {kn}"] = {"SU": round(su), "kc": round(kc, 2), "SE_stat_pp": round(ss, 3),
                                                          "ratio": round(ss / se_o, 3)}
        res["grid"] = grid
        main_ss, kc = se_stat_trig(0.079, 2 * n_br * 6.0, kh=4.0)
        res["MAIN"] = {"SE_stat_pp": round(main_ss, 3), "ratio": round(main_ss / se_o, 3), "holds_(>=1.5)": main_ss / se_o >= 1.5}
        # (i) both bootstrap
        sb, kcb = se_stat_boot(g, 2 * n_br * 6.0)
        res["sens_i_both_boot"] = {"SE_stat_boot_pp": round(sb, 3), "kc": kcb, "ratio": round(sb / se_o, 3)}
        # (ii) both analytic incl. tau2 (A_stat tau2_task: batch-split estimate for DQ21 = 0; fork: sample var incl. tau2)
        res["sens_ii_both_analytic"] = {"SE_stat_pp": round(main_ss, 3), "SE_ours_pp": round(se_oa, 3), "ratio": round(main_ss / se_oa, 3)}
        # full-population reference (not used for H2)
        sf, kcf = se_stat_full(0.091, 2 * n_br * 6.0)
        res["full_population_reference"] = {"W": 0.091, "SE_stat_pp": round(sf, 3), "ratio": round(sf / se_o, 3),
                                            "localisation_part": round(sf / main_ss, 3)}
        H2[x] = res
    # tau^2 and W_post (paired method on A0; per-state paired difference variance)
    Wpost = defaultdict(list)
    for k, s in ST.items():
        if k in Y["A0"]:
            Wpost["S" if s["ok"] else "F"].append((float(s["ok"]) - Y["A0"][k]) ** 2 / 2)
    wF = nF / (nF + nS)
    Wp = wF * np.mean(Wpost["F"]) + (1 - wF) * np.mean(Wpost["S"])
    H2["W_post_paired"] = {"F": round(float(np.mean(Wpost["F"])), 4), "S": round(float(np.mean(Wpost["S"])), 4), "HT": round(float(Wp), 4)}
    for x in ("Ep", "E0"):
        H2[x]["tau2_hat"] = {"F": round(A[x]["varF"] - 2 * float(np.mean(Wpost["F"])), 4),
                             "S": round(A[x]["varS"] - 2 * float(np.mean(Wpost["S"])), 4)}
    H2["verdict"] = "成立" if H2["Ep"]["MAIN"]["holds_(>=1.5)"] else "不成立"
    out["H2"] = H2
    # ---------------- AHE rule on E+ / E0 ----------------
    AH = {}
    for x in ("Ep", "E0"):
        net = A[x]["net"]["pt"]; n_br = A[x]["n"]["F"] + A[x]["n"]["S"]
        sf, _ = se_stat_full(0.091, 2 * n_br * 6.0); st, _ = se_stat_trig(0.079, 2 * n_br * 6.0)
        truth = net if x == "Ep" else 0.0
        AH[x] = {"construct_truth_net_pp": round(truth, 3),
                 "strict_full_population_P_accept": round(N01.cdf(truth / sf), 3),
                 "strict_trigger_aware_P_accept": round(N01.cdf(truth / st), 3),
                 "A_stat_trigger_aware_P_accept(t=2.179)": round(1 - N01.cdf(2.179 - truth / st), 3),
                 "A_ours_P_accept_analytic": round(1 - N01.cdf(Z_BONF - truth / A[x]["net"]["se"]), 3)}
        AH[x]["real_rule_k2"] = ahe_real(A[x]["dF"]["pt"] / 100, A[x]["dS"]["pt"] / 100) if x == "Ep" else ahe_real(0.0, 0.0)
    # construct-informed plug-in for E+: Delta_S = 0 and no-op states contribute 0 by construction (replacement unchanged);
    # Delta_F = replacement rate x effect on changed F states (descriptive; mediator block below)
    out["AHE"] = AH
    # ---------------- rho S_ob paired ----------------
    import rho_robust as RR
    by = defaultdict(list)
    for k, s in ST.items():
        if k in Y["A0"]:
            by[s["task"]].append(("S" if s["ok"] else "F", float(s["ok"]), [Y["A0"][k]]))
    rows = [r for v in by.values() for r in v]
    e = RR.est(rows, wF, "paired"); ci = RR.boot(by, wF, "paired")
    out["rho_S_ob_paired"] = {"est": e, "ci95": ci, "verdict_rule_addendum": RR.verdict(e, ci),
                              "note": "frozen replicate-method main estimate not run (k1 dropped, user b1)"}
    # ---------------- weight sensitivity (334-run H4b weights) ----------------
    sens = {}
    RF, RS = WEIGHTS["all334"]
    for x in ("Ep", "E0", "T"):
        b = boot(rows_for(diff(x, "A0")), nb=5000)
        sens[x] = {"net": b["net"], "harm": b["harm"], "A_ours_accept": b["net"]["lo_bonf"] > 0}
    n_br = 164; ss, _ = se_stat_trig(0.079, n_br * 6.0)
    sens["H2_ratio_Ep"] = round(ss / sens["Ep"]["net"]["se"], 3)
    tt = sens["T"]["harm"]["ci95"]
    sens["P_harm_rule_ok"] = tt[0] > -2
    RF, RS = WEIGHTS["rep256"]
    out["sens_weights_all334"] = sens
    # ---------------- mediator: E+ replacement (pre-registered as mediator; conditional outcomes descriptive) ----------------
    R = Path("/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau3-runs")
    src = {}
    for run in ("dq22", "dq22b"):
        for l in open(FF / f"{run}-Ep.jsonl"):
            src[json.loads(l)["task_id"].rsplit("__k", 1)[0]] = run
    ev = defaultdict(list)
    for run in ("dq22", "dq22b"):
        for l in open(R / f"{run}-Ep.argrep.jsonl"):
            r = json.loads(l); k = r["task_id"].rsplit("__k", 1)[0]
            if src.get(k) == run:
                ev[k].append(r)
    cls = {k: ("no_trigger" if not ev.get(k) else ("changed" if any(x.get("changed") for x in ev[k]) else "unchanged")) for k in Y["Ep"]}
    med = {}
    for g in ("F", "S"):
        for c in ("changed", "unchanged", "no_trigger"):
            ks = [k for k in Y["Ep"] if cls[k] == c and (ST[k]["ok"] == (g == "S"))]
            if ks:
                by = defaultdict(list)
                for k in ks:
                    by[ST[k]["task"]].append(("F", Y["Ep"][k] - Y["A0"][k]))
                b = boot(by, nb=5000)
                med[f"{g}_{c}"] = {"n": len(ks), "n_tasks": len(by), "E": sum(Y["Ep"][k] for k in ks), "A0": sum(Y["A0"][k] for k in ks),
                                   "diff_pp": b["dF"]["pt"], "ci95": b["dF"]["ci95"]}
    med["replacement_rate_F"] = round(sum(cls[k] == "changed" for k in Y["Ep"] if not ST[k]["ok"]) / nF, 3)
    med["replacement_rate_S"] = round(sum(cls[k] == "changed" for k in Y["Ep"] if ST[k]["ok"]) / nS, 3)
    out["Ep_mediator"] = med
    dFc = med["replacement_rate_F"] * med["F_changed"]["diff_pp"] / 100
    netc = 100 * RF * dFc
    sf, _ = se_stat_full(0.091, 164 * 6.0); st_, _ = se_stat_trig(0.079, 164 * 6.0)
    out["AHE"]["Ep_construct_plugin"] = {"dF": round(dFc, 4), "net_pp": round(netc, 3),
        "strict_full_population_P_accept": round(N01.cdf(netc / sf), 3), "strict_trigger_aware_P_accept": round(N01.cdf(netc / st_), 3),
        "A_stat_trigger_aware_P_accept(t=2.179)": round(1 - N01.cdf(2.179 - netc / st_), 3),
        "A_ours_P_accept_analytic(SE boot)": round(1 - N01.cdf(Z_BONF - netc / A["Ep"]["net"]["se"]), 3),
        "real_rule_k2": ahe_real(dFc, 0.0)}
    # ---------------- A_stat tau^2_task estimate for sensitivity (ii): Var_t(delta_t) on cluster tasks ----------------
    import h4b_build as H
    test = set(json.load(open(HE / "experiments/tau3-split/split.json"))["test"])
    nrun = defaultdict(int)
    for d, s_, ok in H.runs():
        if s_["task_id"] not in test:
            nrun[s_["task_id"].split("__")[0]] += 1
    for x in ("Ep", "E0"):
        dl, noise = [], []
        vg = {g: np.var([Y[x][k] - Y["A0"][k] for k in ST if ST[k]["ok"] == (g == "S")], ddof=1) for g in ("F", "S")}
        for t in sorted(set(s_["task"] for s_ in ST.values())):
            ks = [k for k in ST if ST[k]["task"] == t]
            dl.append(sum(Y[x][k] - Y["A0"][k] for k in ks) / nrun[t])
            noise.append(sum(vg["S" if ST[k]["ok"] else "F"] for k in ks) / nrun[t] ** 2)
        v_raw = float(np.var(dl, ddof=1)); v = max(0.0, v_raw - float(np.mean(noise)))
        ss0, _ = se_stat_trig(0.079, 164 * 6.0); ss1, _ = se_stat_trig(0.079, 164 * 6.0, tau2=v)
        out["H2"][x]["sens_ii_both_analytic"].update({"A_stat_tau2_task_raw_incl_noise": round(v_raw, 5), "A_stat_tau2_task_noise_corrected": round(v, 5),
                                                      "SE_stat_with_tau2_pp": round(ss1, 3), "ratio_with_tau2": round(ss1 / out["H2"][x]["SE_ours_analytic_pp"], 3)})
    out["task_080_in_S_ob"] = any(s["task"] == "task_080" for s in ST.values())
    json.dump(out, open(HE / "experiments/tau3-DQ/dq22_analysis.json", "w"), indent=1, default=float, ensure_ascii=False)
    print(json.dumps(out, indent=1, default=float, ensure_ascii=False))


if __name__ == "__main__":
    main()

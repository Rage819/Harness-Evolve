"""DQ v2 pre-registered predictions from the efficiency formula (docs/tau3_DQ_prereg_draft.md v2). CPU only.
Fork (A_ours): per state d_s ~ k=1 per arm, Var = W_E + W_A + tau2; SE(Delta_g) = sqrt(Var/n_g); net = sum r_g Delta_g.
Outcome (A_stat, paired by task, candidate k_c runs vs pooled h0 k_h runs, n_t tasks): Var(d_t) = W_task(1/k_c+1/k_h)
  + var_t(delta_t); delta_t = r_t*Delta on cluster tasks, 0 elsewhere. Same SU: n_branch*c_branch = n_t*k_c*c_run.
Power: one-sided, z_crit = 1.96 (A_stat 2-sigma) or 1.96 + Bonferroni over m=4 edits (A_ours, z=2.50)."""
import json, math
from statistics import NormalDist
N = NormalDist()
P = dict(W_task=0.119, W_post=0.10, c_run=6.0, c_branch=6.0, n_tasks=65)
C_BRANCH = (4.0, 6.0, 7.5)   # measured range: oracle commit-point branches ~4 SU, P1 long-prefix branches ~7.5 SU
EDITS = {  # Delta on failed states, tau2, Delta on success states
    "E+ (arg-replace oracle)": dict(dF=0.20, tauF=0.08, dS=0.00, tauS=0.02),
    "E+w (clause hint)": dict(dF=0.08, tauF=0.05, dS=0.00, tauS=0.02),
    "E0 (placebo)": dict(dF=0.00, tauF=0.00, dS=0.00, tauS=0.00),
    "E- (wrap up after commit)": dict(dF=0.00, tauF=0.02, dS=-0.40, tauS=0.08),
}
POINTS = {"low r (open_bank, r=0.114)": dict(rF=12/140, rS=4/140, nF=45, nS=20, cluster_tasks=13, rt=0.6, cro_bias=0.09),
          "high r (first gated write, r=0.81)": dict(rF=0.53, rS=0.28, nF=45, nS=20, cluster_tasks=65, rt=0.81, cro_bias=0.16)}
# A_CRO (SHEPHERD/CRO 2605.10913 App. F.2.5): single-arm replay vs the parent's recorded outcome, 1 run per example,
# no test; fix set = failed states (recorded 0), guard set = successful states (recorded 1); accept iff >= 67% of fix
# examples succeed, no guard example fails, and total lift >= 0. cro_bias = A0 recovery on failed trigger states
# (cro_estimate.json: failing trajectories' trigger calls are ~56% wrong writes (A0 ~0) at low r, ~25% at high r; right
# writes in failing runs recover ~0.21) -> low r 0.44*0.21 ~ 0.09, high r 0.75*0.21 ~ 0.16. Guard failure under no
# intervention 0.235 (right-write successful states). Example counts: 4 fix + 2 guard ("typically 4-8").
CRO_FIX, CRO_GUARD, CRO_GUARD_FAIL = 4, 2, 0.235
out = {}
for cb in C_BRANCH:
  P["c_branch"] = cb
  for pn, pt in POINTS.items():
    for en, e in EDITS.items():
        net = pt["rF"] * e["dF"] + pt["rS"] * e["dS"]
        seF = math.sqrt((2 * P["W_post"] + e["tauF"]) / pt["nF"]); seS = math.sqrt((2 * P["W_post"] + e["tauS"]) / pt["nS"])
        se_o = math.sqrt((pt["rF"] * seF) ** 2 + (pt["rS"] * seS) ** 2)
        su = (pt["nF"] + pt["nS"]) * 2 * P["c_branch"]          # both arms, k=1; shared h0 state pool amortized
        runs = su / P["c_run"]; kc = runs / P["n_tasks"]
        frac = pt["cluster_tasks"] / P["n_tasks"]
        d_task = net / frac if frac < 1 else net
        var_delta = frac * (1 - frac) * d_task ** 2
        se_s = math.sqrt((P["W_task"] * (1 / kc + 1 / 4) + var_delta) / P["n_tasks"])
        def pw(se, z):
            return 1 - N.cdf(z - net / se) if net != 0 else 1 - N.cdf(z)
        pf = min(1.0, pt["cro_bias"] + e["dF"]); qg = min(1.0, max(0.0, CRO_GUARD_FAIL - e["dS"]))
        need = math.ceil(0.67 * CRO_FIX)
        p_imp = sum(math.comb(CRO_FIX, j) * pf ** j * (1 - pf) ** (CRO_FIX - j) for j in range(need, CRO_FIX + 1))
        p_cro = p_imp * (1 - qg) ** CRO_GUARD
        out[f"c_branch={cb} | {pn} | {en}"] = {"P_accept_CRO(4fix+2guard)": round(p_cro, 3),"net_pp": round(100 * net, 2), "SE_ours_pp": round(100 * se_o, 2),
            "SE_stat_pp": round(100 * se_s, 2), "ratio_SEstat/SEours": round(se_s / se_o, 2), "SU_per_decision": round(su),
            "P_accept_ours(Bonf m=4)": round(pw(se_o, 2.50), 3), "P_accept_stat(2sigma)": round(pw(se_s, 1.96), 3),
            "P_accept_AHE(strict>)": round(1 - N.cdf(-net / se_s), 3)}
# Cochran optimal branches per state: k* = sqrt((c_state/c_branch) * (2 W_post / tau2))
kstar = {}
for label, c_state in (("shared h0 pool, amortized over 5 arms (4 edits + A0)", 6.0 / 0.57 / 5),
                       ("dedicated harvest, one edit", 6.0 / 0.57), ("existing pool only", 0.0)):
    for en, tau2 in (("E+ (tau2=0.08)", 0.08), ("E+w (tau2=0.05)", 0.05)):
        for cb in C_BRANCH:
            kstar[f"{label} | {en} | c_branch={cb}"] = round(math.sqrt((c_state / cb) * (2 * P["W_post"] / tau2)), 2)
json.dump({"params": P, "edits": EDITS, "points": POINTS, "pred": out, "kstar": kstar}, open("experiments/tau3-DQ/dq2_predictions.json", "w"), indent=1)
for k, v in out.items(): print(k, v)
for k, v in kstar.items(): print('k*', k, v)

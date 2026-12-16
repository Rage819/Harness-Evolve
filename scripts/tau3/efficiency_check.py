"""Analysis A, part 2: does the fork-vs-outcome SE formula predict measured SEs? CPU only.
Formula (per state s, k branches per arm, independent after the trigger):
  Var(d_s) = (W_E + W_A)/k + tau2           (tau2 = variance of the true per-state effect across states)
  SE(Delta_g) = sqrt(Var(d_s)/n_g);  SE(net) = sqrt(sum_g r_g^2 SE(Delta_g)^2)
Outcome-level (from the start, paired by task, k_t runs per arm): Var(d_t) = W_task*(2/k_t) + var_t(delta_t).
Inputs: rho_by_position.json (W per arm/group), analysis files (measured CIs), per-state d_s for tau2.
"""
import json
import numpy as np
from pathlib import Path
HE = Path(__file__).resolve().parents[2]
R = json.load(open(HE / "experiments/tau3-DQ/rho_by_position.json"))
out = {}
z = {95: 1.96, 90: 1.645, 99.5: 2.807}

def meas_se(ci, lvl):
    return (ci[1] - ci[0]) / (2 * z[lvl]) / 100

# 1) outcome-level null (E1v2 h0 split, 35 tasks, 2 vs 2): predicted SE = sqrt(W_task/35)
W_t = R["start_E1v2_h0_all"]["W_within"]
out["stat_null_35x2"] = {"pred_se_pp": round(100 * np.sqrt(W_t / 35), 2), "measured_sd_pp": 5.8,
                         "note": "measured = SD of the h0-vs-h0 split mean difference (dq0, 5,000 draws)"}

# 2) P1 batch 1 (E vs A0 at KB-search states)
a = json.load(open(HE / "experiments/tau3-pc/analysis_pcb1_interim.json"))["P1"]
st = a["states"]
for g, ok, n in (("F", False, 20), ("S", True, 4)):
    d = np.array([s["E"] - s["A0"] for s in st if s["orig_ok"] == ok])
    WE = R["_P1E_failed" if not ok else "_P1E_success"]["W_within"]
    WA = R["P1_kbsearch_failed" if not ok else "P1_kbsearch_success"]["W_within"]
    noise = (WE + WA) / 2
    out[f"P1_{g}"] = {"n": len(d), "noise_var_(WE+WA)/k": round(noise, 4), "obs_var_d": round(float(d.var(ddof=1)), 4),
                      "tau2_est": round(float(d.var(ddof=1)) - noise, 4),
                      "pred_se_pp_no_tau2": round(100 * np.sqrt(noise / len(d)), 2),
                      "pred_se_pp_with_tau2": round(100 * np.sqrt(d.var(ddof=1) / len(d)), 2)}
out["P1_F"]["measured_se_pp_from_ci90"] = round(100 * meas_se(a["delta_F_ci90_futility"], 90), 2)
rF, rS = 20 / 140, 4 / 140
pn = np.sqrt((rF * out["P1_F"]["pred_se_pp_no_tau2"]) ** 2 + (rS * out["P1_S"]["pred_se_pp_no_tau2"]) ** 2)
pt = np.sqrt((rF * out["P1_F"]["pred_se_pp_with_tau2"]) ** 2 + (rS * out["P1_S"]["pred_se_pp_with_tau2"]) ** 2)
out["P1_net"] = {"pred_se_pp_no_tau2": round(pn, 2), "pred_se_pp_with_tau2": round(pt, 2),
                 "measured_se_pp_from_ci99.5": round(100 * meas_se(a["net_ci"], 99.5), 2)}

# 3) oracle failed group
o = json.load(open(HE / "experiments/tau3-oracle/analysis.json"))
d = np.array([s["d"] for s in o["states"] if s["group"] == "failed"])
noise = (R["_OE_failed"]["W_within"] + R["firstwrongwrite_failed"]["W_within"]) / 2
out["oracle_F"] = {"n": len(d), "noise_var": round(noise, 4), "obs_var_d": round(float(d.var(ddof=1)), 4),
                   "tau2_est": round(float(d.var(ddof=1)) - noise, 4),
                   "pred_se_pp_no_tau2": round(100 * np.sqrt(noise / len(d)), 2),
                   "pred_se_pp_with_tau2": round(100 * np.sqrt(d.var(ddof=1) / len(d)), 2),
                   "measured_se_pp_from_ci95": round(100 * meas_se(o["delta_F_ci95"], 95), 2)}
(HE / "experiments/tau3-DQ/efficiency_check.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))

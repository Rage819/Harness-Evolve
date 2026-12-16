"""DQ v2 revision 1 (post-freeze addendum, before any edit branch result): adds the net-matched high-r control E+m and
reports efficiency under two cost accountings. The frozen table (dq2_predict.py -> dq2_predictions.json) is untouched.

E+m = argument replacement at the first gated write, executed only with probability p per state (seeded hash).
Model for the argument-replacement oracle at a trigger point:  Delta_F(point) = c(point) * s
  c = share of FAILED runs whose trigger call's arguments are actually changed (precheck, arg_replace_precheck.json,
      run level: low r 8/12, high r 18/73); s = rescue probability given a change (unknown, assumed equal at both points).
  net(point) = r_F(point) * c(point) * s   (Delta_S = 0: success runs changed 0/4 and 0/30)
  matching net(E+m @ high) = net(E+ @ low)  =>  p = (r_F,low * c_low) / (r_F,high * c_high)      -- s cancels.
s is calibrated to the frozen low-r assumption Delta_F = 0.20 (s = 0.20 / c_low = 0.30) only to fill the table.
Cost accountings (SU per decision, fork side): branches n*(2*c_branch) plus state acquisition n*c_state with
  (i)  shared pool: c_state = c_run / r_reach / 5   (4 edits + A0 share one h0 pool)
  (ii) dedicated:   c_state = c_run / r_reach       (r_reach = share of runs that reach the trigger; prop. to 1/r)
  (ii') dedicated, harvest only on tasks where the trigger fires (low r: cluster tasks, r_reach 0.57)
Outcome-level acceptors get the same SU as full runs over the 65 tasks. Efficiency = (SE_stat / SE_ours)^2 at equal SU.
    python3 scripts/tau3/dq2_predict_rev1.py -> experiments/tau3-DQ/dq2_predictions_rev1.json
"""
import json, math
from statistics import NormalDist
N = NormalDist()
W_task, W_post, c_run, n_tasks = 0.119, 0.10, 6.0, 65
C_BRANCH = (4.0, 6.0, 7.5)
c_low, c_high = 8 / 12, 18 / 73
rF_low, rS_low, rF_high, rS_high = 12 / 140, 4 / 140, 0.53, 0.28
s = 0.20 / c_low
p = (rF_low * c_low) / (rF_high * c_high)

def mix(cc, ss):  # per-state effect: ss with prob cc, else 0 -> mean, variance (tau^2)
    return cc * ss, cc * ss * ss - (cc * ss) ** 2

dF_hi, t_hi = mix(c_high, s); dF_m, t_m = mix(p * c_high, s)
EDITS = {
    "low": {"E+": dict(dF=0.20, tauF=0.08, dS=0.0, tauS=0.02), "E+w": dict(dF=0.08, tauF=0.05, dS=0.0, tauS=0.02),
            "E0": dict(dF=0.0, tauF=0.0, dS=0.0, tauS=0.0), "E-": dict(dF=0.0, tauF=0.02, dS=-0.40, tauS=0.08)},
    "high": {"E+ (frozen assumption dF=0.20)": dict(dF=0.20, tauF=0.08, dS=0.0, tauS=0.02),
             "E+ (change-rate model)": dict(dF=dF_hi, tauF=t_hi, dS=0.0, tauS=0.02),
             "E+m (p=%.3f, change-rate model)" % p: dict(dF=dF_m, tauF=t_m, dS=0.0, tauS=0.02),
             "E0": dict(dF=0.0, tauF=0.0, dS=0.0, tauS=0.0), "E-": dict(dF=0.0, tauF=0.02, dS=-0.40, tauS=0.08)}}
PTS = {"low": dict(rF=rF_low, rS=rS_low, nF=45, nS=20, cluster=13, cro_bias=0.09, reach=16 / 140, reach_t=0.57),
       "high": dict(rF=rF_high, rS=rS_high, nF=45, nS=20, cluster=65, cro_bias=0.16, reach=0.81, reach_t=0.81)}
CRO_FIX, CRO_GUARD, CRO_GUARD_FAIL = 4, 2, 0.235

def se_stat(net, cl, su):
    kc = su / c_run / n_tasks
    frac = cl / n_tasks
    d = net / frac if frac < 1 else net
    return math.sqrt((W_task * (1 / kc + 1 / 4) + frac * (1 - frac) * d * d) / n_tasks)

def pw(net, se, z):
    return 1 - N.cdf(z - net / se)

out = {}
for cb in C_BRANCH:
    for pn, pt in PTS.items():
        n = pt["nF"] + pt["nS"]
        for en, e in EDITS[pn].items():
            net = pt["rF"] * e["dF"] + pt["rS"] * e["dS"]
            seF = math.sqrt((2 * W_post + e["tauF"]) / pt["nF"]); seS = math.sqrt((2 * W_post + e["tauS"]) / pt["nS"])
            se_o = math.sqrt((pt["rF"] * seF) ** 2 + (pt["rS"] * seS) ** 2)
            pf = min(1.0, pt["cro_bias"] + e["dF"]); qg = min(1.0, max(0.0, CRO_GUARD_FAIL - e["dS"]))
            need = math.ceil(0.67 * CRO_FIX)
            p_cro = sum(math.comb(CRO_FIX, j) * pf ** j * (1 - pf) ** (CRO_FIX - j) for j in range(need, CRO_FIX + 1)) * (1 - qg) ** CRO_GUARD
            row = {"net_pp": round(100 * net, 2), "SE_ours_pp": round(100 * se_o, 2),
                   "P_accept_ours(Bonf z=2.50)": round(pw(net, se_o, 2.50), 3), "P_accept_CRO(4+2)": round(p_cro, 3)}
            br = n * 2 * cb
            for acc, cs in (("(0) branches only", 0.0), ("(i) shared pool /5", c_run / pt["reach"] / 5),
                            ("(ii) dedicated, untargeted", c_run / pt["reach"]),
                            ("(ii') dedicated, trigger tasks only", c_run / pt["reach_t"])):
                su = br + n * cs
                ss = se_stat(net, pt["cluster"], su)
                row[acc] = {"SU": round(su), "SE_stat_pp": round(100 * ss, 2), "efficiency=(SEstat/SEours)^2": round((ss / se_o) ** 2, 2),
                            "P_accept_stat(2sigma)": round(pw(net, ss, 1.96), 3), "P_accept_AHE(strict>)": round(N.cdf(net / ss), 3)}
            out[f"c_branch={cb} | {pn} r | {en}"] = row
res = {"p_Em": round(p, 4), "c_low": c_low, "c_high": c_high, "s_calibrated": round(s, 3), "dF_high_model": round(dF_hi, 4),
       "dF_Em": round(dF_m, 4), "pred": out}
json.dump(res, open("experiments/tau3-DQ/dq2_predictions_rev1.json", "w"), indent=1)
print({k: v for k, v in res.items() if k != "pred"})
for k, v in out.items():
    if k.startswith("c_branch=6.0"):
        print(k, {a: v[a] for a in ("net_pp", "SE_ours_pp", "P_accept_ours(Bonf z=2.50)", "P_accept_CRO(4+2)")})
        for a in ("(0) branches only", "(i) shared pool /5", "(ii) dedicated, untargeted", "(ii') dedicated, trigger tasks only"):
            print("    ", a, v[a])

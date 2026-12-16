"""Paired bootstrap CIs for A stage 1 (state-level, vs resample N): python candidate_ci.py"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import candidate_score as C
D = C.D; P = C.P
ss, prepd = C.states(); X = {x["id"]: x for x in ss}; ids = set(X)
S = {}
for q in sorted(C.OUT.glob("samples*.jsonl")):
    for j in map(json.loads, open(q)):
        if "outs" in j: S.setdefault(j["cid"], {})[j["id"]] = j["outs"]
for pth, conds in ((D.P3B.SRC / "samples.jsonl", ("N", "Q")), (D.OUT / "samples.jsonl", ("D",))):
    for j in map(json.loads, open(pth)):
        if "outs" in j and j["cond"] in conds and j["id"] in ids: S.setdefault(j["cond"], {})[j["id"]] = j["outs"]
def w(outs, x): return float(np.mean([v for _, v in (P.classify(x, o["calls"], P.same_loose) for o in outs)]))
W = {c: {i: w(o, X[i]) for i, o in d.items()} for c, d in S.items()}
common = sorted(set.intersection(*[set(v) for v in W.values()]))
rng = np.random.default_rng(0)
B = rng.integers(0, len(common), (5000, len(common)))
def ci(vec):
    vec = np.array(vec); bs = vec[B].mean(1); return round(vec.mean()*100, 1), round(np.percentile(bs, 2.5)*100, 1), round(np.percentile(bs, 97.5)*100, 1)
res = {"n_common": len(common)}
for sub, f in (("all", lambda i: True), ("a0_wrong", lambda i: X[i]["a0_wrong"]), ("a0_right", lambda i: not X[i]["a0_wrong"])):
    cs = [i for i in common if f(i)]
    Bs = rng.integers(0, len(cs), (5000, len(cs)))
    out = {}
    for c in W:
        if c == "N": continue
        v = np.array([W["N"][i] - W[c][i] for i in cs]); bs = v[Bs].mean(1)
        out[c] = (round(v.mean()*100, 1), round(np.percentile(bs, 2.5)*100, 1), round(np.percentile(bs, 97.5)*100, 1))
    res[sub] = {"n": len(cs), "G1_vs_resample_pp[mean,lo,hi]": out}
o = ["O4", "O0", "O7", "O6"]; m = ["M26", "M22", "M21", "M30"]
best_o = max(o, key=lambda c: np.mean([W["N"][i] - W[c][i] for i in common]))
best_m = max(m, key=lambda c: np.mean([W["N"][i] - W[c][i] for i in common]))
res["best"] = {"O": best_o, "M": best_m, "M_minus_O_pp": ci([W[best_o][i] - W[best_m][i] for i in common]),
               "Mmean_minus_Omean_pp": ci([np.mean([W[c][i] for c in o]) - np.mean([W[c][i] for c in m]) for i in common])}
(C.OUT / "score_ci.json").write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))

# ---- post-hoc (exploratory): online-equivalent value per write state, natural a0 mix ----
# gate: a0_wrong - w_gate (a0 executes without the gate); prompt_addition / resample: n_resample - w (fresh draw either way)
rows = [x for x in D.states() if x["id"] in prepd and str(prepd[x["id"]]["n_parts"]) != "0"]
pw = float(np.mean([x["a0_wrong"] for x in rows]))
forms = {c["cid"]: c["form"] for c in C.cands()}
forms.update({"Q": "gate", "D": "gate"})
def val(c, i):
    a0 = float(X[i]["a0_wrong"])
    return (a0 - W[c][i]) if forms.get(c) != "prompt_addition" else (W["N"][i] - W[c][i])
wr = [i for i in common if X[i]["a0_wrong"]]; rt = [i for i in common if not X[i]["a0_wrong"]]
Bw = rng.integers(0, len(wr), (5000, len(wr))); Br = rng.integers(0, len(rt), (5000, len(rt)))
nat = {}
for c in W:
    if c == "N": continue
    a = np.array([val(c, i) for i in wr]); b = np.array([val(c, i) for i in rt])
    bs = pw * a[Bw].mean(1) + (1 - pw) * b[Br].mean(1)
    nat[c] = [round((pw * a.mean() + (1 - pw) * b.mean()) * 100, 2), round(np.percentile(bs, 2.5) * 100, 2),
              round(np.percentile(bs, 97.5) * 100, 2), "fix_on_wrong", round(a.mean() * 100, 1), "harm_on_right", round(b.mean() * 100, 1)]
res["natural_mix"] = {"p_a0_wrong": round(pw, 3), "value_pp_per_write_state": nat}
(C.OUT / "score_ci.json").write_text(json.dumps(res, indent=1))
for c, v in sorted(nat.items(), key=lambda kv: -kv[1][0]): print(c, forms.get(c), v)
print("p_a0_wrong", pw)

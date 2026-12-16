"""Recoverable-space analysis (docs/tau3_recoverable_prereg.md):  python recover_analyze.py [--runs recover1]"""
import argparse
import glob
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import forkfix as FF  # noqa: E402
import annotate_failures as AF  # noqa: E402

HE = HERE.parents[1]
OUT = HE / "experiments/tau3-recover"
RUNS = Path("/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau3-runs")
CUTS = ("A1", "B1", "A2", "C")


def block_sig(msgs, start):
    """Tool-name sequence of the agent's block from `start` up to the next user message ('TEXT' for a reply)."""
    sig = []
    for m in msgs[start:]:
        if m.get("role") == "user":
            break
        if m.get("role") == "assistant":
            cs = AF._calls(m)
            sig += [c["name"] for c in cs] if cs else ["TEXT"]
    return tuple(sig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["recover1"])
    ap.add_argument("--start-run", default=None, help="fresh from-start run (deviation 19:40): V(start) := its mean")
    a = ap.parse_args()
    meta = {m["traj"]: m for m in json.load(open(OUT / "meta.json"))}
    paths = {Path(json.loads(l)["path"]).parents[1].name: json.loads(l)["path"]
             for l in open(HE / "experiments/tau3-loopSD/samples.jsonl")}
    ok = defaultdict(list)       # (traj, cut) -> [0/1]
    first = defaultdict(list)    # (traj, cut) -> [(sig, ok)]
    seen = set()
    for name in a.runs + ([a.start_run] if a.start_run else []):
        for p in glob.glob(str(RUNS / f"{name}-V/*/tau2/results.json")):
            for s in json.load(open(p))["simulations"]:
                if s["task_id"] in seen:
                    continue
                seen.add(s["task_id"])
                FF.apply(s, f"{name}-V")
                traj, cut, _ = s["task_id"].rsplit("__", 2)
                r = float((s.get("reward_info") or {}).get("reward") or 0) >= 1.0
                ok[(traj, cut)].append(r)
                if cut in meta[traj]["cuts"]:
                    i = meta[traj]["cuts"][cut]
                    first[(traj, cut)].append((block_sig(s["messages"], i), r))
    res = {"n_rollouts": len(seen), "per_traj": {}}
    rows = []
    for traj, m in meta.items():
        raw = m["cuts_raw"]
        V = {}
        for c in CUTS:
            if c in raw:
                src = next((k for k, v in m["cuts"].items() if v == raw[c]), None)  # controls lack B1/A2
                v = ok.get((traj, src)) if src else None
                V[c] = float(np.mean(v)) if v else None
        n_succ = round(m["task_success_rate"] * 4)
        V["start"] = n_succ / 3 if m["kind"] == "luck" else 0.0  # leave-one-out over the other 3 E1v2 trials
        if a.start_run and m["kind"] == "luck":
            vs = ok.get((traj, "S"))
            V["start_loo"] = V["start"]
            V["start"] = float(np.mean(vs)) if vs else None
        row = {"traj": traj, "kind": m["kind"], "V": V, "n": {c: len(ok.get((traj, c), [])) for c in m["cuts"]},
               "mixed": m["users_between_A2_C"] > 0}
        g = lambda x, y: None if V.get(x) is None or V.get(y) is None else V[x] - V[y]  # noqa: E731
        row["drop"] = {"u1": g("start", "A1"), "a1": g("A1", "B1"), "u2": g("B1", "A2"), "r": g("A2", "C")}
        # original agent block at A1, and the per-branch blocks there
        M = json.loads(Path(paths[traj]).read_text())["messages"]
        row["orig_sig_A1"] = list(block_sig(M, m["cuts"]["A1"]))
        row["A1_branches"] = [[list(sg), r] for sg, r in first.get((traj, "A1"), [])]
        rows.append(row)
        res["per_traj"][traj] = row
    luck = [r for r in rows if r["kind"] == "luck"]
    rob = [r for r in rows if r["kind"] == "robust"]
    rng = np.random.default_rng(0)

    def boot(f, rs, B=5000):
        vals = []
        for _ in range(B):
            s = [rs[i] for i in rng.integers(0, len(rs), len(rs))]
            v = f(s)
            if v is not None and np.isfinite(v):
                vals.append(v)
        return [round(float(f(rs)), 3), round(float(np.percentile(vals, 2.5)), 3), round(float(np.percentile(vals, 97.5)), 3)]

    mean_v = lambda c: (lambda rs: np.mean([r["V"][c] for r in rs if r["V"].get(c) is not None]))  # noqa: E731
    withC = [r for r in luck if r["V"].get("C") is not None and r["V"].get("A1") is not None]
    res["V_mean_luck"] = {c: boot(mean_v(c), luck) for c in ("start", "A1", "B1", "A2", "C")}
    res["R1"] = {"V_C": boot(mean_v("C"), withC),
                 "V_A1_minus_V_C": boot(lambda rs: np.mean([r["V"]["A1"] - r["V"]["C"] for r in rs]), withC),
                 "n_traj": len(withC)}

    def share(rs):
        E = U = 0.0
        for r in rs:
            d = r["drop"]
            U += (d["u1"] or 0) + (d["u2"] or 0)
            E += (d["a1"] or 0) + ((d["r"] or 0) if not r["mixed"] else 0)
        return E / (E + U) if (E + U) > 0 else np.nan

    def comp(rs, key, cond=lambda r: True):
        v = [r["drop"][key] for r in rs if r["drop"][key] is not None and cond(r)]
        return np.mean(v) if v else np.nan

    res["R2"] = {"executor_share": boot(share, luck),
                 "mean_drop": {"u1_start_A1(user)": boot(lambda rs: comp(rs, "u1"), luck),
                               "a1_A1_B1(executor)": boot(lambda rs: comp(rs, "a1"), luck),
                               "u2_B1_A2(user)": boot(lambda rs: comp(rs, "u2"), luck),
                               "r_A2_C_exec_only": boot(lambda rs: comp(rs, "r", lambda r: not r["mixed"]), luck),
                               "r_A2_C_mixed": boot(lambda rs: comp(rs, "r", lambda r: r["mixed"]), luck)},
                 "n_exec_only_A2C": sum(1 for r in luck if not r["mixed"] and r["drop"]["r"] is not None),
                 "n_mixed_A2C": sum(1 for r in luck if r["mixed"] and r["drop"]["r"] is not None)}
    res["R3"] = {c: round(float(np.mean([r["V"][c] for r in rob if r["V"].get(c) is not None])), 3) for c in ("A1", "C")}
    # R4: concentration of the decline start -> C (luck, all intervals known)
    conc = []
    for r in luck:
        ds = [v for v in r["drop"].values() if v is not None]
        tot = r["V"]["start"] - (r["V"].get("C") if r["V"].get("C") is not None else 0)
        if tot > 0 and ds:
            conc.append(max(ds) / tot)
    res["R4"] = {"max_interval_share_median": round(float(np.median(conc)), 3) if conc else None,
                 "n_traj_max_share_ge_0.6": int(sum(c >= 0.6 for c in conc)), "n": len(conc)}
    # R5 (A1): do branches that repeat the original first block fail more than those that deviate?
    same, diff = [], []
    for r in luck:
        for sg, k in r["A1_branches"]:
            (same if sg == r["orig_sig_A1"] else diff).append(k)
    res["R5_A1_first_block"] = {"same_as_orig": [len(same), round(float(np.mean(same)), 3) if same else None],
                                "different": [len(diff), round(float(np.mean(diff)), 3) if diff else None]}
    if a.start_run:
        res["V_start_fresh_vs_loo"] = boot(lambda rs: np.mean([r["V"]["start"] - r["V"]["start_loo"] for r in rs]), luck)
    (OUT / ("analysis_freshstart.json" if a.start_run else "analysis.json")).write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps({k: v for k, v in res.items() if k != "per_traj"}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()

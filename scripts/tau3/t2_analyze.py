"""T2 analysis (docs/tau3_T2_prereg.md) -> experiments/tau3-T1/analysis_T2.json"""
import json
import re
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import annotate_failures as AF  # noqa: E402
import t1_analyze as T  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "experiments/tau3-T1"
meta = {m["branch_id"]: m for m in json.load(open(OUT / "branch_meta.json"))}


def canon(a):
    a = dict(a)
    if isinstance(a.get("arguments"), str):
        try:
            a["arguments"] = json.loads(a["arguments"])
        except Exception:
            pass
    return json.dumps(a, sort_keys=True)


def eps(prefixes, arm):
    out = {}
    for pf in prefixes:
        for d in sorted(T.RUNS.glob(f"{pf}-{arm}/2026-*/task_*")):
            bid = "__".join(d.name.split("__")[:2])
            if bid in out or bid not in meta or not (d / "verifier/reward.txt").exists():
                continue
            gold = meta[bid]["gold"]
            calls = T.trace_calls(json.loads((d / "agent/nexau_in_memory_tracer.cleaned.json").read_text()))
            g = [c for c in calls if T.is_gated(c)]
            ex = [c for c in g if "[Not executed" not in c["out"] and "[Locked]" not in c["out"]]
            gated_wrong = [c for c in g if "[Not executed" in c["out"] and not AF.matches_gold(c, gold)]
            unchanged = sum(any(x["name"] == c["name"] and canon(x["arguments"]) == canon(c["arguments"]) for x in ex)
                            for c in gated_wrong)
            fixed = sum((not any(x["name"] == c["name"] and canon(x["arguments"]) == canon(c["arguments"]) for x in ex))
                        and any(T.key(x["name"], x["arguments"]) == T.key(c["name"], c["arguments"]) and AF.matches_gold(x, gold)
                                for x in ex) for c in gated_wrong)
            irr = [c for c in ex if not AF.matches_gold(c, gold) and (c["name"] == "transfer_to_human_agents" or
                   re.search(r"close|cancel", json.dumps(c["arguments"])))]
            out[bid] = {"ok": (d / "verifier/reward.txt").read_text().strip() in ("1", "1.0"),
                        "first_correct": AF.matches_gold(g[0], gold) if g else None,
                        "wrong_exec": sum(not AF.matches_gold(c, gold) for c in ex),
                        "later_wrong": any(not AF.matches_gold(c, gold) for c in ex[1:]),
                        "irrev_wrong": len(irr) > 0, "gw": len(gated_wrong), "gw_unchanged": unchanged, "gw_fixed": fixed}
    return out


def boot(diff, by_task, tasks, rng, B=2000):
    v = [diff[np.concatenate([by_task[t] for t in rng.choice(tasks, len(tasks))])].mean() for _ in range(B)]
    return [float(np.percentile(v, 2.5) * 100), float(np.percentile(v, 97.5) * 100)]


def main():
    arms = ["h0", "K0", "NOTE"]
    E = {a: eps(["T2"], a) for a in arms}
    common = sorted(set.intersection(*[set(E[a]) for a in arms]))
    tasks = sorted({meta[b]["task"] for b in common})
    by_task = {t: [i for i, b in enumerate(common) if meta[b]["task"] == t] for t in tasks}
    J = {a: np.array([E[a][b]["ok"] for b in common], float) for a in arms}
    rng = np.random.default_rng(0)
    res = {"n": len(common), "n_tasks": len(tasks), "J": {a: float(J[a].mean()) for a in arms}}
    for x, y in (("K0", "h0"), ("NOTE", "h0"), ("NOTE", "K0")):
        d = J[x] - J[y]
        res[f"{x}-{y}"] = [float(d.mean() * 100), boot(d, by_task, tasks, rng)]
    # pooled with T1 (BF16) on the same branches: per-branch mean of the two differences
    E1 = {a: {} for a in ["h0", "K0"]}
    for a in E1:
        for pf in ["T1", "T1b"]:
            for b, e in T.load(pf, a, meta).items():
                E1[a].setdefault(b, e)
    pb = [b for b in common if b in E1["h0"] and b in E1["K0"]]
    d1 = np.array([E1["K0"][b]["ok"] - E1["h0"][b]["ok"] for b in pb], float)
    d2 = np.array([E["K0"][b]["ok"] - E["h0"][b]["ok"] for b in pb], float)
    bt = {t: [i for i, b in enumerate(pb) if meta[b]["task"] == t] for t in sorted({meta[b]["task"] for b in pb})}
    res["pooled_K0-h0_T1T2"] = [float(((d1 + d2) / 2).mean() * 100), boot((d1 + d2) / 2, bt, sorted(bt), rng), len(pb)]
    res["T1_K0-h0_same_branches"] = float(d1.mean() * 100)
    res["h0_agreement_T1_vs_T2"] = float(np.mean([E1["h0"][b]["ok"] == E["h0"][b]["ok"] for b in pb]))
    # failure-conditioned claim vs truth
    h = J["h0"]
    for a in ["K0", "NOTE"]:
        x = J[a]
        res[f"failcond_{a}"] = {"claim_pp": float(((1 - h) * x).mean() * 100), "break_pp": float((h * (1 - x)).mean() * 100),
                                "true_pp": float((x - h).mean() * 100)}
    med = {}
    for a in arms:
        rows = [E[a][b] for b in common]
        fc = [r for r in rows if r["first_correct"]]
        med[a] = {"first_correct": float(np.mean([r["first_correct"] for r in rows if r["first_correct"] is not None])),
                  "later_wrong_given_first_correct": float(np.mean([r["later_wrong"] for r in fc])) if fc else None,
                  "any_wrong_exec": float(np.mean([r["wrong_exec"] > 0 for r in rows])),
                  "irreversible_wrong": float(np.mean([r["irrev_wrong"] for r in rows])),
                  "gated_wrong": int(sum(r["gw"] for r in rows)), "gated_wrong_unchanged": int(sum(r["gw_unchanged"] for r in rows)),
                  "gated_wrong_fixed": int(sum(r["gw_fixed"] for r in rows))}
    res["mediators"] = med
    (OUT / "analysis_T2.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()

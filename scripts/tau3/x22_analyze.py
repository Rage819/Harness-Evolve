"""2x2 retest analysis (docs/x22_chg1_chg2_prereg.md §2). Reads only block-arms with a 'done' marker.

Primary: E1 (chg-1 main), E2 (chg-2 main), I (interaction) on the 4 predicted tasks, permutation tests (10,000, two-sided).
Secondary: per-task rates, 095 h0c1 vs h0 (one-sided Fisher, 'lower'), chg-1 note firing rate, block sensitivity,
termination / exception counts, done-marker time vs job end."""
import glob
import json
import os
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "experiments/x22-chg1-chg2"
ARMS = ["h0", "h0c1", "h3", "h1"]          # (c1, c2): h0 (0,0) h0c1 (1,0) h3 (0,1) h1 (1,1)
C1 = {"h0": 0, "h0c1": 1, "h3": 0, "h1": 1}
C2 = {"h0": 0, "h0c1": 0, "h3": 1, "h1": 1}
PRED = ["task_083", "task_044", "task_028", "task_101"]
OTHER = ["task_095", "task_002", "task_090"]
NOTE = "[KB_search note] No new documents"
N_PERM = 10000


def reward(res):
    v = res.get("verifier_result") or {}
    r = v.get("rewards")
    if isinstance(r, dict):
        r = r.get("reward", next(iter(r.values()), None))
    return 1 if (r or 0) >= 1 else 0


def load():
    rows, meta = [], []
    for arm in ARMS:
        for b in range(4):
            d = ROOT / "runs" / arm / f"block{b}"
            if not (d / "done").exists():
                meta.append((arm, b, "NOT DONE"))
                continue
            meta.append((arm, b, os.path.getmtime(d / "done")))
            for f in glob.glob(str(d / "jobs/*/task_*__*/result.json")):
                res = json.load(open(f))
                tdir = Path(f).parent
                fired = None
                tr = tdir / "agent/nexau_in_memory_tracer.cleaned.json"
                if tr.exists():
                    fired = NOTE in tr.read_text(errors="ignore")
                rows.append(dict(arm=arm, block=b, task=res["task_name"] if res["task_name"].startswith("task_")
                                 else "task_" + res["task_name"].split("_")[-1].zfill(3),
                                 r=reward(res), term=res.get("termination_reason"),
                                 exc=res.get("exception_info") is not None, fired=fired))
    return rows, meta


def rate(rows, arm, task):
    x = [r["r"] for r in rows if r["arm"] == arm and r["task"] == task]
    return (sum(x) / len(x) if x else float("nan")), len(x)


def stats(rows, tasks):
    R = {(a, t): rate(rows, a, t)[0] for a in ARMS for t in tasks}
    e1 = sum((R["h0c1", t] - R["h0", t]) + (R["h1", t] - R["h3", t]) for t in tasks) / 2 / len(tasks)
    e2 = sum((R["h3", t] - R["h0", t]) + (R["h1", t] - R["h0c1", t]) for t in tasks) / 2 / len(tasks)
    i = sum((R["h1", t] - R["h3", t]) - (R["h0c1", t] - R["h0", t]) for t in tasks) / len(tasks)
    return e1, e2, i


def perm(rows, tasks, which, rng):
    obs = stats(rows, tasks)[which]
    sub = [dict(r) for r in rows if r["task"] in tasks]
    hits = 0
    for _ in range(N_PERM):
        for t in tasks:
            if which == 0:    # permute chg-1 label within task x chg-2 level
                for lv in (0, 1):
                    g = [r for r in sub if r["task"] == t and C2[r["arm"]] == lv]
                    lab = [r["arm"] for r in g]; rng.shuffle(lab)
                    for r, a in zip(g, lab): r["parm"] = a
            elif which == 1:  # permute chg-2 label within task x chg-1 level
                for lv in (0, 1):
                    g = [r for r in sub if r["task"] == t and C1[r["arm"]] == lv]
                    lab = [r["arm"] for r in g]; rng.shuffle(lab)
                    for r, a in zip(g, lab): r["parm"] = a
            else:             # full permutation of the task's runs
                g = [r for r in sub if r["task"] == t]
                lab = [r["arm"] for r in g]; rng.shuffle(lab)
                for r, a in zip(g, lab): r["parm"] = a
        s = stats([dict(r, arm=r["parm"]) for r in sub], tasks)[which]
        if abs(s) >= abs(obs) - 1e-12:
            hits += 1
    return obs, (hits + 1) / (N_PERM + 1)


def fisher_lower(a1, n1, a0, n0):
    """One-sided P(X <= a1) for h0c1 passes a1/n1 vs h0 a0/n0 (hypergeometric)."""
    from math import comb
    K, N = a1 + a0, n1 + n0
    return sum(comb(K, x) * comb(N - K, n1 - x) for x in range(0, a1 + 1)) / comb(N, n1)


def main():
    rows, meta = load()
    rng = random.Random(20261123)
    out = {"meta": [(a, b, m) for a, b, m in meta], "n_rows": len(rows)}
    print("block-arm done markers:")
    for a, b, m in meta:
        print(f"  {a:5s} block{b}: {m if isinstance(m, str) else __import__('time').ctime(m)}")
    print("\nper-task pass (passes/n):")
    tab = {}
    for t in PRED + OTHER:
        line = []
        for a in ARMS:
            x = [r["r"] for r in rows if r["arm"] == a and r["task"] == t]
            tab[f"{a}|{t}"] = [sum(x), len(x)]
            line.append(f"{a}={sum(x)}/{len(x)}")
        print(f"  {t}: " + "  ".join(line))
    out["per_task"] = tab
    print("\nprimary (4 predicted tasks):")
    for k, name in enumerate(["E1 chg-1 main", "E2 chg-2 main", "I interaction"]):
        o, p = perm(rows, PRED, k, rng)
        out[name] = dict(obs=o, p=p)
        print(f"  {name}: {o:+.3f}  p={p:.4f}")
    h1p = sum(tab[f"h1|{t}"][0] for t in PRED)
    out["h1_pred_total"] = h1p
    print(f"  h1 predicted-task total passes: {h1p}/{sum(tab[f'h1|{t}'][1] for t in PRED)}")
    a1, n1 = tab["h0c1|task_095"]; a0, n0 = tab["h0|task_095"]
    pf = fisher_lower(a1, n1, a0, n0) if n1 and n0 else float("nan")
    out["095"] = dict(h0c1=[a1, n1], h0=[a0, n0], diff=(a1 / n1 - a0 / n0) if n1 and n0 else None, p_lower=pf)
    print(f"\n095: h0c1 {a1}/{n1} vs h0 {a0}/{n0}  one-sided Fisher (lower) p={pf:.3f}")
    print("\nchg-1 note fired (runs with trace):")
    for a in ("h0c1", "h1", "h0", "h3"):
        f = [r["fired"] for r in rows if r["arm"] == a and r["fired"] is not None]
        print(f"  {a}: {sum(f)}/{len(f)}")
        out[f"note_{a}"] = [sum(f), len(f)]
    print("\nblock sensitivity (pass rate over all 7 tasks, blocks 0-1 vs 2-3):")
    for a in ARMS:
        e = [r["r"] for r in rows if r["arm"] == a and r["block"] < 2]
        l = [r["r"] for r in rows if r["arm"] == a and r["block"] >= 2]
        print(f"  {a}: {sum(e)}/{len(e)} vs {sum(l)}/{len(l)}")
        out[f"blocks_{a}"] = [[sum(e), len(e)], [sum(l), len(l)]]
    print("\ntermination / exceptions:")
    for a in ARMS:
        c = Counter(r["term"] for r in rows if r["arm"] == a)
        ex = sum(r["exc"] for r in rows if r["arm"] == a)
        print(f"  {a}: {dict(c)}  exceptions={ex}")
        out[f"term_{a}"] = dict(c, exceptions=ex)
    json.dump(out, open(ROOT / "x22_analysis.json", "w"), indent=1, default=str)


if __name__ == "__main__":
    main()

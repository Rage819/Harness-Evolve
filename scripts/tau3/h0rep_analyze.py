"""docs/h0_orion_rep_prereg.md §2: h0 on the new server (4 seeds x k=2, 30 tasks) vs old-server h0 (it1 + s301)."""
import glob
import json
from math import comb
from pathlib import Path

HE = Path(__file__).resolve().parents[2]
OLD = [HE / f"experiments/tau3-v2/labels_{r}.json" for r in ("loop-it1", "h0-evo-s301")]
TGT = ["task_066", "task_067", "task_068"]


def fisher2(a, n, b, m):
    K, N = a + b, n + m
    pr = lambda x: comb(K, x) * comb(N - K, n - x) / comb(N, n)  # noqa: E731
    p0 = pr(a)
    return min(1.0, sum(pr(x) for x in range(max(0, K - m), min(K, n) + 1) if pr(x) <= p0 + 1e-12))


def main():
    old = [dict(task=r["task"], r=int((r.get("reward") or 0) >= 1), term=r.get("termination")) for f in OLD for r in json.load(open(f))]
    new = []
    for d in sorted(glob.glob(str(HE / "experiments/h0-orion-rep/s*"))):
        if ".partial" in d or not Path(d, "done").exists():
            print("skip (not done):", d); continue
        for f in glob.glob(d + "/jobs/*/task_*__*/result.json"):
            x = json.load(open(f))
            rw = (x.get("verifier_result") or {}).get("rewards") or {}
            new.append(dict(seed=Path(d).name, task=x["task_name"], r=int((rw.get("reward") or 0) >= 1),
                            term=x.get("termination_reason"), exc=x.get("exception_info") is not None))
    T = sorted({r["task"] for r in old})
    out = {"n_new": len(new), "n_old": len(old)}
    print(f"overall: new {sum(r['r'] for r in new)}/{len(new)}  old {sum(r['r'] for r in old)}/{len(old)}")
    for s in sorted({r['seed'] for r in new}):
        x = [r for r in new if r["seed"] == s]
        print(f"  {s}: {sum(r['r'] for r in x)}/{len(x)}  max_steps {sum(r['term']=='max_steps' for r in x)}  exc {sum(r['exc'] for r in x)}")
    print("\nper task (new /8 vs old /4), Fisher two-sided:")
    sig, per = [], {}
    for t in T:
        a, n = sum(r["r"] for r in new if r["task"] == t), sum(r["task"] == t for r in new)
        b, m = sum(r["r"] for r in old if r["task"] == t), sum(r["task"] == t for r in old)
        ms_n = sum(r["term"] == "max_steps" for r in new if r["task"] == t)
        ms_o = sum(r["term"] == "max_steps" for r in old if r["task"] == t)
        p = fisher2(a, n, b, m) if n and m else float("nan")
        per[t] = dict(new=[a, n], old=[b, m], p=p, max_steps_new=ms_n, max_steps_old=ms_o)
        if p < 0.05:
            sig.append(t)
        print(f"  {t}: new {a}/{n}  old {b}/{m}  p={p:.3f}  max_steps new {ms_n} old {ms_o}{'  *' if p < 0.05 else ''}")
    ms_new = sum(r["term"] == "max_steps" for r in new if r["task"] in TGT)
    ms_old = sum(r["term"] == "max_steps" for r in old if r["task"] in TGT)
    n_t = sum(r["task"] in TGT for r in new)
    print(f"\n066-068 max_steps: new {ms_new}/{n_t}  old {ms_old}/{sum(r['task'] in TGT for r in old)}")
    print(f"tasks with p<0.05: {len(sig)} {sig}")
    a044 = per.get("task_044", {}).get("new", [0, 0])[0]
    if a044 >= 5 and ms_new <= 6:
        verdict = "S"
    elif a044 <= 2 and ms_new >= 14:
        verdict = "X"
    else:
        verdict = "mixed"
    print(f"verdict (prereg §3): {verdict}; single-task inconsistent (>=4 sig): {len(sig) >= 4}")
    print("terminations new:", {k: sum(r['term'] == k for r in new) for k in {r['term'] for r in new}},
          "exceptions:", sum(r["exc"] for r in new))
    out.update(per_task=per, ms_066_068=[ms_new, n_t, ms_old], sig=sig, verdict=verdict)
    json.dump(out, open(HE / "experiments/h0-orion-rep/h0rep_analysis.json", "w"), indent=1)


if __name__ == "__main__":
    main()

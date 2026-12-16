"""Entry A, late-round hypothesis (docs/entryA_lateround_prereg.md): turn a prepared RQ run dir (the real loop's round-1
proposer input, verbatim) into L-mid / L-high by treating tasks as fixed. CPU, $0, no LLM.

L-mid  ("LM"): label-audit 'valid' tasks are fixed.  L-high ("LH"): valid + unaudited tasks are fixed (only the
questionable tasks keep their failures).  For a fixed task: its failing trial dirs, its detail file, its debugger bullet
(query §4 and overview.md), and its failing simulations in tau2/results.json and result.json are removed; passing trials
are kept. Query §1/§2/§6/§7, the overview header and evolution_history.md's iteration-1 block are recomputed from the
same counting rules as the original. Every other byte is unchanged.
    python3 scripts/tau3/entryA_late.py check   # dry run: print the recomputed blocks for both levels
"""
import json, re, shutil, sys
from pathlib import Path

VALID = ["task_028", "task_029", "task_041", "task_044", "task_048", "task_062", "task_067", "task_101"]
QUEST = ["task_040", "task_053", "task_068", "task_070", "task_077", "task_088"]
UNAUD = ["task_050", "task_066", "task_081", "task_083", "task_090"]
PASSED = ["task_001", "task_002", "task_004", "task_005", "task_006", "task_008", "task_017", "task_076", "task_093", "task_095"]
EXC = ["task_102"]
K = 2
ORIG_FAILS = {"task_028": 1, "task_050": 1, "task_081": 1, "task_090": 1}  # partial: 1 of 2 failed; all others in the lists failed 2/2


def fixed(level):
    return VALID if level == "LM" else VALID + UNAUD


def stats(level):
    fx = set(fixed(level))
    failing = [t for t in VALID + QUEST + UNAUD if t not in fx]
    partial = [t for t in failing if t in ORIG_FAILS]
    zero = [t for t in failing if t not in ORIG_FAILS]
    allpass = sorted(PASSED + [t for t in fx])
    n_fail = sum(ORIG_FAILS.get(t, 2) for t in failing)
    n_exc = 2
    n_trials = 60
    n_pass = n_trials - n_exc - n_fail
    tasks_any_pass = len(allpass) + len(partial)
    return dict(failing=sorted(failing), partial=sorted(partial), zero=sorted(zero), allpass=allpass, n_fail=n_fail,
                n_pass=n_pass, n_exc=n_exc, n_trials=n_trials, p1=100 * n_pass / n_trials, p2=100 * tasks_any_pass / 30)


def rewrite_query(q, level):
    s = stats(level); fx = set(fixed(level))
    q = q.replace("- Pass rate: **40.0%**", f"- Pass rate: **{s['p1']:.1f}%**")
    q = q.replace("- **Pass@k**: pass@1=40.0% | pass@2=46.7%", f"- **Pass@k**: pass@1={s['p1']:.1f}% | pass@2={s['p2']:.1f}%")
    q = q.replace("- Tasks: 10 all-pass | 19 has-failure | 1 exception", f"- Tasks: {len(s['allpass'])} all-pass | {len(s['failing'])} has-failure | 1 exception")
    q = q.replace("- Per-trial stats: 24 pass, 34 fail, 2 exception out of 60 trials (trial pass rate: 40.0%)",
                  f"- Per-trial stats: {s['n_pass']} pass, {s['n_fail']} fail, 2 exception out of 60 trials (trial pass rate: {s['p1']:.1f}%)")
    q = q.replace("### ✅ Passed (10) — all 2 rollouts passed\ntask_001, task_002, task_004, task_005, task_006, task_008, task_017, task_076, task_093, task_095",
                  f"### ✅ Passed ({len(s['allpass'])}) — all 2 rollouts passed\n" + ", ".join(s["allpass"]))
    q = q.replace("### ❌ Failed (19) - Primary optimization target", f"### ❌ Failed ({len(s['failing'])}) - Primary optimization target")
    # partial-pass block
    m = re.search(r"#### Partial pass \(4\) — high-priority targets\n(\*\*Action required\*\*.*?\n)((?:- task_\d+: 1/2 passed.*\n)+)", q)
    assert m, "partial block"
    lines = [l for l in m.group(2).splitlines(keepends=True) if l[2:10] not in fx]
    q = q.replace(m.group(0) + ("\n" if not lines else ""), (f"#### Partial pass ({len(lines)}) — high-priority targets\n" + m.group(1) + "".join(lines)) if lines else "")
    q = q.replace("#### Zero pass (15) — failed all 2 rollouts\ntask_029, task_040, task_041, task_044, task_048, task_053, task_062, task_066, task_067, task_068, task_070, task_077, task_083, task_088, task_101",
                  f"#### Zero pass ({len(s['zero'])}) — failed all 2 rollouts\n" + ", ".join(s["zero"]))
    q = q.replace("Analyzed 29 tasks (19 debug + 10 summary).", f"Analyzed {len(s['failing']) + 10} tasks ({len(s['failing'])} debug + 10 summary).")
    q = "".join(l for l in q.splitlines(keepends=True) if not any(l.startswith(f"- **{t}** (") for t in fx))
    q = q.replace("- Best pass rate: **40.0%** (iteration 1)", f"- Best pass rate: **{s['p1']:.1f}%** (iteration 1)")
    q = q.replace("- Stable pass: 10\n- Stable fail: 19", f"- Stable pass: {len(s['allpass'])}\n- Stable fail: {len(s['failing'])}")
    return q


def rewrite_overview(o, level):
    s = stats(level); fx = set(fixed(level))
    o = o.replace("Analyzed 29 tasks (19 debug + 10 summary).", f"Analyzed {len(s['failing']) + 10} tasks ({len(s['failing'])} debug + 10 summary).")
    return "".join(l for l in o.splitlines(keepends=True) if not any(l.startswith(f"- **{t}** (") for t in fx))


def rewrite_history(h, level):
    s = stats(level)
    h = h.replace("- pass@1=40.0% | pass@2=46.7%", f"- pass@1={s['p1']:.1f}% | pass@2={s['p2']:.1f}%")
    h = h.replace("- 30 tasks breakdown: 10 tasks passed all 2 rollouts; 4 tasks passed 1 of 2 rollouts; 15 tasks failed all 2 rollouts; 1 tasks hit exception",
                  f"- 30 tasks breakdown: {len(s['allpass'])} tasks passed all 2 rollouts; {len(s['partial'])} tasks passed 1 of 2 rollouts; {len(s['zero'])} tasks failed all 2 rollouts; 1 tasks hit exception")
    h = h.replace("- Per-trial pass rate: 40.0% (24/60 trials)", f"- Per-trial pass rate: {s['p1']:.1f}% ({s['n_pass']}/60 trials)")
    h = h.replace("- ✅ All passed (10): task_001, task_002, task_004, task_005, task_006, task_008, task_017, task_076, task_093, task_095",
                  f"- ✅ All passed ({len(s['allpass'])}): " + ", ".join(s["allpass"]))
    h = h.replace("- 🔶 Partial pass (4): task_028 (1/2), task_050 (1/2), task_081 (1/2), task_090 (1/2)",
                  (f"- 🔶 Partial pass ({len(s['partial'])}): " + ", ".join(f"{t} (1/2)" for t in s["partial"])) if s["partial"] else "- 🔶 Partial pass (0):")
    h = h.replace("- ❌ All failed (15): task_029, task_040, task_041, task_044, task_048, task_053, task_062, task_066, task_067, task_068, task_070, task_077, task_083, task_088, task_101",
                  f"- ❌ All failed ({len(s['zero'])}): " + ", ".join(s["zero"]))
    return h


def transform(d, level):
    """d = a prepared RQ-style run dir. Rewrites it in place into LM / LH."""
    d = Path(d); fx = set(fixed(level)); inp = d / "runs/iteration_001/input"
    jd = next((inp / "benchmark").glob("2026*"))
    removed = []
    for td in sorted(jd.glob("task_*__*")):
        t = td.name.split("__")[0]
        if t in fx and (td / "verifier/reward.txt").exists() and (td / "verifier/reward.txt").read_text().strip() != "1":
            shutil.rmtree(td); removed.append(td.name)
    for t in fx:
        f = inp / "analysis/detail" / f"{t}.md"
        if f.exists():
            f.unlink()
    ov = inp / "analysis/overview.md"; ov.write_text(rewrite_overview(ov.read_text(), level))
    r = json.load(open(jd / "tau2/results.json"))
    drop = {s["id"] for s in r["simulations"] if s["task_id"] in fx and float((s.get("reward_info") or {}).get("reward") or 0) < 1.0}
    r["simulations"] = [s for s in r["simulations"] if s["id"] not in drop]
    if isinstance(r.get("simulation_index"), list):
        r["simulation_index"] = [x for x in r["simulation_index"] if not (isinstance(x, dict) and x.get("id") in drop) and x not in drop]
    elif isinstance(r.get("simulation_index"), dict):
        r["simulation_index"] = {k: v for k, v in r["simulation_index"].items() if k not in drop and v not in drop}
    json.dump(r, open(jd / "tau2/results.json", "w"))
    res = json.load(open(jd / "result.json"))
    res["trials"] = [x for x in res["trials"] if x["trial"] not in removed]
    res["n_trials"] = len(res["trials"]) + len(res.get("trials_without_trace") or []) * 0
    json.dump(res, open(jd / "result.json", "w"), indent=1)
    (d / "query.md").write_text(rewrite_query((d / "query.md").read_text(), level))
    (d / "evolution_history.md").write_text(rewrite_history((d / "evolution_history.md").read_text(), level))
    left = sorted({td.name.split("__")[0] for td in jd.glob("task_*__*") if (td / "verifier/reward.txt").exists()
                   and (td / "verifier/reward.txt").read_text().strip() != "1"})
    assert left == sorted(set(stats(level)["failing"])), (left, stats(level)["failing"])
    json.dump({"level": level, "removed_trials": removed, "dropped_sims": sorted(drop), "stats": stats(level)}, open(d / "late_transform.json", "w"), indent=1)
    return removed


if __name__ == "__main__":
    orig = (Path(__file__).resolve().parents[2] / "experiments/entryA/orig_query_it1.md").read_text()
    for lv in ("LM", "LH"):
        s = stats(lv); q = rewrite_query(orig, lv)
        print("=====", lv, {k: v for k, v in s.items() if k not in ("allpass",)}, "defect share of failing trials:",
              round(sum(2 for t in s["failing"] if t in QUEST) / s["n_fail"], 3))
        print(q[:q.index("## 4.")]); print("[§4 bullets]", re.findall(r"^- \*\*(task_\d+)\*\*", q, re.M)); print(q[q.index("## 6."):q.index("## Execution")])

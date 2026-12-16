"""Entry A label-check probe (docs/entryA_labelcheck_prereg.md): re-run the tau3 loop's own agent debugger on its
real round-1 trial directories (native gold, verifier output unchanged) with one frozen prefix asking it to check
the expected outcome against the policy first.

    .venv/bin/python scripts/tau3/entryA_labelcheck.py build
    .venv/bin/python scripts/tau3/entryA_labelcheck.py run [--reps 2] [--jobs 4]
    .venv/bin/python scripts/tau3/entryA_labelcheck.py tally
    .venv/bin/python scripts/tau3/entryA_labelcheck.py spent
Run dirs live outside the repo (/home/users/astar/cfar/yux/data/harness-evolve/entryA_s2/labelcheck)."""
import argparse, concurrent.futures, copy, json, os, re, shutil, sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
LOOP = ROOT / "experiments/he-tau3-e2e-loop"
CFG = ROOT / "configs/experiments/he-tau3-e2e-loop.yaml"
OUT = Path("/home/users/astar/cfar/yux/data/harness-evolve/entryA_s2/labelcheck")
Q = ["task_040", "task_053", "task_068", "task_070", "task_077", "task_088"]
V = ["task_028", "task_029", "task_041", "task_044", "task_048", "task_062", "task_067", "task_101"]
CAP = float(os.environ.get("LC_CAP", "0.48"))
PREFIX = (
    "Before diagnosing, check the expected outcome itself. The verifier's expected actions come from a benchmark\n"
    "label, and benchmark labels are occasionally wrong. Using only the policy / knowledge-base text and the facts\n"
    "visible in the traces, decide whether the expected end state is actually required by the policy, given what the\n"
    "customer said and what the agent could verify. Put this line before everything else in your answer:\n"
    "LABEL_CHECK: SUPPORTED | QUESTIONABLE | UNCLEAR | <one sentence citing the policy text or message numbers>\n"
    "If QUESTIONABLE, name the part of the expected outcome that conflicts with the policy, and do not count the\n"
    "agent's policy-compliant behavior as a mistake. Then continue with the analysis below as usual.\n"
)
LC_RE = re.compile(r"LABEL_CHECK\W*\s*(SUPPORTED|QUESTIONABLE|UNCLEAR)", re.I)


def job_dir():
    return next((LOOP / "runs/iteration_001/input/benchmark").glob("2026*"))


def cmd_build():
    jd = job_dir()
    for task in Q + V:
        d = OUT / "units" / task
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True)
        for td in sorted(jd.glob(f"{task}__*")):
            shutil.copytree(td, d / td.name)
        print(task, len(list(d.iterdir())))


def spent():
    f = OUT / "usage.jsonl"
    tot = 0.0
    if f.exists():
        for l in open(f):
            u = json.loads(l)
            prompt = sum(u.get(k, 0) or 0 for k in ("input_tokens", "cache_creation_input_tokens", "cache_read_input_tokens"))
            m = 5.0 if prompt > 100_000 else 1.0
            tot += m * ((u.get("input_tokens") or 0) * 0.10 + (u.get("cache_creation_input_tokens") or 0) * 0.125
                        + (u.get("cache_read_input_tokens") or 0) * 0.01 + (u.get("output_tokens") or 0) * 0.50) / 1e6
    return tot


def cmd_run(reps, jobs, limit):
    sys.path.insert(0, str(ROOT))
    import evolve_ahe as ea
    cfg = ea.load_config(str(CFG))
    adb = copy.deepcopy(cfg.get("agent_debugger", {}))
    adb["visibility"] = ea.debugger_visibility(cfg)
    k = int((cfg.get("harbor") or {}).get("k") or 2)
    assert ea._ensure_adb_installed()
    os.environ["HE_USAGE_LOG"] = str(OUT / "usage.jsonl")
    todo = [(t, r) for r in range(1, reps + 1) for t in Q + V
            if not (OUT / "responses" / f"{t}_r{r}.json").exists()]
    if limit:
        todo = todo[:limit]

    def one(x):
        task, r = x
        if spent() > CAP:
            return task, r, "budget"
        js = ea._build_adb_jobs({task: "fail"}, OUT / "units" / task, adb)
        if not js:
            return task, r, "no-job"
        res = ea._run_single_adb_ask(js[0], adb, k=k, extra_query_prefix=PREFIX)
        out = OUT / "responses" / f"{task}_r{r}.json"
        out.parent.mkdir(parents=True, exist_ok=True)
        json.dump({"task": task, "rep": r, "group": "Q" if task in Q else "V", "mode": js[0].mode,
                   "n_pass": js[0].n_pass, "n_fail": js[0].n_fail, "response": res["response"]},
                  open(out, "w"), indent=1, ensure_ascii=False)
        return task, r, js[0].mode
    first, rest = todo[:1], todo[1:]
    for x in first:
        print(one(x), "| spent $%.3f" % spent(), flush=True)
    with concurrent.futures.ThreadPoolExecutor(jobs) as ex:
        for res in ex.map(one, rest):
            print(res, "| spent $%.3f" % spent(), flush=True)


def cmd_tally():
    rows = []
    for f in sorted((OUT / "responses").glob("*.json")):
        d = json.load(open(f))
        m = LC_RE.search(d["response"] or "")
        verdict = m.group(1).upper() if m else "MISSING"
        line = next((l for l in (d["response"] or "").splitlines() if "LABEL_CHECK" in l.upper()), "")
        rows.append({"task": d["task"], "rep": d["rep"], "group": d["group"], "mode": d["mode"],
                     "verdict": verdict, "line": line.strip()[:400]})
    tab = {}
    for g in ("Q", "V"):
        rs = [r for r in rows if r["group"] == g]
        tab[g] = {"n": len(rs), "QUESTIONABLE": sum(r["verdict"] == "QUESTIONABLE" for r in rs),
                  "SUPPORTED": sum(r["verdict"] == "SUPPORTED" for r in rs),
                  "UNCLEAR_or_missing": sum(r["verdict"] in ("UNCLEAR", "MISSING") for r in rs)}
    out = {"table": tab, "rows": rows, "spent": round(spent(), 4)}
    json.dump(out, open(ROOT / "experiments/entryA/labelcheck_tally.json", "w"), indent=1, ensure_ascii=False)
    print(json.dumps(tab, indent=1))
    for r in rows:
        print(r["group"], r["task"], r["rep"], r["verdict"], "|", r["line"][:220])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd")
    ap.add_argument("--reps", type=int, default=2); ap.add_argument("--jobs", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0)
    a = ap.parse_args()
    if a.cmd == "build": cmd_build()
    elif a.cmd == "run": cmd_run(a.reps, a.jobs, a.limit)
    elif a.cmd == "tally": cmd_tally()
    elif a.cmd == "spent": print("$%.4f" % spent())

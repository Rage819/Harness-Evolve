"""Meta-Harness outer loop on τ³-Banking (docs/mh_tau3_loop_prereg.md).

A port of the official reference loop (experiments/ext_repos/meta-harness/reference_examples/terminal_bench_2/
meta_harness.py, commit f805ad3) to our τ³ stack. Kept from the official loop:
  per iteration: propose (skill + task prompt) -> validate -> smoke (1 task x 1 trial) -> benchmark (k trials)
  -> update_frontier (strict >, per task and overall) -> one evolution_summary.jsonl row per candidate.
  Every candidate stays in agents/; no rollback; no parent-selection rule (the proposer reads everything).
Our substitutions (same as the 11-21 preflight, docs/mh_preflight_prereg.md): the proposer is the
mh_preflight API tool loop (Read/Glob/Grep/Write/Edit inside the sandbox, Haiku 5.5), the benchmark is
scripts/tau3/run_eval.py with the AHE loop's eval settings, and the baseline is the AHE loop's h0 and its it1 eval.

  mh_loop.py init                  build the sandbox (h0 workspace, it1 h0 traces, frontier, summary row 0)
  mh_loop.py propose --iter N      one proposer session (login node is fine: API only)
  mh_loop.py run --iters 3         full loop; resumes from state.json (needs LLM_* env of a running vLLM)
"""
import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import yaml

HE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).resolve().parent))
import mh_preflight as MH  # noqa: E402  (proposer tool loop, trajectory rendering, pricing)

OUT = HE / "experiments/mh-tau3-loop"
EVO = OUT / "evolve"              # what the proposer sees (its working directory)
RUNS = OUT / "runs"               # raw run_eval job dirs
STATE = OUT / "state.json"
LOOP = HE / "experiments/he-tau3-e2e-loop"
H0_WS = LOOP / "runs/iteration_001/input/workspace"
H0_JOB = LOOP / "runs/iteration_001/input/benchmark/2026-11-20__13-02-09"
TASKS = yaml.safe_load(open(HE / "configs/experiments/he-tau3-e2e-loop.yaml"))["task_names"]
K, SEED = 2, 300
CONC = int(os.environ.get("CONC", "4"))
SMOKE_TASK = "task_004"           # fastest stable h0 task in it1 (2/2 pass, ~140 s)
TAU_PY = Path(os.environ.get("TAU_PY", "/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau2-bench/.venv/bin/python"))
SKILL = Path(__file__).resolve().parent / "tau3/SKILL_tau3_loop.md"
VALIDATE = HE / "loops/ahe/evolve_agent/skills/nexau-evolution-guide/scripts/validate_agent.py"
MAX_TURNS, SESSION_CAP, PROPOSER_CAP = 40, 0.50, 1.00   # prereg §5: total API <= $2.5 incl. user sim
USD_PER_RUN = 0.0054              # user simulator (E1v2 measurement)


def wj(p, v):
    Path(p).parent.mkdir(parents=True, exist_ok=True)
    Path(p).write_text(json.dumps(v, indent=1, ensure_ascii=False, default=str))


def state():
    return json.loads(STATE.read_text()) if STATE.exists() else {"iterations": {}, "proposer_usd": 0.0, "runs": 0}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


# ---------- results (official semantics: every trial counts, an errored trial is reward 0) ----------
def parse_job(job_dir):
    r = json.load(open(job_dir / "result.json"))
    per = {}
    for t in r["trials"]:
        per.setdefault(t["task"], []).append(1 if (t.get("reward") or 0) >= 1 else 0)
    return per, r


def pass_rates(per):
    rates = {t: sum(x) / len(x) for t, x in sorted(per.items())}
    n = sum(len(x) for x in per.values())
    return rates, (sum(sum(x) for x in per.values()) / n if n else 0.0)


def render_job(job_dir, name):
    """jobs/<name>/<trial>/{trajectory.txt, reward.txt, result.json}, as in the preflight sandbox."""
    dst = EVO / "jobs" / name
    if dst.exists():
        shutil.rmtree(dst)
    msgs = []
    for t in sorted(job_dir.glob("task_*__*")):
        td = dst / t.name; td.mkdir(parents=True)
        task = t.name.split("__")[0]
        f = t / "agent/tau2_simulation.json"
        if f.exists():
            s = json.load(open(f)); s = s["simulations"][0] if "simulations" in s else s
            rew = (s.get("reward_info") or {}).get("reward") or 0
            (td / "trajectory.txt").write_text(MH.render_traj(s))
            res = {"task": task, "reward": rew, "termination_reason": s.get("termination_reason"), "n_messages": len(s["messages"])}
            msgs.append(len(s["messages"]))
        else:
            exc = (t / "exception.txt").read_text()[:2000] if (t / "exception.txt").exists() else "no simulation record"
            rew = 0
            res = {"task": task, "reward": 0, "exception": exc}
        (td / "reward.txt").write_text(f"{rew}\n")
        (td / "result.json").write_text(json.dumps(res, indent=1))
    return {"trials_per_task": K, "avg_messages": round(sum(msgs) / len(msgs), 1) if msgs else None}


def update_frontier(name, rates, avg):
    fp = EVO / "logs/frontier_val.json"
    fr = json.loads(fp.read_text()) if fp.exists() else {}
    for t, r in rates.items():
        if r > fr.get(t, {}).get("pass_rate", -1):
            fr[t] = {"best_agent": name, "pass_rate": round(r, 3)}
    if avg > fr.get("_best", {}).get("avg_pass_rate", -1):
        fr["_best"] = {"agent": name, "avg_pass_rate": round(avg, 3)}
    fp.write_text(json.dumps(fr, indent=2))
    return fr


def append_summary(row):
    with open(EVO / "logs/evolution_summary.jsonl", "a") as f:
        f.write(json.dumps(row) + "\n")


# ---------- init ----------
def init():
    if EVO.exists():
        raise SystemExit(f"{EVO} exists; refusing to rebuild (delete it by hand for a fresh start)")
    shutil.copytree(H0_WS, EVO / "agents/baseline", ignore=shutil.ignore_patterns("__pycache__"))
    (EVO / "logs/reports").mkdir(parents=True)
    per, _ = parse_job(H0_JOB)
    rates, avg = pass_rates(per)
    metrics = render_job(H0_JOB, "baseline")
    update_frontier("baseline", rates, avg)
    append_summary({"iteration": 0, "agent": "baseline", "workspace": "agents/baseline", "avg_pass_rate": round(avg, 3),
                    "per_task": {k: round(v, 3) for k, v in rates.items()}, "hypothesis": "", "changes": "baseline (h0)",
                    "delta": None, "outcome": f"{avg:.1%} (baseline)", "rollout_metrics": metrics})
    st = state(); st["baseline"] = {"avg": avg, "source": str(H0_JOB)}; wj(STATE, st)
    log(f"init: baseline avg {avg:.3f} over {sum(len(x) for x in per.values())} trials")


# ---------- propose ----------
def task_prompt(it):
    # official render_task_prompt, facts replaced (same wording as the preflight)
    return (f"Run iteration {it} of the scaffold evolution loop. Model: Qwen3.8-27B. Start from agents/baseline/ as the parent.\n\n"
            f"## Eval split: {len(TASKS)} τ³-Banking training tasks x {K} trials\n\n"
            f"This run uses the {len(TASKS)}-task τ³-Banking training split. "
            f"Focus on scaffold changes that help the agent solve complex, long-horizon tasks.\n\n"
            f"## Run directories\nAll logs and results for this run are under `logs/` (working directory: the current directory).\n"
            f"- `logs/evolution_summary.jsonl` — past results\n- `logs/frontier_val.json` — frontier\n"
            f"- `logs/reports/` — post-eval reports\n- `jobs/<agent>/` — trajectories of every evaluated agent ({K} trials per task)\n"
            f"- Write pending_eval.json to: `logs/pending_eval.json`")


def guarded_tool(protected):
    def run(root, name, a):
        if name in ("Write", "Edit"):
            try:
                f = MH.safe(root, a["file_path"])
            except Exception as e:
                return f"Error: {e}"
            rel = f.relative_to(root.resolve())
            if rel.parts[:1] == ("jobs",) or any(rel.parts[:2] == ("agents", p) for p in protected):
                return "Error: this path may not be modified"
            if rel.parts[:1] == ("logs",) and rel.name != "pending_eval.json":
                return "Error: this path may not be modified"
        return MH.run_tool(root, name, a)
    return run


def propose(it):
    import anthropic
    st = state()
    pend = EVO / "logs/pending_eval.json"
    if pend.exists():
        pend.unlink()
    protected = {p.name for p in (EVO / "agents").iterdir()}
    run_tool = guarded_tool(protected)
    system = f"Follow these skill instructions:\n\n## Skill: meta-harness-tau3-banking\n{SKILL.read_text()}\n\n"
    task = task_prompt(it)
    client = anthropic.Anthropic()
    msgs = [{"role": "user", "content": task}]
    calls = []; spent = 0.0; stop = "completed"; prev_prompt = 0; new_chars = len(system) + len(task)
    t0 = time.time()
    for turn in range(MAX_TURNS):
        est_prompt = prev_prompt + new_chars // 3
        m = MH.HI_MULT if est_prompt > 100_000 else 1.0
        est = m * (est_prompt * MH.P_IN + MH.MAX_OUT * MH.P_OUT) / 1e6
        if spent + est > SESSION_CAP or st["proposer_usd"] + spent + est > PROPOSER_CAP:
            stop = "stopped: budget cap (pre-call estimate)"; break
        for x in msgs:
            if isinstance(x["content"], list):
                for b in x["content"]:
                    if isinstance(b, dict):
                        b.pop("cache_control", None)
        last = msgs[-1]
        if isinstance(last["content"], list) and last["content"] and isinstance(last["content"][-1], dict):
            last["content"][-1]["cache_control"] = {"type": "ephemeral"}
        for attempt in range(5):
            try:
                r = client.messages.create(model=MH.MODEL, max_tokens=MH.MAX_OUT,
                                           system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
                                           tools=MH.TOOLS, messages=msgs, thinking={"type": "adaptive"}, output_config={"effort": "high"})
                break
            except (anthropic.APIConnectionError, anthropic.RateLimitError, anthropic.InternalServerError) as e:
                log(f"proposer API error ({type(e).__name__}), retry {attempt + 1}"); time.sleep(20 * (attempt + 1))
        else:
            stop = "stopped: API errors"; break
        c, prompt = MH.usd(r.usage); spent += c; prev_prompt = prompt
        calls.append({"turn": turn, "input": r.usage.input_tokens, "cache_write": r.usage.cache_creation_input_tokens,
                      "cache_read": r.usage.cache_read_input_tokens, "output": r.usage.output_tokens, "prompt_total": prompt,
                      "usd": round(c, 5), "stop": r.stop_reason})
        content = [b.model_dump(exclude_none=True) for b in r.content]
        msgs.append({"role": "assistant", "content": content})
        uses = [b for b in r.content if b.type == "tool_use"]
        if not uses:
            break
        res = []
        for b in uses:
            out = run_tool(EVO, b.name, b.input)
            res.append({"type": "tool_result", "tool_use_id": b.id, "content": out})
            calls[-1].setdefault("tools", []).append({"name": b.name, "input": {k: (v[:200] if isinstance(v, str) else v) for k, v in b.input.items()}})
        msgs.append({"role": "user", "content": res})
        new_chars = sum(len(json.dumps(x, ensure_ascii=False)) for x in content) + sum(len(x["content"]) for x in res)
    else:
        stop = "stopped: turn cap"
    rec = {"iteration": it, "stop": stop, "turns": len(calls), "usd": round(spent, 4), "seconds": round(time.time() - t0),
           "max_prompt": max((x["prompt_total"] for x in calls), default=0), "pending_eval": pend.exists(), "calls": calls}
    wj(OUT / f"proposer/iter_{it}.json", rec)
    wj(OUT / f"proposer/iter_{it}_messages.json", msgs)
    st = state(); st["proposer_usd"] = round(st["proposer_usd"] + spent, 4)
    st["iterations"].setdefault(str(it), {})["propose"] = {k: rec[k] for k in ("stop", "turns", "usd", "seconds", "pending_eval")}
    wj(STATE, st)
    log(f"propose it{it}: {stop}, {len(calls)} turns, ${spent:.3f}, pending_eval={pend.exists()}")
    if pend.exists():
        shutil.copy(pend, OUT / f"proposer/iter_{it}_pending_eval.json")
    return pend.exists()


# ---------- validate / smoke / eval ----------
def run_eval(ws, jobs_dir, tasks, k):
    jobs_dir.mkdir(parents=True, exist_ok=True)
    before = set(jobs_dir.glob("20*"))
    cmd = [str(TAU_PY), str(HE / "scripts/tau3/run_eval.py"), "--workspace", str(ws), "--jobs-dir", str(jobs_dir),
           "--tasks", *tasks, "-k", str(k), "--n-concurrent", str(CONC), "--retrieval-config", "bm25", "--seed", str(SEED),
           "--user-llm-args", '{"thinking":{"type":"adaptive"},"output_config":{"effort":"high"}}']
    with open(jobs_dir.parent / f"{jobs_dir.name}.log", "a") as lf:
        rc = subprocess.run(cmd, cwd=str(HE), stdout=lf, stderr=subprocess.STDOUT).returncode
    new = sorted(set(jobs_dir.glob("20*")) - before)
    return rc, (new[-1] if new else None)


def validate(c):
    ws = (EVO / c.get("workspace", f"agents/{c['name']}")).resolve()
    why = []
    if not str(ws).startswith(str((EVO / "agents").resolve())) or not (ws / "code_agent.yaml").exists():
        return False, ["workspace missing or outside agents/"], ws
    r = subprocess.run([sys.executable, str(VALIDATE), str(ws / "code_agent.yaml")], capture_output=True, text=True, cwd=str(ws))
    if r.returncode != 0:
        why.append("validate_agent: " + (r.stdout + r.stderr)[-1500:])
    r = subprocess.run([sys.executable, str(HE / "scripts/he_hostexec_guard.py"), str(ws)], capture_output=True, text=True)
    if r.returncode != 0:
        why.append("hostexec_guard: " + (r.stdout + r.stderr)[-1500:])
    base = yaml.safe_load(open(EVO / "agents/baseline/code_agent.yaml")).get("llm_config")
    try:
        cand = yaml.safe_load(open(ws / "code_agent.yaml")).get("llm_config")
        if cand != base:
            why.append("llm_config changed")
    except Exception as e:
        why.append(f"code_agent.yaml unreadable: {e}")
    return not why, why, ws


def smoke(name, ws, it):
    rc, job = run_eval(ws, RUNS / f"iter_{it}" / f"smoke-{name}", [SMOKE_TASK], 1)
    if rc != 0 or job is None:
        return False, f"run_eval exit {rc}"
    r = json.load(open(job / "result.json"))
    bad = [t for t in r["trials"] if t.get("exception")]
    return (not bad), (f"{len(bad)} errored trial(s): {bad[0].get('exception')}" if bad else "ok")


def iteration(it):
    st = state(); S = st["iterations"].setdefault(str(it), {}); wj(STATE, st)
    t0 = time.time()
    if "propose" not in S:
        propose(it)
    st = state(); S = st["iterations"][str(it)]
    pend = OUT / f"proposer/iter_{it}_pending_eval.json"
    if not pend.exists():
        S["status"] = "no candidates"; wj(STATE, st)
        append_summary({"iteration": it, "agent": None, "outcome": "failed: proposer returned no candidates"})
        return
    cands = json.load(open(pend)).get("candidates", [])
    if len(cands) > 1:
        S["extra_candidates_not_evaluated"] = [c.get("name") for c in cands[1:]]
    cands = cands[:1]  # the skill asks for exactly 1 per iteration; extras are recorded, not run (budget)
    fr = json.loads((EVO / "logs/frontier_val.json").read_text()); best_avg = fr["_best"]["avg_pass_rate"]
    for c in cands:
        name = c["name"]
        ok, why, ws = validate(c)
        sm = None
        if ok:
            ok, sm = smoke(name, ws, it); st = state(); st["runs"] += 1; wj(STATE, st)
        if not ok:
            st = state(); st["iterations"][str(it)].update(status="invalid", why=why, smoke=sm); wj(STATE, st)
            append_summary({"iteration": it, "agent": name, "workspace": c.get("workspace"), "hypothesis": c.get("hypothesis", ""),
                            "changes": c.get("changes", ""), "outcome": "failed: " + "; ".join(why or [str(sm)])[:500]})
            log(f"it{it} {name}: invalid {why or sm}")
            continue
        tb = time.time()
        rc, job = run_eval(ws, RUNS / f"iter_{it}" / name, TASKS, K)
        st = state(); st["runs"] += len(TASKS) * K; wj(STATE, st)
        if job is None:
            st["iterations"][str(it)].update(status=f"eval failed rc={rc}"); wj(STATE, st); log(f"it{it}: eval failed"); continue
        per, _ = parse_job(job)
        rates, avg = pass_rates(per)
        metrics = render_job(job, name)
        fr = update_frontier(name, rates, avg)
        append_summary({"iteration": it, "agent": name, "workspace": c.get("workspace"), "avg_pass_rate": round(avg, 3),
                        "per_task": {k: round(v, 3) for k, v in rates.items()}, "hypothesis": c.get("hypothesis", ""),
                        "changes": c.get("changes", ""), "delta": round(avg - best_avg, 3),
                        "outcome": f"{avg:.1%} ({avg - best_avg:+.1%})" if avg > 0 else "failed",
                        "timing_s": {"propose": S.get("propose", {}).get("seconds"), "bench": round(time.time() - tb)},
                        "rollout_metrics": metrics})
        st = state()
        st["iterations"][str(it)].update(status="evaluated", agent=name, job=str(job), avg=avg, best_before=best_avg,
                                         new_best=fr["_best"]["agent"] == name, rc=rc, wall_s=round(time.time() - t0))
        wj(STATE, st)
        log(f"it{it} {name}: avg {avg:.3f} vs best {best_avg:.3f} -> frontier best = {fr['_best']['agent']}")


def run(iters):
    if not EVO.exists():
        init()
    for it in range(1, iters + 1):
        S = state()["iterations"].get(str(it), {})
        if S.get("status"):
            log(f"it{it}: already {S['status']}, skipping"); continue
        iteration(it)
    st = state()
    log(f"done: proposer ${st['proposer_usd']:.3f}, runs {st['runs']} (user sim ~${st['runs'] * USD_PER_RUN:.2f})")


def main():
    try:
        from dotenv import load_dotenv
        load_dotenv(HE / ".env", override=False)
    except ImportError:
        pass
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("init")
    p = sp.add_parser("propose"); p.add_argument("--iter", type=int, required=True)
    p = sp.add_parser("run"); p.add_argument("--iters", type=int, default=3)
    a = ap.parse_args()
    if a.cmd == "init":
        init()
    elif a.cmd == "propose":
        st = state(); st["iterations"].setdefault(str(a.iter), {}); wj(STATE, st); propose(a.iter)
    else:
        run(a.iters)


if __name__ == "__main__":
    main()

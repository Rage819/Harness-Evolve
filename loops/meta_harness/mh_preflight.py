"""Meta-Harness proposer offline preflight (docs/mh_preflight_prereg.md). Login node, API only, no GPU, no agent runs.
Simplified Meta-Harness: the official TB2 SKILL.md (framework text verbatim, domain sections fact-replaced) is put in
the system prompt as in claude_wrapper.run ("Follow these skill instructions: ## Skill: ..."), the task prompt follows
render_task_prompt. Tools: Read / Glob / Grep / Write / Edit inside a sandbox copy (no Agent, no Bash).
Model claude-haiku-5-5. Per session: <= 40 turns, <= $0.33 (conservative pricing); total <= $1.
"""
import fnmatch, glob, json, os, re, shutil, sys, time
from pathlib import Path

import anthropic

HE = Path(__file__).resolve().parents[2]
OUT = HE / "experiments/mh-preflight"
SANDBOX_ROOT = OUT / "sandboxes"
SEED = HE / "agents/tau3_banking_seed"
RUNS = {"baseline-it1": HE / "experiments/he-tau3-e2e-loop/runs/iteration_001/input/benchmark/2026-11-20__13-02-09",
        "baseline-s301": Path("/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau3-runs/h0-evo-s301/2026-11-20__14-13-44")}
MODEL = "claude-haiku-5-5"
MAX_TURNS, SESSION_CAP, TOTAL_CAP = 40, 0.33, 1.00
# Haiku 5.5 list price (plan check 11-21; same as annotate_failures.PRICE, verified 11-12): $0.10 / $0.50 per MTok,
# prompts > 100k tokens $0.50 / $2.50 (x5). The first run (11-21 12:44) used $1 / $5 by mistake (Haiku 4.5 prices).
P_IN, P_OUT, HI_MULT = 0.10, 0.50, 5.0
MAX_OUT = 16000
READ_MAX = 20000


def usd(u):
    prompt = u.input_tokens + (u.cache_creation_input_tokens or 0) + (u.cache_read_input_tokens or 0)
    m = HI_MULT if prompt > 100_000 else 1.0
    return m * (u.input_tokens * P_IN + (u.cache_creation_input_tokens or 0) * P_IN * 1.25
                + (u.cache_read_input_tokens or 0) * P_IN * 0.1 + u.output_tokens * P_OUT) / 1e6, prompt


def render_traj(s):
    lines = []
    for i, m in enumerate(s["messages"]):
        role = m.get("role")
        c = m.get("content") or ""
        if role == "tool":
            c = c if len(c) <= 1500 else c[:1500] + f"... [truncated, {len(c)} chars]"
        lines.append(f"[{i}] {role.upper()}: {c}")
        for tc in (m.get("tool_calls") or []):
            lines.append(f"    -> tool_call {tc['name']}({json.dumps(tc.get('arguments'), ensure_ascii=False)})")
    return "\n".join(lines)


def build_sandbox(d):
    if d.exists(): shutil.rmtree(d)
    shutil.copytree(SEED, d / "agents/baseline", ignore=shutil.ignore_patterns("__pycache__"))
    (d / "logs").mkdir(parents=True); per = {}
    for job, run in RUNS.items():
        for t in sorted(run.glob("task_*__*")):
            f = t / "agent/tau2_simulation.json"
            if not f.exists(): continue
            s = json.load(open(f)); s = s["simulations"][0] if "simulations" in s else s
            if "infrastructure" in str(s.get("termination_reason") or ""): continue
            task = t.name.split("__")[0]
            if task == "task_102": continue
            rew = (s.get("reward_info") or {}).get("reward") or 0
            td = d / "jobs" / job / t.name; td.mkdir(parents=True)
            (td / "trajectory.txt").write_text(render_traj(s))
            (td / "reward.txt").write_text(f"{rew}\n")
            (td / "result.json").write_text(json.dumps({"task": task, "reward": rew, "termination_reason": s.get("termination_reason"),
                                                         "n_messages": len(s["messages"])}, indent=1))
            per.setdefault(task, []).append((rew >= 1, len(s["messages"])))
    rates = {t: sum(x[0] for x in v) / len(v) for t, v in sorted(per.items())}
    avg = sum(rates.values()) / len(rates)
    turns = [x[1] for v in per.values() for x in v]
    row = {"iteration": 0, "agent": "baseline", "workspace": "agents/baseline", "avg_pass_rate": round(avg, 3),
           "per_task": {k: round(v, 3) for k, v in rates.items()}, "hypothesis": "", "changes": "baseline (h0)",
           "delta": None, "outcome": f"{avg:.1%} (baseline)", "rollout_metrics": {"trials_per_task": 4, "avg_messages": round(sum(turns) / len(turns), 1)}}
    (d / "logs/evolution_summary.jsonl").write_text(json.dumps(row) + "\n")
    fr = {t: {"best_agent": "baseline", "pass_rate": round(r, 3)} for t, r in rates.items()}
    fr["_best"] = {"agent": "baseline", "avg_pass_rate": round(avg, 3)}
    (d / "logs/frontier_val.json").write_text(json.dumps(fr, indent=2))
    (d / "logs/reports").mkdir()
    return avg


TOOLS = [
    {"name": "Read", "description": "Read a text file in the working directory. Returns numbered lines. Use offset/limit for long files (max ~20k characters per call).",
     "input_schema": {"type": "object", "properties": {"file_path": {"type": "string"}, "offset": {"type": "integer"}, "limit": {"type": "integer"}}, "required": ["file_path"]}},
    {"name": "Glob", "description": "List files matching a glob pattern (relative to the working directory).",
     "input_schema": {"type": "object", "properties": {"pattern": {"type": "string"}}, "required": ["pattern"]}},
    {"name": "Grep", "description": "Search file contents with a regular expression. Returns matching lines (path:line:text), at most 200.",
     "input_schema": {"type": "object", "properties": {"pattern": {"type": "string"}, "path": {"type": "string"}, "glob": {"type": "string"}}, "required": ["pattern"]}},
    {"name": "Write", "description": "Write a file (creates parent directories).",
     "input_schema": {"type": "object", "properties": {"file_path": {"type": "string"}, "content": {"type": "string"}}, "required": ["file_path", "content"]}},
    {"name": "Edit", "description": "Replace an exact, unique string in a file.",
     "input_schema": {"type": "object", "properties": {"file_path": {"type": "string"}, "old_string": {"type": "string"}, "new_string": {"type": "string"}}, "required": ["file_path", "old_string", "new_string"]}},
]


def safe(root, p):
    q = (root / p).resolve() if not os.path.isabs(p) else Path(p).resolve()
    if not str(q).startswith(str(root.resolve())): raise ValueError("path outside the working directory")
    return q


def run_tool(root, name, a):
    try:
        if name == "Read":
            f = safe(root, a["file_path"]); L = f.read_text(errors="replace").splitlines()
            o = int(a.get("offset") or 0); n = int(a.get("limit") or 2000)
            out = "\n".join(f"{i + 1}\t{l}" for i, l in enumerate(L[o:o + n], start=o))
            return out[:READ_MAX] + (f"\n... [output truncated at {READ_MAX} chars; use offset/limit]" if len(out) > READ_MAX else "")
        if name == "Glob":
            hits = sorted(str(Path(x).relative_to(root)) for x in glob.glob(str(root / a["pattern"]), recursive=True))
            return "\n".join(hits[:500]) + (f"\n... ({len(hits)} total)" if len(hits) > 500 else "") or "(no matches)"
        if name == "Grep":
            rx = re.compile(a["pattern"]); base = safe(root, a.get("path") or "."); out = []
            files = [base] if base.is_file() else [Path(x) for x in glob.glob(str(base / "**/*"), recursive=True) if Path(x).is_file()]
            for f in files:
                if a.get("glob") and not fnmatch.fnmatch(f.name, a["glob"]): continue
                for i, l in enumerate(f.read_text(errors="replace").splitlines()):
                    if rx.search(l):
                        out.append(f"{f.relative_to(root)}:{i + 1}:{l[:300]}")
                        if len(out) >= 200: return "\n".join(out) + "\n... (truncated at 200 matches)"
            return "\n".join(out) or "(no matches)"
        if name == "Write":
            f = safe(root, a["file_path"])
            if "agents/baseline" in str(f) or "/logs/" in str(f) and not f.name == "pending_eval.json": return "Error: this path may not be modified"
            f.parent.mkdir(parents=True, exist_ok=True); f.write_text(a["content"]); return f"Wrote {f.relative_to(root)}"
        if name == "Edit":
            f = safe(root, a["file_path"])
            if "agents/baseline" in str(f): return "Error: this path may not be modified"
            s = f.read_text(); k = s.count(a["old_string"])
            if k != 1: return f"Error: old_string found {k} times"
            f.write_text(s.replace(a["old_string"], a["new_string"])); return f"Edited {f.relative_to(root)}"
    except Exception as e:
        return f"Error: {e}"
    return "Error: unknown tool"


def recost(c):
    m = HI_MULT if c["prompt_total"] > 100_000 else 1.0
    return m * (c["input"] * P_IN + (c["cache_write"] or 0) * P_IN * 1.25 + (c["cache_read"] or 0) * P_IN * 0.1 + c["output"] * P_OUT) / 1e6


def session(idx, spent_before, resume=False):
    root = SANDBOX_ROOT / f"s{idx}"
    if resume:
        prev = json.load(open(OUT / f"trunc_session_{idx}.json")); avg = prev["baseline_avg"]
    else:
        avg = build_sandbox(root)
    skill = (OUT / "SKILL_tau3.md").read_text()
    system = f"Follow these skill instructions:\n\n## Skill: meta-harness-tau3-banking\n{skill}\n\n"
    task = (f"Run iteration 1 of the scaffold evolution loop. Model: Qwen3.8-27B. Start from agents/baseline/ as the parent.\n\n"
            f"## Eval split: 29 τ³-Banking training tasks x 2 trials\n\n"
            f"This preflight uses the 29-task τ³-Banking training split. "
            f"Focus on scaffold changes that help the agent solve complex, long-horizon tasks.\n\n"
            f"## Run directories\nAll logs and results for this run are under `logs/` (working directory: the current directory).\n"
            f"- `logs/evolution_summary.jsonl` — past results\n- `logs/frontier_val.json` — frontier\n"
            f"- `logs/reports/` — post-eval reports\n- `jobs/` — trajectories of past evaluations (baseline, 4 trials per task)\n"
            f"- Write pending_eval.json to: `logs/pending_eval.json`")
    client = anthropic.Anthropic()
    msgs = [{"role": "user", "content": task}]
    log = []; spent = 0.0; stop = "completed"; prev_prompt = 0; new_chars = len(system) + len(task)
    if resume:  # continue the saved conversation unchanged (it ends with the user's tool results)
        msgs = json.load(open(OUT / f"session_{idx}_messages.json"))
        log = prev["calls"]; spent = sum(recost(c) for c in log); prev_prompt = log[-1]["prompt_total"]
        new_chars = sum(len(json.dumps(x, ensure_ascii=False)) for x in msgs[-1]["content"])
    for turn in range(len(log), MAX_TURNS):
        # pre-call budget check: estimated prompt = last prompt + new text (~3 chars/token), worst-case output MAX_OUT
        est_prompt = prev_prompt + new_chars // 3
        m = HI_MULT if est_prompt > 100_000 else 1.0
        est = m * (est_prompt * P_IN + MAX_OUT * P_OUT) / 1e6
        if spent + est > SESSION_CAP or spent_before + spent + est > TOTAL_CAP:
            stop = "stopped: budget cap (pre-call estimate)"; break
        for m in msgs:
            if isinstance(m["content"], list):
                for b in m["content"]: b.pop("cache_control", None) if isinstance(b, dict) else None
        last = msgs[-1]
        if isinstance(last["content"], list) and last["content"] and isinstance(last["content"][-1], dict):
            last["content"][-1]["cache_control"] = {"type": "ephemeral"}
        r = client.messages.create(model=MODEL, max_tokens=16000, system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
                                   tools=TOOLS, messages=msgs, thinking={"type": "adaptive"}, output_config={"effort": "high"})
        c, prompt = usd(r.usage); spent += c; prev_prompt = prompt
        log.append({"turn": turn, "input": r.usage.input_tokens, "cache_write": r.usage.cache_creation_input_tokens, "cache_read": r.usage.cache_read_input_tokens,
                    "output": r.usage.output_tokens, "prompt_total": prompt, "over_100k": prompt > 100_000, "usd": round(c, 5), "stop": r.stop_reason})
        content = [b.model_dump(exclude_none=True) for b in r.content]
        msgs.append({"role": "assistant", "content": content})
        uses = [b for b in r.content if b.type == "tool_use"]
        if not uses: break
        res = []
        for b in uses:
            out = run_tool(root, b.name, b.input)
            res.append({"type": "tool_result", "tool_use_id": b.id, "content": out})
            log[-1].setdefault("tools", []).append({"name": b.name, "input": {k: (v[:200] if isinstance(v, str) else v) for k, v in b.input.items()}})
        msgs.append({"role": "user", "content": res})
        new_chars = sum(len(json.dumps(x, ensure_ascii=False)) for x in content) + sum(len(x["content"]) for x in res)
    else:
        stop = "stopped: turn cap"
    final_text = "\n".join(b.get("text", "") for b in msgs[-1]["content"] if isinstance(b, dict) and b.get("type") == "text") if msgs[-1]["role"] == "assistant" else ""
    rec = {"session": idx, "stop": stop, "turns": len(log), "usd": round(spent, 4), "baseline_avg": round(avg, 3), "final_text": final_text,
           "max_prompt": max((x["prompt_total"] for x in log), default=0), "n_over_100k": sum(x["over_100k"] for x in log), "calls": log}
    (OUT / f"session_{idx}.json").write_text(json.dumps(rec, indent=1, ensure_ascii=False))
    (OUT / f"session_{idx}_messages.json").write_text(json.dumps(msgs, indent=1, ensure_ascii=False, default=str))
    return rec


def main():
    spent = 0.0; summ = []
    resume = "--resume" in sys.argv   # 11-21 completion run: s1, s2 continue from saved messages, s3 from scratch
    for i in (1, 2, 3):
        if spent >= TOTAL_CAP: summ.append({"session": i, "stop": "not run: total cap"}); continue
        r = session(i, spent, resume=resume and i in (1, 2)); spent += r["usd"]
        summ.append({k: r[k] for k in ("session", "stop", "turns", "usd", "max_prompt", "n_over_100k")})
        print(json.dumps(summ[-1]), flush=True)
    (OUT / ("summary_completed.json" if resume else "summary.json")).write_text(json.dumps({"total_usd": round(spent, 4), "sessions": summ}, indent=1))
    print("total", round(spent, 4))


if __name__ == "__main__":
    main()

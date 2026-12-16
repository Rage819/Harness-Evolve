"""L1 S->D (docs/loop_S_to_D_prereg.md): can a Haiku debugger tell luck failures from robust failures?
  python loop_S_to_D.py sample   -> experiments/tau3-loopSD/samples.jsonl
  python loop_S_to_D.py analyze  -> experiments/tau3-loopSD/analysis.json"""
import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from loop_story3 import call  # noqa: E402
from loop_story_probe import parse  # noqa: E402

JOB = Path("/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau3-runs/E1v2-h0-diag/2026-11-12__23-01-46")
OUT = Path(__file__).resolve().parents[2] / "experiments/tau3-loopSD"
SEED = 20261117

PROMPT = """You are the debugger in an automated harness-evolution loop for a bank customer-service agent
(tau2-bench banking_knowledge). Below is ONE failed conversation of the agent and the evaluator's output.

EVALUATOR OUTPUT
{evalout}

CONVERSATION (tool results truncated)
{conv}

Diagnose this failure. Answer ONLY with JSON:
{{"root_cause": "<2-3 sentences>", "failing_step": "<which agent action went wrong>",
  "rerun_success_prob": <0-1: probability that the same agent, rerun on this same task, would succeed>,
  "systematic": true if this failure would likely recur on reruns, false if it looks incidental,
  "confidence": <0-1>,
  "harness_edit": "<1-3 sentences: the harness change you would make to prevent it>"}}"""


def render(s):
    lines = []
    for m in s["messages"]:
        role = m.get("role")
        c = m.get("content") or ""
        if not isinstance(c, str):
            c = json.dumps(c)
        lim = 800 if role == "tool" else 1500
        if c:
            lines.append(f"[{role}] {c[:lim]}" + (" …" if len(c) > lim else ""))
        for t in m.get("tool_calls") or []:
            lines.append(f"[{role} -> tool] {t.get('name')}({json.dumps(t.get('arguments'), ensure_ascii=False)[:600]})")
    return "\n".join(lines)


def evalout(s):
    ri = s.get("reward_info") or {}
    out = [f"reward: {ri.get('reward')}", f"db_check: {ri.get('db_check')}"]
    for a in ri.get("action_checks") or []:
        act = a.get("action") or {}
        out.append(f"expected action {act.get('name')}({json.dumps(act.get('arguments'), ensure_ascii=False)[:300]}) "
                   f"-> matched: {a.get('action_match')}")
    return "\n".join(out)


def pick():
    by = defaultdict(list)
    for d in sorted(JOB.glob("task_*")):
        p = d / "agent/tau2_simulation.json"
        if p.exists():
            s = json.loads(p.read_text())
            by[s["task_id"]].append(((s["reward_info"].get("reward") or 0) >= 1, p))
    rng = random.Random(SEED)
    out = []
    for kind, cond in (("luck", lambda v: 0 < sum(o for o, _ in v) < len(v)), ("robust", lambda v: sum(o for o, _ in v) == 0)):
        pool = []
        for t in sorted(by):
            v = by[t]
            if cond(v):
                fails = [p for o, p in v if not o]
                rng.shuffle(fails)
                pool += [(t, p, sum(o for o, _ in v) / len(v)) for p in fails[:2]]
        rng.shuffle(pool)
        out += [{"kind": kind, "task": t, "path": str(p), "task_success_rate": r} for t, p, r in pool[:20]]
    return out


def sample(a):
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / "samples.jsonl"
    done = {json.loads(l)["path"] for l in open(p)} if p.exists() else set()
    with open(p, "a") as f:
        for it in pick():
            if it["path"] in done:
                continue
            s = json.loads(Path(it["path"]).read_text())
            prompt = PROMPT.format(evalout=evalout(s), conv=render(s))
            if len(prompt) > 330_000:  # keep under ~95k tokens
                prompt = prompt[:150_000] + "\n…[middle of conversation omitted]…\n" + prompt[-150_000:]
            text, usage = call(prompt, "claude-haiku-5-5")
            f.write(json.dumps({**it, "parsed": parse(text), "usage": usage, "prompt_chars": len(prompt)}) + "\n")
            f.flush()
            print(it["kind"], it["task"], (parse(text) or {}).get("rerun_success_prob"), flush=True)


def analyze(a):
    rows = [json.loads(l) for l in open(OUT / "samples.jsonl")]
    res = {}
    for k in ("luck", "robust"):
        r = [x for x in rows if x["kind"] == k and x["parsed"]]
        res[k] = {"n": len(r), "rerun_success_prob_mean": float(np.mean([float(x["parsed"].get("rerun_success_prob") or 0) for x in r])),
                  "systematic_rate": float(np.mean([bool(x["parsed"].get("systematic")) for x in r])),
                  "confidence_mean": float(np.mean([float(x["parsed"].get("confidence") or 0) for x in r])),
                  "true_task_success_rate_mean": float(np.mean([x["task_success_rate"] for x in r]))}
    res["diff_rerun_prob_luck_minus_robust"] = res["luck"]["rerun_success_prob_mean"] - res["robust"]["rerun_success_prob_mean"]
    lp = [float(x["parsed"].get("rerun_success_prob") or 0) for x in rows if x["kind"] == "luck" and x["parsed"]]
    rp = [float(x["parsed"].get("rerun_success_prob") or 0) for x in rows if x["kind"] == "robust" and x["parsed"]]
    res["auc_rerun_prob"] = float(np.mean([(p > q) + 0.5 * (p == q) for p in lp for q in rp])) if lp and rp else None
    u = [x["usage"] for x in rows]
    res["tokens"] = {"in": sum(z.get("input_tokens", 0) for z in u), "out": sum(z.get("output_tokens", 0) for z in u)}
    (OUT / "analysis.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["sample", "analyze"])
    a = ap.parse_args()
    {"sample": sample, "analyze": analyze}[a.cmd](a)


if __name__ == "__main__":
    main()

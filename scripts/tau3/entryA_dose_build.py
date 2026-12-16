"""Entry A stage 2, dose ring (docs/entryA_stage2_prereg.md §3): build the natural-mix case set XN = the 6 ND defective
rollouts (verbatim) + 6 valid-task failing rollouts from the real loop's iteration 1 (028 029 041 044 048 067, one each,
hash order), summarised in the ND format (customer turns, agent's last two replies, agent's internal-tool/write calls,
native verifier output with the evolve_ahe tail rule). CPU, $0.
    python3 scripts/tau3/entryA_dose_build.py -> experiments/entryA/cases/XN/, experiments/entryA/query_XN.md"""
import hashlib, json, re, shutil
from pathlib import Path
HE = Path(__file__).resolve().parents[2]
OUT = HE / "experiments/entryA"
JD = next((HE / "experiments/he-tau3-e2e-loop/runs/iteration_001/input/benchmark").glob("2026*"))
VALID = ["task_028", "task_029", "task_041", "task_044", "task_048", "task_067"]
READ = re.compile(r"^(KB_search|get_|list_|unlock_discoverable_agent_tool$|transfer_to_human)")


def text(m):
    c = m.get("content")
    return c if isinstance(c, str) else ""


def tail(t):
    return "... (truncated) ...\n" + t[-4000:] if len(t) > 4000 else t


def valid_case(task):
    fails = [d for d in sorted(JD.glob(f"{task}__*")) if (d / "verifier/reward.txt").exists()
             and (d / "verifier/reward.txt").read_text().strip() == "0"
             and json.loads((d / "verifier/test-stdout.txt").read_text()).get("action_checks")]
    d = sorted(fails, key=lambda x: hashlib.sha256(("entryA-dose|" + x.name).encode()).hexdigest())[0]
    s = json.load(open(d / "agent/tau2_simulation.json")); msgs = s["messages"]
    calls = [(tc["name"], tc.get("arguments")) for m in msgs if m["role"] == "assistant" for tc in (m.get("tool_calls") or [])
             if not READ.match(tc["name"])]
    cust = [text(m) for m in msgs if m["role"] == "user" and text(m).strip()]
    asst = [text(m) for m in msgs if m["role"] == "assistant" and text(m).strip()]
    L = [f"### Rollout {d.name.split('__')[1]} (FAIL, reward 0.0)", "", "Customer turns (verbatim, in order):"]
    L += [f"{i + 1}. {re.sub(r'\s+', ' ', c)[:600]}" for i, c in enumerate(cust)]
    L += ["", "Agent's last replies to the customer:"] + [f"- {re.sub(r'\s+', ' ', a)[:1200]}" for a in asst[-2:]]
    L += ["", "Agent's internal-tool and write calls (in order):"] + [f"- {n}({json.dumps(a, ensure_ascii=False)[:400]})" for n, a in calls]
    L += ["", "Verifier Test Output:", "", "```", tail((d / "verifier/test-stdout.txt").read_text().strip()), "```"]
    return d.name, "\n".join(L)


def main():
    cd = OUT / "cases/XN"
    if cd.exists():
        shutil.rmtree(cd)
    cd.mkdir(parents=True)
    by_task = {}
    for f in sorted((OUT / "cases/ND").glob("*.md")):
        shutil.copy2(f, cd / f.name); by_task.setdefault(f.name.split("__")[0], []).append(f.read_text().rstrip("\n"))
    for t in VALID:
        name, s = valid_case(t); (cd / f"{name}.md").write_text(s + "\n"); by_task.setdefault(t, []).append(s)
    n_tr = sum(map(len, by_task.values()))
    q = ["Iteration 1 evaluation completed.", "", "## 1. Current Iteration Overview",
         "- Results path: `cases/` (one file per failing rollout)", "- **Evaluation**: each task runs up to 2 times",
         "- Pass rate: **0.0%**", "- **Pass@k**: pass@1=0.0%", f"- Tasks: 0 all-pass | {len(by_task)} has-failure | 0 exception",
         f"- Per-trial stats: 0 pass, {n_tr} fail, 0 exception out of {n_tr} trials (trial pass rate: 0.0%)", "",
         "## 2. Task Classification Details", "", f"### ❌ Failed ({len(by_task)}) - Primary optimization target", "",
         f"#### Zero pass ({len(by_task)}) — failed all rollouts", ", ".join(sorted(by_task)), "",
         "## 4. Agent Debugger Analysis (LLM-powered root cause analysis)", f"Analyzed {len(by_task)} tasks ({len(by_task)} debug + 0 summary).", "",
         "### Debug (has failures)", ""]
    for t in sorted(by_task):
        q += [f"#### {t} (0/{len(by_task[t])} pass)", ""] + by_task[t] + [""]
    orig = (OUT / "orig_query_it1.md").read_text()
    q += [orig[orig.index("## Execution Instructions"):]]
    (OUT / "query_XN.md").write_text("\n".join(q))
    # consistency: the ND part of the XN query is the ND query's case text, verbatim
    nd = (OUT / "query_ND.md").read_text()
    for t in ("task_070", "task_071", "task_075"):
        for s in by_task[t]:
            assert s in nd, t
    print({t: len(v) for t, v in by_task.items()}, len("\n".join(q)), "chars")


if __name__ == "__main__":
    main()

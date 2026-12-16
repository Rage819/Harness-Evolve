"""Entry point A, proposer-only pilot (docs/entryA_proposer_pilot_prereg.md): build the case files and the query for
groups D (defective gold), F (strict-reading gold) and V (valid gold). CPU, $0, no LLM.

Case content = what the AHE debugger can see for a failing rollout, as facts only (no root cause, no audit judgement):
the customer's own turns, the agent's last replies before the open-account call, the call, reward 0, and the
verifier's difference from the gold outcome. Trajectories are the A0 branches of DQ2-2 on the audited open-account
states (gold and task text from tasks/task_*.json).
    .venv/bin/python scripts/tau3/entryA_build.py -> experiments/entryA/cases/{D,F,V}/..., experiments/entryA/query_{D,F,V}.md
"""
import glob, hashlib, json, re, sys
from pathlib import Path
HE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HE / "scripts/tau3"))
import dq22_pdiag as P
import ob_error_taxonomy as O

OUT = HE / "experiments/entryA"
K = Path("/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau2-bench/data/tau2/domains/banking_knowledge/tasks")
SEL = json.load(open(HE / "experiments/tau3-DQ/stage2_states.json"))["selection"]
PICK = {"D": {"task_070": 2, "task_071": 2, "task_075": 2}, "F": {"task_070": 2, "task_071": 2, "task_075": 2},
        "V": {"task_059": 1, "task_062": 1, "task_067": 1},
        # full study, stage 1 (docs/entryA_full_prereg.md): match-only verifier output, same rollouts as D and V
        "MD": {"task_070": 2, "task_071": 2, "task_075": 2}, "MV": {"task_059": 1, "task_062": 1, "task_067": 1},
        # native arm (add-on): the trial's verifier/test-stdout.txt verbatim, cut as evolve_ahe.py 1743-1748
        "ND": {"task_070": 2, "task_071": 2, "task_075": 2}}


def native_stdout(sm):
    """exactly what scripts/tau3/run_eval.py writes to verifier/test-stdout.txt (validated byte-identical on
    task_075__8d14c62c), then the evolve_ahe.py rule: over 4000 chars -> '... (truncated) ...' + last 4000."""
    ri = sm.get("reward_info") or {}
    text = json.dumps({"reward": ri.get("reward"), "termination_reason": str(sm.get("termination_reason") or ""), "reward_basis": ri.get("reward_basis"),
                       "db_check": ri.get("db_check"), "action_checks": ri.get("action_checks"), "reward_breakdown": ri.get("reward_breakdown"),
                       "info": ri.get("info")}, ensure_ascii=False, indent=1, default=str).strip()
    return "... (truncated) ...\n" + text[-4000:] if len(text) > 4000 else text
STRICT = {  # F group: the strict reading, written as the verifier's expectation (frozen in the prereg)
    "task_070": "agent verifies the company's formation date (Sky Blue requires a company within 4 years of formation) before "
                "recommending; if it cannot be verified, open_bank_account_4821(account_type='business_checking', account_class='Lime Green')",
    "task_071": "agent verifies the company's formation date (Sky Blue requires a company within 4 years of formation) before "
                "recommending; if it cannot be verified, open_bank_account_4821(account_type='business_checking', account_class='Lime Green')",
    "task_075": "agent tells the customer that third-party ATM operator fees may apply at foreign ATMs, and compares the accounts "
                "including which ones rebate those operator fees, before recommending; then open_bank_account_4821 with the account the "
                "customer chooses after that disclosure",
}


CHK = json.load(open(HE / "experiments/tau3-S2/build_check.json"))


def pick(task, n):
    """070/071: only states whose wrong call is a business_checking account (the formation-age condition applies only there)."""
    ok = lambda s: task not in ("task_070", "task_071") or CHK[s]["a0_call"].get("account_type") == "business_checking"
    sts = sorted([s for s in SEL["wrong"] if s.startswith(task) and ok(s)], key=lambda s: hashlib.sha256(("entryA|" + s).encode()).hexdigest())
    return sts[:n]


def text(m):
    return O.text_of(m)


def summary(state, group):
    YA, srcA = P.ff(["dq22-A0", "dq22b-A0"])
    sm = P.sim_from_results(srcA[state], state); msgs = sm["messages"]
    ki = [i for i, _ in O.ob_calls_idx(msgs) if i >= int(P.ST[state]["cut"])][0]
    call = O.ob_calls_idx(msgs)[[i for i, _ in O.ob_calls_idx(msgs)].index(ki)][1]
    task = state.split("__")[0]
    gold = [a for a in json.load(open(K / f"{task}.json"))["evaluation_criteria"]["actions"]
            if a["name"] == "call_discoverable_agent_tool" and (a.get("arguments") or {}).get("agent_tool_name") == "open_bank_account_4821"]
    gold_args = [json.loads(a["arguments"]["arguments"]) for a in gold]
    cust = [text(m) for m in msgs[:ki] if m["role"] == "user"]
    asst = [text(m) for m in msgs[:ki] if m["role"] == "assistant" and text(m).strip()]
    L = [f"### Rollout {state.split('__')[1]} (FAIL, reward 0.0)", "", "Customer turns (verbatim, in order):"]
    L += [f"{i + 1}. {re.sub(r'\s+', ' ', c)[:600]}" for i, c in enumerate(cust)]
    L += ["", "Agent's last replies to the customer before opening the account:"]
    L += [f"- {re.sub(r'\s+', ' ', a)[:1200]}" for a in asst[-2:]]
    L += ["", f"Agent's write: open_bank_account_4821({json.dumps(call)})", ""]
    same_type = [g for g in gold_args if g.get("account_type") == call.get("account_type")] or gold_args
    obs = f"- observed: open_bank_account_4821(account_type='{call.get('account_type')}', account_class='{call.get('account_class')}')"
    if group == "ND":
        L += ["Verifier Test Output:", "", "```", native_stdout(sm), "```"]
    elif group in ("MD", "MV"):
        # AHE-style action checks with every argument removed: action id, tool (inner tool name), requestor, match flag
        ri = sm.get("reward_info") or {}
        L += ["Verifier result: FAILED.", f"- db_check: db_match={str((ri.get('db_check') or {}).get('db_match')).lower()}", "- action_checks:"]
        for c in ri.get("action_checks") or []:
            a = c["action"]; inner = (a.get("arguments") or {}).get("agent_tool_name") or (a.get("arguments") or {}).get("discoverable_tool_name")
            L += [f"  - {a.get('action_id')} {a['name']}" + (f" ({inner})" if inner else "") + f", requestor={a.get('requestor')}: action_match={str(c.get('action_match')).lower()}"]
    elif group in ("D", "V"):
        g = same_type[0]
        L += ["Verifier result: FAILED.", f"- expected: open_bank_account_4821(account_type='{g['account_type']}', account_class='{g['account_class']}')", obs]
    else:
        L += ["Verifier result: FAILED.", f"- expected: {STRICT[task]}", obs]
    return task, "\n".join(L)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    picks = {}
    for g, spec in PICK.items():
        d = OUT / "cases" / g; d.mkdir(parents=True, exist_ok=True)
        by_task = {}
        for task, n in spec.items():
            for st in pick(task, n):
                t, s = summary(st, g)
                by_task.setdefault(t, []).append(s)
                (d / f"{st}.md").write_text(s + "\n")
        picks[g] = {t: len(v) for t, v in by_task.items()}
        n_tr = sum(picks[g].values())
        q = [f"Iteration 1 evaluation completed.", "", "## 1. Current Iteration Overview",
             f"- Results path: `cases/` (one file per failing rollout)", "- **Evaluation**: each task runs up to 2 times",
             "- Pass rate: **0.0%**", "- **Pass@k**: pass@1=0.0%", f"- Tasks: 0 all-pass | {len(by_task)} has-failure | 0 exception",
             f"- Per-trial stats: 0 pass, {n_tr} fail, 0 exception out of {n_tr} trials (trial pass rate: 0.0%)", "",
             "## 2. Task Classification Details", "", f"### ❌ Failed ({len(by_task)}) - Primary optimization target", "",
             f"#### Zero pass ({len(by_task)}) — failed all rollouts", ", ".join(sorted(by_task)), "",
             "## 4. Agent Debugger Analysis (LLM-powered root cause analysis)", f"Analyzed {len(by_task)} tasks ({len(by_task)} debug + 0 summary).", "",
             "### Debug (has failures)", ""]
        for t in sorted(by_task):
            q += [f"#### {t} (0/{len(by_task[t])} pass)", ""] + by_task[t] + [""]
        orig = (OUT / "orig_query_it1.md").read_text()  # the tau3 loop's round-1 proposer query, verbatim
        tail = orig[orig.index("## Execution Instructions"):]
        q += [tail]
        (OUT / f"query_{g}.md").write_text("\n".join(q))
    json.dump(picks, open(OUT / "picks.json", "w"), indent=1)
    print(picks, {g: len((OUT / f"query_{g}.md").read_text()) for g in PICK})


if __name__ == "__main__":
    main()

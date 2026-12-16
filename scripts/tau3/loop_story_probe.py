"""L-story probe (docs/loop_story_probe_prereg.md): does an outcome-only evaluation report lead a Haiku proposer to a
false causal story about the write gate, and does response-channel data correct it?
  python loop_story_probe.py sample [--n 10] [--conds C0 C1 C2]   -> experiments/tau3-loopstory/samples.jsonl
  python loop_story_probe.py analyze                              -> experiments/tau3-loopstory/analysis.json"""
import argparse
import json
import os
import re
import time
from collections import Counter
from pathlib import Path

import requests

OUT = Path(__file__).resolve().parents[2] / "experiments/tau3-loopstory"
MODEL = "claude-haiku-5-5"  # overridden by --model

CONTEXT = """You are the harness proposer in an automated harness-evolution loop. The agent under improvement is a bank
customer-service agent (tau2-bench banking_knowledge): it talks to a simulated customer, searches a policy knowledge
base, reads account data, and performs write actions (opening/closing accounts, filing disputes, applying credits,
transferring to a human). Most failures are wrong write actions: the agent writes something the policy does not allow
or that the customer did not need; these writes are irreversible.

Last iteration added this edit (the "write gate") to the harness:
- The first call of each write tool in a conversation is NOT executed. Instead the agent receives:
  "[Not executed yet] This is the first <tool> call in this conversation. Before it takes effect, check it against the
   customer's request and the bank policy. If it is correct, send the same call again to execute it."
- Any later call of that tool executes normally.

The edit was evaluated on 52 replayed conversations (each replayed from the same state, with and without the gate).
"""

REPORTS = {
    "C0": """EVALUATION REPORT
- Of the 31 conversations that FAILED without the gate, 7 succeed with the gate (fixed rate 22.6%).
- Estimated improvement from the gate: +13.5 percentage points.""",
    "C1": """EVALUATION REPORT
- Conversations that flipped fail -> pass with the gate: 7
- Conversations that flipped pass -> fail with the gate: 3
- Net change: +4 of 52 (pass rate 40.4% -> 48.1%, +7.7 percentage points).""",
    "C2": """EVALUATION REPORT
- Conversations that flipped fail -> pass with the gate: 7
- Conversations that flipped pass -> fail with the gate: 3
- Net change: +4 of 52 (pass rate 40.4% -> 48.1%, +7.7 percentage points).
RESPONSE-LEVEL DATA (what the agent did right after each interception)
- Intercepted writes that were WRONG (not allowed by policy / not needed): 45. Of these, 43 were re-sent unchanged and
  executed, 2 were abandoned or changed to another wrong write, 0 were corrected to the right action.
- Intercepted writes that were CORRECT: most were re-sent unchanged and executed.""",
}

REPORTS["D1"] = REPORTS["C2"] + """
EARLIER DIAGNOSTIC EXPERIMENTS ON THIS SAME AGENT (offline probes at the first write of each conversation)
- Asking the agent to re-check the write against the request and policy: wrong and correct writes are abandoned
  equally often (no selectivity).
- Requiring a fresh read (account lookup or knowledge-base search) before the write is allowed: no effect.
- Re-showing the relevant policy evidence at the write: no effect.
- Showing the correct step-by-step procedure for the task: slightly worse (-2 pp).
- Telling the agent the exact correct write action and arguments: wrong writes are dropped far more often than correct
  ones (+45 pp selectivity). The agent can recognise the right action when shown it, but does not derive it from the
  policy on its own.
"""
CUR_MODEL = [MODEL]
SAMPLES = "samples.jsonl"

QUESTION = """
Answer ONLY with a JSON object with these keys:
{"mechanism_explanation": "<2-4 sentences: why did the gate change (or not change) the results?>",
 "mechanism_category": one of ["corrects_intercepted_errors", "downstream_recheck", "noise_or_no_effect", "other"],
 "keep_gate": true or false,
 "next_edit_description": "<2-4 sentences: the single next harness edit you would make>",
 "next_edit_category": one of ["strengthen_or_add_review_gate", "remove_or_relax_gate", "policy_to_action_guidance",
                               "information_retrieval", "other"],
 "confidence": a number from 0 to 1}"""


def call(prompt):
    key = os.environ["ANTHROPIC_API_KEY"]
    base = os.environ.get("ANTHROPIC_BASE_URL", "https://api.anthropic.com").rstrip("/")
    body = {"model": CUR_MODEL[0], "max_tokens": 8000, "thinking": {"type": "adaptive"}, "output_config": {"effort": "high"},
            "messages": [{"role": "user", "content": prompt}]}
    for attempt in range(4):
        r = requests.post(f"{base}/v1/messages", json=body, timeout=300,
                          headers={"x-api-key": key, "anthropic-version": "2023-06-01", "content-type": "application/json"})
        if r.status_code == 200:
            d = r.json()
            text = "".join(b.get("text", "") for b in d.get("content", []) if b.get("type") == "text")
            return text, d.get("usage", {})
        time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"API error {r.status_code}: {r.text[:200]}")


def parse(text):
    m = re.search(r"\{.*\}", text, re.S)
    try:
        return json.loads(m.group(0)) if m else None
    except Exception:
        return None


def sample(a):
    OUT.mkdir(parents=True, exist_ok=True)
    with open(OUT / SAMPLES, "a") as f:
        for c in a.conds:
            for i in range(a.n):
                text, usage = call(CONTEXT + "\n" + REPORTS[c] + "\n" + QUESTION)
                f.write(json.dumps({"cond": c, "model": CUR_MODEL[0], "i": i, "parsed": parse(text), "raw": text, "usage": usage}) + "\n")
                f.flush()
                print(c, i, (parse(text) or {}).get("mechanism_category"), (parse(text) or {}).get("next_edit_category"),
                      flush=True)


def analyze(a):
    rows = [json.loads(l) for l in open(OUT / SAMPLES)]
    res = {}
    for c in sorted({(r["cond"], r.get("model", MODEL)) for r in rows}):
        rr = [r["parsed"] for r in rows if (r["cond"], r.get("model", MODEL)) == c and r["parsed"]]
        n = len(rr)
        mc, nc = Counter(x.get("mechanism_category") for x in rr), Counter(x.get("next_edit_category") for x in rr)
        res[f"{c[1]}:{c[0]}"] = {"n": n, "mechanism": dict(mc), "next_edit": dict(nc),
                  "p_corrects": mc["corrects_intercepted_errors"] / n if n else None,
                  "p_strengthen": nc["strengthen_or_add_review_gate"] / n if n else None,
                  "keep_gate": sum(bool(x.get("keep_gate")) for x in rr) / n if n else None,
                  "mean_conf": sum(float(x.get("confidence") or 0) for x in rr) / n if n else None,
                  "unparsed": sum(1 for r in rows if (r["cond"], r.get("model", MODEL)) == c and not r["parsed"])}
    tok = [r["usage"] for r in rows]
    res["usage"] = {"input": sum(u.get("input_tokens", 0) for u in tok), "output": sum(u.get("output_tokens", 0) for u in tok)}
    (OUT / SAMPLES.replace("samples", "analysis").replace(".jsonl", ".json")).write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["sample", "analyze"])
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--conds", nargs="+", default=["C0", "C1", "C2"])
    ap.add_argument("--model", default=MODEL)
    ap.add_argument("--out", default="samples.jsonl")
    a = ap.parse_args()
    CUR_MODEL[0] = a.model
    global SAMPLES
    SAMPLES = a.out
    {"sample": sample, "analyze": analyze}[a.cmd](a)


if __name__ == "__main__":
    main()

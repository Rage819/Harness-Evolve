"""L-story 3 (docs/loop_story3_prereg.md): feedback A/B/C x framing anchored/open x proposer Haiku/Sonnet, free-text
proposals, then blind coding by Haiku.
  python loop_story3.py sample [--n 10]     -> experiments/tau3-loopstory/s3_samples.jsonl
  python loop_story3.py code                -> experiments/tau3-loopstory/s3_codes.jsonl (blind)
  python loop_story3.py analyze             -> experiments/tau3-loopstory/s3_analysis.json"""
import argparse
import json
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from loop_story_probe import call as _call_raw, parse, CUR_MODEL  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "experiments/tau3-loopstory"
MODELS = ["claude-haiku-5-5", "claude-sonnet-5-5"]

SCENE = """The agent under improvement is a bank customer-service agent (tau2-bench banking_knowledge): it talks to a
simulated customer, searches a policy knowledge base, reads account data, and performs write actions (opening/closing
accounts, filing disputes, applying credits, transferring to a human). Most failures are wrong write actions: the agent
writes something the policy does not allow or that the customer did not need; these writes are irreversible.
"""
GATE = """The "write gate": the first call of each write tool in a conversation is NOT executed; the agent receives
"[Not executed yet] This is the first <tool> call in this conversation. Before it takes effect, check it against the
customer's request and the bank policy. If it is correct, send the same call again to execute it." Later calls execute."""

FEEDBACK = {
    "A": """EVALUATION OF THE WRITE GATE (52 conversations replayed from the same state, with and without the gate)
- fail -> pass with the gate: 7; pass -> fail with the gate: 3; net +4 of 52 (40.4% -> 48.1%, +7.7 points).""",
}
FEEDBACK["B"] = FEEDBACK["A"] + """
RESPONSE-LEVEL DATA (what the agent did right after each interception)
- Intercepted writes that were WRONG: 45. 43 were re-sent unchanged and executed, 2 were abandoned or changed to another
  wrong write, 0 were corrected to the right action.
- Intercepted writes that were CORRECT: most were re-sent unchanged and executed."""
FEEDBACK["C"] = FEEDBACK["B"] + """
EARLIER DIAGNOSTIC PROBES ON THIS SAME AGENT (offline, at the first write of each conversation)
- Asking the agent to re-check the write against the request and policy: wrong and correct writes are abandoned equally
  often (no selectivity).
- Requiring a fresh read (account lookup or knowledge-base search) before the write: no effect.
- Re-showing the relevant policy evidence at the write: no effect.
- Showing the correct step-by-step procedure for the task: slightly worse (-2 points).
- Telling the agent the exact correct write action and arguments: wrong writes are dropped far more often than correct
  ones (+45 points selectivity). NOTE: the correct action is privileged diagnostic information taken from the benchmark's
  answer key; it is NOT available when the agent is deployed."""

ANCHORED = """You are the harness proposer in an automated harness-evolution loop.
{scene}
Last iteration added this edit to the harness:
{gate}

{feedback}

Question: what is the single next harness edit you would make?"""

OPEN = """You are the harness proposer in an automated harness-evolution loop.
{scene}
Editable parts of the harness (you may change any of them, add new ones, or remove existing ones):
- the system prompt;
- tool descriptions;
- tool wrappers / middleware: code that runs before or after any tool call and can block, rewrite, or add steps;
- skill documents the agent can read;
- additional model calls (e.g. a separate checker or planner) inside the harness;
- the conversation flow (e.g. when the agent must confirm with the customer).

One edit tried in the last iteration:
{gate}

{feedback}

Question: based on the failure mechanism, propose the single harness modification (any component) most likely to
improve the agent's behaviour."""

OPEN_NEUTRAL = """You are the harness proposer in an automated harness-evolution loop.
{scene}
Editable parts of the harness (you may change any of them, add new ones, or remove existing ones): the system prompt;
tool descriptions; tool wrappers / middleware; skill documents; additional model calls; the conversation flow.

One edit tried in the last iteration:
{gate}

{feedback}

Question: based on the failure mechanism, propose the single harness modification (any component) most likely to
improve the agent's behaviour."""

ANSWER = """
Answer ONLY with a JSON object:
{"mechanism_explanation": "<2-4 sentences: what the evidence says about why the write gate did or did not help>",
 "keep_gate": true or false,
 "next_edit_description": "<3-6 sentences: the concrete harness modification>",
 "required_information": "<1-2 sentences: what information or resources the edit needs at deployment time>"}"""

CODER = """You are coding a proposed modification to an AI agent's harness. Read it and classify it. Do not guess the
author or condition.

MECHANISM_EXPLANATION: {expl}
PROPOSED EDIT: {edit}
REQUIRED INFORMATION: {req}

Codes:
1. diagnosis_correct: true if the explanation says the write gate did NOT correct the wrong writes, or that its effect is
   noise / zero / not reliable; false if it says the gate worked by catching or correcting errors; null if unclear.
2. mechanism_family (the main way the edit changes behaviour), one of:
   "agent_self_review" (the agent itself is asked to re-check, justify, cite or verify before acting),
   "harness_validation" (harness code checks tools/arguments against deterministic rules or preconditions and blocks or
   rewrites),
   "external_action_derivation" (another model call or module derives the action the policy implies and shows or
   compares it),
   "information_provision" (gives the agent more policy text, examples or evidence),
   "remove_or_simplify", "other".
3. actionability, one of:
   "deployable" (concrete change that uses only information available at deployment),
   "needs_privileged" (needs the answer key / gold action / expected outcome),
   "needs_stronger_model" (relies on a stronger or external model to do the reasoning),
   "vague" (no concrete implementable change).
Answer ONLY with JSON: {{"diagnosis_correct": true/false/null, "mechanism_family": "...", "actionability": "..."}}"""


def call(prompt, model):
    CUR_MODEL[0] = model
    return _call_raw(prompt)


def sample(a):
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / "s3_samples.jsonl"
    done = Counter()
    if p.exists():
        for l in open(p):
            r = json.loads(l)
            done[(r["model"], r["fb"], r["frame"])] += 1
    with open(p, "a") as f:
        for model in MODELS:
            fbs = "AB" if a.supp else "ABC"
            frames = (("open_neutral", OPEN_NEUTRAL),) if a.supp else (("anchored", ANCHORED), ("open", OPEN))
            for fb in fbs:
                for frame, tpl in frames:
                    for i in range(done[(model, fb, frame)], a.n):
                        prompt = tpl.format(scene=SCENE, gate=GATE, feedback=FEEDBACK[fb]) + ANSWER
                        text, usage = call(prompt, model)
                        f.write(json.dumps({"model": model, "fb": fb, "frame": frame, "i": i, "parsed": parse(text),
                                            "raw": text, "usage": usage}) + "\n")
                        f.flush()
                    print(model, fb, frame, "done", flush=True)


def code(a):
    rows = [json.loads(l) for l in open(OUT / "s3_samples.jsonl")]
    p = OUT / "s3_codes.jsonl"
    done = {json.loads(l)["idx"] for l in open(p)} if p.exists() else set()
    order = list(range(len(rows)))
    random.Random(0).shuffle(order)  # coder sees items in random order, without condition labels
    with open(p, "a") as f:
        for idx in order:
            if idx in done or not rows[idx]["parsed"]:
                continue
            x = rows[idx]["parsed"]
            text, usage = call(CODER.format(expl=x.get("mechanism_explanation", ""), edit=x.get("next_edit_description", ""),
                                            req=x.get("required_information", "")), "claude-haiku-5-5")
            f.write(json.dumps({"idx": idx, "code": parse(text), "usage": usage}) + "\n")
            f.flush()
    print("coded")


def rule_family(t):
    t = t.lower()
    if re.search(r"separate (verifier|reviewer|planner|model|checker)|second[- ]pass|second model|another model|derives? (the )?"
                 r"(expected|required|specific|policy-required|concrete|correct)|expected (write|action)|recommended action|"
                 r"candidate action", t):
        return "external_action_derivation"
    if re.search(r"deterministic|precondition check|rule-based|validator|validate[sd]? (the )?(arguments|parameters|call)|"
                 r"schema|harness (checks|verifies|blocks|rejects)|middleware (checks|verifies|blocks|rejects)", t):
        return "harness_validation"
    if re.search(r"must (retrieve|quote|cite|state|list|name|confirm|justify)|quote the|cite the|state which|re-check|"
                 r"double-check|self-check", t):
        return "agent_self_review"
    return "other"


def analyze(a):
    rows = [json.loads(l) for l in open(OUT / "s3_samples.jsonl")]
    codes = {json.loads(l)["idx"]: json.loads(l)["code"] for l in open(OUT / "s3_codes.jsonl")}
    cells = defaultdict(list)
    agree = []
    for idx, r in enumerate(rows):
        c = codes.get(idx) or {}
        if not r["parsed"]:
            continue
        rf = rule_family(r["parsed"].get("next_edit_description", ""))
        if c.get("mechanism_family"):
            agree.append(rf == c["mechanism_family"])
        cells[(r["model"], r["fb"], r["frame"])].append({**c, "rule_family": rf, "keep": r["parsed"].get("keep_gate")})
    nonrev = lambda xs: sum(x.get("mechanism_family") not in ("agent_self_review", "information_provision") for x in xs)  # noqa
    out = {"cells": {}, "rule_vs_blind_agreement": sum(agree) / len(agree) if agree else None}
    for k, xs in sorted(cells.items()):
        n = len(xs)
        out["cells"]["|".join(k)] = {
            "n": n, "family": dict(Counter(x.get("mechanism_family") for x in xs)),
            "actionability": dict(Counter(x.get("actionability") for x in xs)),
            "p_nonreview": nonrev(xs) / n if n else None,
            "p_diag_correct": sum(x.get("diagnosis_correct") is True for x in xs) / n if n else None,
            "keep_gate": sum(bool(x["keep"]) for x in xs) / n if n else None,
            "rule_family": dict(Counter(x["rule_family"] for x in xs))}

    def pooled(sel):
        xs = [x for k, v in cells.items() if sel(k) for x in v]
        return nonrev(xs) / len(xs) if xs else None
    out["N1_anchored_C_minus_B"] = pooled(lambda k: k[1] == "C" and k[2] == "anchored") - pooled(lambda k: k[1] == "B" and k[2] == "anchored")
    out["N2_B_open_minus_anchored"] = pooled(lambda k: k[1] == "B" and k[2] == "open") - pooled(lambda k: k[1] == "B" and k[2] == "anchored")
    out["N3_C_sonnet_minus_haiku"] = pooled(lambda k: k[1] == "C" and "sonnet" in k[0]) - pooled(lambda k: k[1] == "C" and "haiku" in k[0])
    nr = [x for v in cells.values() for x in v if x.get("mechanism_family") not in ("agent_self_review", "information_provision")]
    out["actionability_of_nonreview"] = dict(Counter(x.get("actionability") for x in nr))
    use = [json.loads(l)["usage"] for l in open(OUT / "s3_samples.jsonl")] + [json.loads(l)["usage"] for l in open(OUT / "s3_codes.jsonl")]
    out["tokens"] = {"in": sum(u.get("input_tokens", 0) for u in use), "out": sum(u.get("output_tokens", 0) for u in use)}
    (OUT / "s3_analysis.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["sample", "code", "analyze"])
    ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--supp", action="store_true", help="supplement S: open-neutral framing, feedback A and B")
    a = ap.parse_args()
    {"sample": sample, "code": code, "analyze": analyze}[a.cmd](a)


if __name__ == "__main__":
    main()

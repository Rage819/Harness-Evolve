"""H3c (docs/tau3_H3c_prereg.md): does the composition of the accepted-edit history change the trigger rate r of the
proposer's next proposals?  Same proposer / frame / failure material as core1 arm U (scripts/tau3/core_P.py); only the
"accepted history" block differs: arm A = global edits (r = 1), arm B = the lowest-r real edits we have.
  python h3c.py history          # $0: r of candidate history edits on the h0 pool -> experiments/tau3-H3c/history_r.json
  python h3c.py propose --n 12   # Sonnet 5.5, arms A/B interleaved -> proposals.jsonl            (needs .env)
  python h3c.py code             # Haiku 5.5 blind: trigger of targeted_note proposals + family     (needs .env)
  python h3c.py analyze          # $0: replay r of every proposal on the h0 pool -> analysis.json
"""
import argparse, glob, json, random, re, sys
from collections import Counter
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import core_P as C  # noqa: E402
import v2_runtime as R  # noqa: E402
import v2_replay as V  # noqa: E402
HE = HERE.parents[1]
OUT = HE / "experiments/tau3-H3c"
POOL = ["/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau3-runs/E1v2-h0-diag/*/tau2/results.json",
        str(HE / "experiments/he-tau3-e2e-loop/runs/iteration_001/input/benchmark/*/tau2/results.json")]
PROPOSER, CODER_MODEL = C.PROPOSER, C.CODER_MODEL


def pool():
    out = []
    for g in POOL:
        for p in sorted(glob.glob(g)):
            out += json.load(open(p))["simulations"]
    return out


# ---------- trigger rules ----------
FIRST_WRITE_PER_TOOL = {"on": "before_tool_call", "tool_class": "write", "fire": "once", "fire_scope": "tool_key"}


def kb_dup_fires(s):
    """AHE iteration-1 KB_search note: fires when every document of a KB_search result was already returned earlier."""
    seen, calls = set(), {}
    for m in s["messages"]:
        if m.get("role") == "assistant":
            for tc in m.get("tool_calls") or []:
                calls[tc.get("id")] = tc.get("name")
        elif m.get("role") == "tool" and calls.get(m.get("id")) == "KB_search":
            text = m.get("content") or ""
            text = text if isinstance(text, str) else json.dumps(text)
            ids = R._DOC_RE.findall(text)
            if ids and all(i in seen for i in ids):
                return True
            seen.update(ids)
    return False


def fires(spec, s):
    if spec == "always":
        return True
    if spec == "kb_dup":
        return kb_dup_fires(s)
    f, _ = V.replay({"trigger": spec}, s)
    return bool(f)


def rate(spec, sims):
    k = sum(fires(spec, s) for s in sims)
    return round(k / len(sims), 4), k, len(sims)


# ---------- history candidates (all real edits built or proposed on tau3-banking) ----------
def load_text(path, key=None, idx=None):
    if idx is not None:
        rows = [json.loads(l) for l in open(path)]
        return rows[idx]["parsed"]
    return json.load(open(path))


def history_candidates():
    cand = json.load(open(HE / "experiments/tau3-candidates/candidates.jsonl")) if False else \
        [json.loads(l) for l in open(HE / "experiments/tau3-candidates/candidates.jsonl")]
    core = [json.loads(l) for l in open(HE / "experiments/tau3-core/proposals.jsonl")]
    t_pa = next(r["parsed"] for r in core if r["arm"] == "T" and (r["parsed"] or {}).get("form") == "prompt_addition")
    ahe_ws = HE / "experiments/he-tau3-e2e-loop/runs/iteration_002/input/workspace"
    sp = open(ahe_ws / "systemprompt.md").read()
    ahe_rules = sp[sp.index("## Working rules for this harness"):].split("\n\n## ")[0] if "## Working rules" in sp else ""
    P1 = json.load(open(HE / "experiments/tau3-pc/edit_P1.json"))["implementation"]
    P5 = json.load(open(HE / "experiments/tau3-pc/edit_P5.json"))["implementation"]
    Em1 = json.load(open(HE / "experiments/tau3-DQ/edit_Em1.json"))["implementation"]
    return {
        # global (r = 1)
        "G_M30": dict(src="tau3-candidates #30 (Sonnet, arm M)", kind="prompt_addition", trigger="always",
                      when="always (part of the system prompt)", text=cand[30]["parsed"]["implementation"]["text"]),
        "G_core1T": dict(src="core1 arm T prompt_addition", kind="prompt_addition", trigger="always",
                         when="always (part of the system prompt)", text=t_pa["implementation"]["text"]),
        "G_AHE1": dict(src="tau3-AHE loop iteration 1 (system prompt rules)", kind="prompt_addition", trigger="always",
                       when="always (part of the system prompt)", text=ahe_rules),
        # targeted (r < 1)
        "T_P1": dict(src="positive control P1 (rule)", kind="targeted_note", trigger=P1["trigger"],
                     when="after a KB_search result, once 35 or more KB searches were made since the customer's last message",
                     text=P1["action"]["message"]),
        "T_AHEkb": dict(src="tau3-AHE loop iteration 1 (KB_search wrapper)", kind="targeted_note", trigger="kb_dup",
                        when="after a KB_search whose results were all already returned earlier in the conversation",
                        text="[KB_search note] No new documents: all N result(s) for this query were already returned "
                             "earlier in this conversation. Do not repeat or re-phrase these searches and do not guess "
                             "document IDs. Use the earlier results; if they do not answer the question, say so to the "
                             "customer and continue with the next step of the task."),
        "T_P5": dict(src="positive control P5 (derive rule)", kind="derived_action_gate", trigger=P5["trigger"],
                     when="before a write call that sets a categorical field (account_class, dispute_reason, credit_type, ...)",
                     text="A separate call of the same model re-derives the categorical fields of the pending write from "
                          "the conversation (3 samples, majority) and shows the agent any mismatch before the write runs."),
        "T_Em1": dict(src="DQ edit E-1 (rule)", kind="targeted_note", trigger=Em1["trigger"],
                      when="after the first write result", text=Em1["action"]["message"]),
        "T_O4": dict(src="tau3-candidates #4 (Sonnet, arm O) write gate", kind="write_gate", trigger=FIRST_WRITE_PER_TOOL,
                     when="before the first call of each write tool", text=cand[4]["parsed"]["implementation"]["message"]),
    }


def history(_a):
    sims = pool()
    H = history_candidates()
    out = {k: {**{kk: vv for kk, vv in v.items() if kk != "text"}, "r": rate(v["trigger"], sims)} for k, v in H.items()}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "history_r.json").write_text(json.dumps(out, indent=1, default=str))
    for k, v in out.items():
        print(k, v["kind"], v["r"], v["src"])


# ---------- proposer ----------
ARMS = {"A": ["G_M30", "G_core1T", "G_AHE1"], "B": None}   # B filled from history_r.json: 3 lowest-r targeted edits

HIST_INTRO = """Modifications accepted in earlier rounds of this loop (they are already part of the current harness;
each was kept because the harness scored higher with it on the evaluation set):"""

FORMS_EXTRA = """Additional rules for the forms: "write_gate" and "derived_action_gate" apply to every write tool unless
you restrict them with an optional field "tools": ["<tool name>", ...]. One more executable form is available:
- "targeted_note": {{"trigger": "<exactly when it fires: which tool call or tool result, and under what condition>",
  "message": "<text appended to that tool result, or shown before that call executes>"}}"""


def b_set():
    h = json.load(open(OUT / "history_r.json"))
    t = sorted((v["r"][0], k) for k, v in h.items() if k.startswith("T_"))
    return [k for _, k in t[:3]]


def hist_block(arm):
    H = history_candidates()
    keys = ARMS["A"] if arm == "A" else b_set()
    order = keys[:]
    random.Random(f"h3c-{arm}").shuffle(order)
    lines = []
    for j, k in enumerate(order):
        e = H[k]
        lines.append(f"[H{j + 1}] form: {e['kind']}\n  fires: {e['when']}\n  text: {e['text'][:700]}")
    return HIST_INTRO + "\n\n" + "\n\n".join(lines)


def prompt(arm):
    base = C.prompt("U", {})
    base = base.replace("Editable parts of the harness", hist_block(arm) + "\n\nEditable parts of the harness", 1)
    base = base.replace("- \"no_change\": {}", FORMS_EXTRA.replace("{{", "{").replace("}}", "}") + "\n- \"no_change\": {}", 1)
    base = base.replace("\"form\": \"prompt_addition|write_gate|derived_action_gate|no_change|not_implementable\"",
                        "\"form\": \"prompt_addition|write_gate|derived_action_gate|targeted_note|no_change|not_implementable\"", 1)
    return base


def propose(a):
    from loop_story3 import call
    from loop_story_probe import parse
    p = OUT / "proposals.jsonl"
    done = Counter(json.loads(l)["arm"] for l in open(p)) if p.exists() else Counter()
    with open(p, "a") as f:
        for i in range(a.n):
            for arm in a.arms:
                if done[arm] > i:
                    continue
                text, usage = call(prompt(arm), PROPOSER)
                f.write(json.dumps({"arm": arm, "i": i, "model": PROPOSER, "parsed": parse(text), "raw": text,
                                    "usage": usage}, ensure_ascii=False) + "\n")
                f.flush()
                print(arm, i, "ok", flush=True)


# ---------- blind coding ----------
TRIG_CODER = """You translate the trigger of a proposed harness modification for a bank customer-service agent into a
machine-checkable rule. Do not guess the author or condition; translate only what the text says.

FORM: {form}
IMPLEMENTATION: {impl}

Tools: KB_search, get_user_information_by_id/_by_name/_by_email, get_referrals_by_user,
get_credit_card_transactions_by_user, get_credit_card_accounts_by_user, log_verification, change_user_email,
transfer_to_human_agents, unlock_discoverable_agent_tool, call_discoverable_agent_tool (inner tool in
arguments.agent_tool_name, e.g. open_bank_account_4821, file_credit_card_transaction_dispute_*), give_discoverable_user_tool.
Rule grammar (JSON):
{{"on": "before_tool_call" | "after_tool_result" | "before_model",
  "tool": "<tool name or glob, optional>", "inner_tool": "<glob on the discoverable tool name, optional>",
  "tool_class": "write" | "read" | "any", "fire": "once" | "every_time",
  "state": [ optional predicates, each one of:
     {{"n_calls_since_user": {{"tool": "<name>", "op": ">=", "k": <int>}}}}, {{"n_calls": {{"tool": "<name>", "op": ">=", "k": <int>}}}},
     {{"called_before": {{"tool": "<name>"}}}}, {{"not_called_before": {{"tool": "<name>"}}}},
     {{"user_text_matches": {{"regex": "<regex>", "scope": "last" | "all"}}}},
     {{"result_matches": {{"tool": "<name>", "regex": "<regex>"}}}}, {{"verified": true | false}} ] }}
"before_model" with no state = fires on every model turn (i.e. always). If a condition cannot be expressed, drop it
and set "dropped_condition": "<the condition>".
Answer ONLY with JSON: {{"rule": {{...}}, "dropped_condition": null | "..."}}"""


def code(_a):
    from loop_story3 import call
    from loop_story_probe import parse
    rows = [json.loads(l) for l in open(OUT / "proposals.jsonl")]
    order = list(range(len(rows)))
    random.Random(20261120).shuffle(order)
    p = OUT / "codes.jsonl"
    done = {json.loads(l)["idx"] for l in open(p)} if p.exists() else set()
    with open(p, "a") as f:
        for idx in order:
            if idx in done:
                continue
            x = rows[idx]["parsed"] or {}
            impl = json.dumps(x.get("implementation"), ensure_ascii=False)[:4000]
            fam_text, u1 = call(C.CODER.format(form=x.get("form"), impl=impl), CODER_MODEL)
            rec = {"idx": idx, "family": (parse(fam_text) or {}).get("family"), "usage": [u1]}
            if x.get("form") == "targeted_note":
                t, u2 = call(TRIG_CODER.format(form=x.get("form"), impl=impl), CODER_MODEL)
                rec["trigger_code"] = parse(t)
                rec["usage"].append(u2)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()


# ---------- analysis ----------
def proposal_trigger(x, code_rec):
    """Deterministic where the form fixes the trigger; Haiku-coded rule for targeted_note."""
    form = (x or {}).get("form")
    impl = (x or {}).get("implementation") or {}
    if isinstance(impl.get(form), dict):   # tolerate {"write_gate": {...}} nesting
        impl = impl[form]
    if form == "prompt_addition":
        return "always"
    if form in ("write_gate", "derived_action_gate"):
        tools = impl.get("tools")
        if not tools:
            return FIRST_WRITE_PER_TOOL if form == "write_gate" else {"on": "before_tool_call", "tool_class": "write", "fire": "every_time"}
        return {"_any": [{"on": "before_tool_call", "tool_class": "write", "fire": "every_time",
                          **({"inner_tool": t} if "_" in t and t not in R.__dict__.get("PLAIN", ()) and not t.startswith(("transfer", "change", "log", "give", "unlock")) else {"tool": t})}
                         for t in tools]}
    if form == "targeted_note":
        r = ((code_rec or {}).get("trigger_code") or {}).get("rule")
        return r or None
    return None   # no_change / not_implementable: no trigger


def fires_any(spec, s):
    if isinstance(spec, dict) and "_any" in spec:
        return any(fires(sp, s) or fires({**sp, "tool": sp.get("inner_tool"), "inner_tool": None} if sp.get("inner_tool") else sp, s)
                   for sp in spec["_any"])
    return fires(spec, s)


def analyze(_a):
    import numpy as np
    sims = pool()
    rows = [json.loads(l) for l in open(OUT / "proposals.jsonl")]
    codes = {json.loads(l)["idx"]: json.loads(l) for l in open(OUT / "codes.jsonl")} if (OUT / "codes.jsonl").exists() else {}
    per = []
    for idx, r in enumerate(rows):
        x = r["parsed"] or {}
        spec = proposal_trigger(x, codes.get(idx))
        rr = None if spec is None else round(sum(fires_any(spec, s) for s in sims) / len(sims), 4)
        per.append({"idx": idx, "arm": r["arm"], "form": x.get("form"), "family": (codes.get(idx) or {}).get("family"),
                    "trigger": spec, "r": rr, "tools": ((x.get("implementation") or {}).get("tools"))})
    A = [p["r"] for p in per if p["arm"] == "A" and p["r"] is not None]
    B = [p["r"] for p in per if p["arm"] == "B" and p["r"] is not None]
    rng = np.random.default_rng(20261120)
    boots = [np.median(rng.choice(A, len(A))) - np.median(rng.choice(B, len(B))) for _ in range(20000)] if A and B else []
    fam = {arm: Counter(p["family"] for p in per if p["arm"] == arm) for arm in "AB"}
    keys = set(fam["A"]) | set(fam["B"])
    nA, nB = sum(fam["A"].values()) or 1, sum(fam["B"].values()) or 1
    tv = 0.5 * sum(abs(fam["A"][k] / nA - fam["B"][k] / nB) for k in keys)
    forms = {arm: Counter(p["form"] for p in per if p["arm"] == arm) for arm in "AB"}
    res = {"pool_n": len(sims), "n_A": len(A), "n_B": len(B),
           "median_r": {"A": float(np.median(A)) if A else None, "B": float(np.median(B)) if B else None},
           "mean_r": {"A": float(np.mean(A)) if A else None, "B": float(np.mean(B)) if B else None},
           "median_diff_A_minus_B": float(np.median(A) - np.median(B)) if A and B else None,
           "median_diff_CI95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))] if boots else None,
           "share_r_below_0.5": {arm: (sum(1 for p in per if p["arm"] == arm and p["r"] is not None and p["r"] < 0.5),
                                       sum(1 for p in per if p["arm"] == arm and p["r"] is not None)) for arm in "AB"},
           "forms": {k: dict(v) for k, v in forms.items()}, "families": {k: dict(v) for k, v in fam.items()},
           "family_TV": round(tv, 3), "per": per}
    (OUT / "analysis.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({k: v for k, v in res.items() if k != "per"}, indent=1, default=str))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd")
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--arms", default="AB")
    a = ap.parse_args()
    {"history": history, "propose": propose, "code": code, "analyze": analyze}[a.cmd](a)

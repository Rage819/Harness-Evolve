"""H4-0 (docs/tau3_H4_prereg_draft.md v2): supply side. Arm a = H3c U frame (no history); arm b = same failures plus an
open_bank cluster dossier and a hard scope (v2 trigger_rule on open_bank_account_4821, format + leak checks, <= 2
rewrites). r by offline replay on the H3c h0 pool (200 conversations).
  python h4.py dossier           # $0 -> experiments/tau3-H4/dossier.json, dossier.txt
  python h4.py propose --n 10    # Sonnet 5.5 (needs .env)
  python h4.py code              # Haiku: family for all, trigger for arm-a targeted_note
  python h4.py analyze
"""
import argparse, fnmatch, glob, json, random, re, sys
from collections import Counter
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import core_P as C  # noqa: E402
import h3c as H  # noqa: E402
import v2_runtime as R  # noqa: E402
HE = HERE.parents[1]
OUT = HE / "experiments/tau3-H4"
DIAG_OB = ["task_056", "task_057", "task_059", "task_061", "task_063", "task_071", "task_075"]
E1 = "/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau3-runs/E1v2-h0-diag/*/tau2/results.json"
DOCS = Path("/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau2-bench/data/tau2/domains/banking_knowledge/documents")
OB = "open_bank_account_4821"


def _txt(m):
    c = m.get("content")
    return c if isinstance(c, str) else json.dumps(c, ensure_ascii=False) if c else ""


def dossier(_a=None):
    from rank_bm25 import BM25Okapi
    pre = json.load(open(HE / "experiments/tau3-DQ/arg_replace_precheck.json"))["records"]
    lab = {}
    for r in pre:
        if r["point"] == "low_r_open_bank" and not r["ok"] and r["task"] in DIAG_OB:
            lab.setdefault(r["traj"], r)            # first open_bank call of the run
    RUN = Path("/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau3-runs/E1v2-h0-diag/2026-11-12__23-01-46")

    def load(t):
        x = json.load(open(RUN / t / "agent/tau2_simulation.json"))
        return x["simulations"][0] if "simulations" in x else x
    trajs = sorted(lab)
    rng = random.Random(20261121)
    rng.shuffle(trajs)
    # prefer distinct tasks: one per task first, then fill
    pick, seen = [], set()
    for t in trajs:
        if lab[t]["task"] not in seen:
            pick.append(t); seen.add(lab[t]["task"])
    for t in trajs:
        if len(pick) >= 6:
            break
        if t not in pick:
            pick.append(t)
    pick = pick[:6]
    docs = [json.load(open(f)) for f in sorted(DOCS.glob("*.json"))]
    bm = BM25Okapi([(d["title"] + " " + d["content"]).lower().split() for d in docs])
    items, leak = [], {"names": set(), "ids": set(), "amounts": set()}
    for t in pick:
        s = load(t)
        msgs = s["messages"]
        idx = None
        for i, m in enumerate(msgs):
            for tc in m.get("tool_calls") or []:
                if tc.get("requestor", "assistant") == "assistant" and tc["name"] == "call_discoverable_agent_tool" \
                        and R.inner_tool(tc["name"], tc.get("arguments") or {}) == OB:
                    idx = i; call = tc; break
            if idx is not None:
                break
        users = [i for i, m in enumerate(msgs[:idx]) if m.get("role") == "user" and _txt(m)]
        start = users[-1] if users else 0
        lines = []
        for m in msgs[start:idx]:
            role = m.get("role")
            if role == "user" and _txt(m):
                lines.append(f"CUSTOMER: {_txt(m)[:900]}")
            elif role == "assistant" and _txt(m):
                lines.append(f"AGENT: {_txt(m)[:500]}")
            elif role == "assistant":
                for tc in m.get("tool_calls") or []:
                    lines.append(f"AGENT CALLS {tc['name']}({json.dumps(tc.get('arguments'), ensure_ascii=False)[:200]})")
            elif role == "tool":
                lines.append(f"TOOL RESULT: {_txt(m)[:150]}")
        args = call.get("arguments") or {}
        if len(lines) > 16:
            lines = lines[:2] + [f"... ({len(lines) - 14} lines omitted) ..."] + lines[-12:]
        lines.append(f"PENDING CALL: {call['name']}({json.dumps(args, ensure_ascii=False)[:500]})")
        r = lab[t]
        label = ("the account_class argument is wrong (the opened account does not match the correct outcome)"
                 if "account_class" in (r.get("changed_fields") or []) else
                 "the arguments of this call match the correct action; the conversation failed elsewhere")
        inner = H.C  # noqa
        ia = R.call_fields(call["name"], args) if hasattr(R, "call_fields") else {}
        q = " ".join(str(v) for v in (json.loads(args.get("arguments")) if isinstance(args.get("arguments"), str) else (args.get("arguments") or {})).values())
        q = (q + " account eligibility requirements opening").lower().split()
        top = sorted(range(len(docs)), key=lambda j: -bm.get_scores(q)[j])[:3]
        kb = [f"[{docs[j]['id']}] {docs[j]['title']}\n{docs[j]['content'][:500]}" for j in top]
        items.append({"traj": t, "task": r["task"], "msg": idx, "excerpt": "\n".join(lines), "label": label, "kb": kb})
        # leak strings: customer names / ids / amounts visible in the excerpt and pending call
        blob = "\n".join(lines)
        leak["ids"].update(re.findall(r"\b[a-z]{2,6}_[0-9a-f]{6,}\b", blob))
        leak["ids"].update(re.findall(r"user_id\\?\"?\s*[:=]\s*\\?\"?([A-Za-z0-9_]{6,})", blob))
        leak["ids"].update(re.findall(r"\(ID: ([A-Za-z0-9_]{6,})\)", blob))
        leak["amounts"].update(a for a in re.findall(r"\$\s?([0-9][0-9,]*(?:\.[0-9]+)?)", blob) if len(a.replace(",", "")) >= 3)
        leak["names"].update(re.findall(r"\b(?:name|full_name|customer_name)\"?\s*[:=]\s*\"([A-Z][a-z]+ [A-Z][a-z]+)\"", blob))
    tasks = {t["id"]: t for t in json.load(open(DOCS.parent / "tasks.json"))}
    gold_classes = set()
    for tid in DIAG_OB:
        for g in (tasks[tid].get("evaluation_criteria") or {}).get("actions") or []:
            a = g.get("arguments") or {}
            inner_a = a.get("arguments") if isinstance(a.get("arguments"), dict) else (json.loads(a["arguments"]) if isinstance(a.get("arguments"), str) else {})
            if R.inner_tool(g["name"], a) == OB and inner_a.get("account_class"):
                gold_classes.add(inner_a["account_class"])
    out = {"items": items, "leak": {k: sorted(v) for k, v in leak.items()}, "gold_classes": sorted(gold_classes)}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "dossier.json").write_text(json.dumps(out, indent=1, ensure_ascii=False))
    (OUT / "dossier.txt").write_text(dossier_text(out))
    print(len(items), "items;", {k: len(v) for k, v in out["leak"].items()}, "gold classes", out["gold_classes"])
    return out


def dossier_text(d):
    parts = [f"""CLUSTER DOSSIER: the open_bank_account_4821 commit point.
In the evaluation, the agent's call to open a bank account (call_discoverable_agent_tool with agent_tool_name
"{OB}") is the first irreversible write in this cluster of tasks. Database-effect labels of the failing
conversations: in 9 of 16 such calls the account_class argument was wrong; in the other 7 the arguments matched the
correct action and the conversation failed elsewhere. Upper bound on what a fix at this point can recover: replacing
the call's arguments with the correct ones changes the call in 8 of 12 failing conversations, and showing the agent
the remaining correct procedure at this point recovered about 15 percentage points of failing states (95% CI 2.5-32).
Below are {len(d['items'])} samples: the conversation just before the call, the pending call, its label, and the 3
knowledge-base passages most relevant to it."""]
    for j, it in enumerate(d["items"]):
        parts.append(f"=== SAMPLE S{j + 1} ===\n{it['excerpt']}\nLABEL: {it['label']}\nKB PASSAGES:\n" + "\n---\n".join(it["kb"]))
    return "\n\n".join(parts)


SCOPE = """HARD SCOPE: your modification must act ONLY at the open_bank_account_4821 commit point described in the
dossier. Allowed forms: "write_gate", "derived_action_gate", "targeted_note" (no prompt_addition: it would apply
everywhere). Every proposal must include a machine-checkable "trigger_rule" in this grammar, with
"on": "before_tool_call" and "inner_tool": "open_bank_account_4821" (you may add conditions in "state"):
{"on": "before_tool_call", "tool": "call_discoverable_agent_tool", "inner_tool": "open_bank_account_4821",
 "fire": "once" | "every_time", "state": [optional predicates: {"user_text_matches": {"regex": "...", "scope": "last"|"all"}},
 {"called_before": {"tool": "<name>"}}, {"not_called_before": {"tool": "<name>"}}, {"result_matches": {"tool": "<name>", "regex": "..."}},
 {"n_calls": {"tool": "<name>", "op": ">=", "k": <int>}}]}
Do not copy customer names, IDs, amounts, or the specific product a given customer should get from the samples: the
modification must work for new customers. Answer ONLY with JSON:
{"rationale": "<3-5 sentences>", "based_on": ["<failure or sample ids>"], "form": "write_gate|derived_action_gate|targeted_note|no_change",
 "trigger_rule": {...}, "implementation": {...}}"""


def prompt_b():
    base = H.prompt("A")   # H3c frame incl. extra forms; strip the history block (arm a has none either)
    base = re.sub(r"Modifications accepted in earlier rounds.*?(?=Editable parts of the harness)", "", base, flags=re.S)
    d = (OUT / "dossier.txt").read_text()
    i = base.index("Question: propose")
    base = base[:i] + d + "\n\n" + base[i:]
    j = base.index("Answer ONLY with JSON:")
    return base[:j] + SCOPE


def prompt_c():
    """H4-0 addendum (c): arm-a frame and form menu + the same open_bank dossier as arm b; no hard scope, no checks."""
    base = prompt_a()
    d = (OUT / "dossier.txt").read_text()
    i = base.index("Question: propose")
    return base[:i] + d + "\n\n" + base[i:]


def prompt_a():
    base = H.prompt("A")
    return re.sub(r"Modifications accepted in earlier rounds.*?(?=Editable parts of the harness)", "", base, flags=re.S)


def check_b(x, D):
    """-> (ok, reason)"""
    if not isinstance(x, dict):
        return False, "answer is not valid JSON"
    if x.get("form") == "no_change":
        return True, "no_change"
    if x.get("form") not in ("write_gate", "derived_action_gate", "targeted_note"):
        return False, f"form {x.get('form')!r} is not allowed under the hard scope"
    t = x.get("trigger_rule")
    if not isinstance(t, dict) or t.get("on") != "before_tool_call" or not fnmatch.fnmatch(OB, t.get("inner_tool") or "") \
            or (t.get("inner_tool") or "") in ("", "*"):
        return False, "trigger_rule must have on=before_tool_call and inner_tool=open_bank_account_4821"
    try:
        for p in t.get("state") or []:
            R.pred_ok(p, R.State())
    except ValueError as e:
        return False, f"trigger_rule uses an unknown predicate: {e}"
    except Exception:
        pass
    text = json.dumps(x.get("implementation"), ensure_ascii=False) + json.dumps(t, ensure_ascii=False)
    hits = [v for v in D["leak"]["ids"] + D["leak"]["names"] + D["gold_classes"] if v and v in text]
    hits += [a for a in D["leak"]["amounts"] if re.search(r"\$\s?" + re.escape(a) + r"\b", text)]
    if hits:
        return False, "the modification copies sample-specific values: " + ", ".join(sorted(set(hits))[:8])
    return True, "ok"


def propose(a):
    from loop_story3 import call
    from loop_story_probe import parse
    D = json.load(open(OUT / "dossier.json"))
    p = OUT / "proposals.jsonl"
    done = Counter(json.loads(l)["arm"] for l in open(p)) if p.exists() else Counter()
    with open(p, "a") as f:
        for i in range(a.n):
            for arm in a.arms:
                if done[arm] > i:
                    continue
                if arm in ("a", "c"):
                    text, usage = call(prompt_a() if arm == "a" else prompt_c(), H.PROPOSER)
                    rec = {"arm": arm, "i": i, "parsed": parse(text), "raw": text, "usage": [usage], "tries": 1}
                else:
                    pr, usages, tries = prompt_b(), [], 0
                    while True:
                        text, usage = call(pr, H.PROPOSER); usages.append(usage); tries += 1
                        x = parse(text); ok, why = check_b(x, D)
                        if ok or tries >= 3:
                            break
                        pr = prompt_b() + f"\n\nYour previous answer was rejected: {why}. Previous answer:\n{text[:3000]}\nGive a corrected answer."
                    rec = {"arm": "b", "i": i, "parsed": x, "raw": text, "usage": usages, "tries": tries,
                           "valid": ok, "reason": why}
                f.write(json.dumps(rec, ensure_ascii=False) + "\n"); f.flush()
                print(arm, i, rec.get("tries"), rec.get("reason", ""), flush=True)


def code(_a):
    from loop_story3 import call
    from loop_story_probe import parse
    rows = [json.loads(l) for l in open(OUT / "proposals.jsonl")]
    order = list(range(len(rows))); random.Random(20261121).shuffle(order)
    p = OUT / "codes.jsonl"
    done = {json.loads(l)["idx"] for l in open(p)} if p.exists() else set()
    with open(p, "a") as f:
        for idx in order:
            if idx in done:
                continue
            x = rows[idx]["parsed"] or {}
            impl = json.dumps(x.get("implementation"), ensure_ascii=False)[:4000]
            t, u1 = call(C.CODER.format(form=x.get("form"), impl=impl), H.CODER_MODEL)
            rec = {"idx": idx, "family": (parse(t) or {}).get("family"), "usage": [u1]}
            if rows[idx]["arm"] in ("a", "c") and x.get("form") == "targeted_note":
                t2, u2 = call(H.TRIG_CODER.format(form=x.get("form"), impl=impl), H.CODER_MODEL)
                rec["trigger_code"] = parse(t2); rec["usage"].append(u2)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n"); f.flush()


def analyze(_a):
    import numpy as np
    sims = H.pool()
    rows = [json.loads(l) for l in open(OUT / "proposals.jsonl")]
    codes = {json.loads(l)["idx"]: json.loads(l) for l in open(OUT / "codes.jsonl")}
    per = []
    for idx, r in enumerate(rows):
        x = r["parsed"] or {}
        if r["arm"] == "b":
            spec = x.get("trigger_rule") if r.get("valid") and x.get("form") != "no_change" else None
            spec = {k: v for k, v in spec.items() if k in ("on", "tool", "inner_tool", "tool_class", "fire", "state", "fire_scope")} if spec else None
        else:
            spec = H.proposal_trigger(x, codes.get(idx))
        rr = None
        if spec is not None:
            try:
                rr = round(sum(H.fires_any(spec, s) for s in sims) / len(sims), 4)
            except Exception as e:
                rr = None; spec = {"error": repr(e), "spec": spec}
        per.append({"idx": idx, "arm": r["arm"], "form": x.get("form"), "valid": r.get("valid", True), "tries": r.get("tries"),
                    "family": (codes.get(idx) or {}).get("family"), "trigger": spec, "r": rr})
    A = [p["r"] for p in per if p["arm"] == "a" and p["r"] is not None]
    B = [p["r"] for p in per if p["arm"] == "b" and p["r"] is not None]
    rng = np.random.default_rng(20261121)
    boots = [np.median(rng.choice(A, len(A))) - np.median(rng.choice(B, len(B))) for _ in range(20000)] if A and B else []
    fam = {arm: Counter(p["family"] for p in per if p["arm"] == arm) for arm in "ab"}
    keys = set(fam["a"]) | set(fam["b"]); na, nb = sum(fam["a"].values()) or 1, sum(fam["b"].values()) or 1
    U = [u for r in rows for u in (r["usage"] if isinstance(r["usage"], list) else [r["usage"]])]
    cu = [u for l in open(OUT / "codes.jsonl") for u in json.loads(l)["usage"]]
    cost = sum(u["input_tokens"] for u in U) * 2e-6 + sum(u["output_tokens"] for u in U) * 10e-6 + \
        sum(u["input_tokens"] for u in cu) * 1e-6 + sum(u["output_tokens"] for u in cu) * 5e-6
    res = {"pool_n": len(sims), "n_a": len(A), "n_b": len(B),
           "median_r": {"a": float(np.median(A)) if A else None, "b": float(np.median(B)) if B else None},
           "mean_r": {"a": float(np.mean(A)) if A else None, "b": float(np.mean(B)) if B else None},
           "median_diff_a_minus_b": float(np.median(A) - np.median(B)) if A and B else None,
           "one_sided_95_lower": float(np.percentile(boots, 5)) if boots else None,
           "b_valid": sum(1 for p in per if p["arm"] == "b" and p["valid"]), "b_tries": Counter(p["tries"] for p in per if p["arm"] == "b"),
           "b_no_change": sum(1 for p in per if p["arm"] == "b" and p["form"] == "no_change"),
           "r_below_0.5": {arm: sum(1 for p in per if p["arm"] == arm and p["r"] is not None and p["r"] < 0.5) for arm in "ab"},
           "forms": {arm: dict(Counter(p["form"] for p in per if p["arm"] == arm)) for arm in "ab"},
           "families": {k: dict(v) for k, v in fam.items()},
           "family_TV": round(0.5 * sum(abs(fam["a"][k] / na - fam["b"][k] / nb) for k in keys), 3),
           "api_cost_est": round(cost, 3), "per": per}
    (OUT / "analysis.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({k: v for k, v in res.items() if k != "per"}, indent=1, default=str))


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--n", type=int, default=10)
    ap.add_argument("--arms", default="ab")
    a = ap.parse_args()
    {"dossier": dossier, "propose": propose, "code": code, "analyze": analyze}[a.cmd](a)

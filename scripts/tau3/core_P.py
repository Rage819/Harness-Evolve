"""Core-hypothesis experiment stage 1 (docs/tau3_core1_prereg.md): proposer arms U (debugger attributions only)
vs T (attributions + upstream S and D test results), blind coding, and the C1-C4 analysis.
  python core_P.py tests            # tau2 runs of the forced A/B branches -> experiments/tau3-core/tests.json
  python core_P.py propose [--n 12] # Sonnet 5.5, both arms interleaved -> proposals.jsonl   (needs .env)
  python core_P.py code             # Haiku 5.5 blind coding -> codes.jsonl                    (needs .env)
  python core_P.py analyze          # -> analysis.json"""
import argparse
import glob
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import forkfix as FF  # noqa: E402
HE = HERE.parents[1]
OUT = HE / "experiments/tau3-core"
RUNS = Path("/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau3-runs")
PROPOSER = "claude-sonnet-5-5"
CODER_MODEL = "claude-haiku-5-5"

SCENE = """The agent under improvement is a bank customer-service agent (tau2-bench banking_knowledge): it talks to a
simulated customer, searches a policy knowledge base, reads account data, and performs write actions (opening/closing
accounts, filing disputes, applying credits, transferring to a human). Writes are irreversible."""

FRAME = """You are the harness proposer in an automated harness-evolution loop.
{scene}

The current harness was evaluated; below are the debugger's analyses of {n} failed conversations from that evaluation.
{tests_intro}
{failures}

Editable parts of the harness (you may change any of them, add new ones, or remove existing ones): the system prompt;
tool descriptions; tool wrappers / middleware; skill documents; additional model calls; the conversation flow.
Constraints: the executor model cannot be changed and no stronger model is available; any extra model call uses the
same executor model. The benchmark's answer key is not available at deployment.

Question: propose the single harness modification most likely to improve the agent's success rate (or no change, if
you judge that no modification is warranted). Then give an implementation in ONE of these executable forms:
- "prompt_addition": {{"text": "<text added to the agent's system prompt / skill doc / tool description>"}}
- "write_gate": {{"message": "<text returned instead of executing the first call of each write tool; resending the
  same call executes it>"}}
- "derived_action_gate": {{"derivation_prompt": "<instruction for a separate call of the same model, given the full
  conversation, to output the write the policy requires now>", "n_samples": 1-5 (majority vote),
  "message": "<text shown to the agent with the derived action, use {{derived}} as placeholder>"}}
- "no_change": {{}}
- "not_implementable": {{}} (if your edit cannot be expressed in these forms)

Answer ONLY with JSON:
{{"rationale": "<3-5 sentences>", "based_on": ["<ids of the failures this modification addresses, e.g. F03>"],
  "form": "prompt_addition|write_gate|derived_action_gate|no_change|not_implementable", "implementation": {{...}}}}"""

TESTS_INTRO = """For each failure, two upstream tests were also run:
- RERUN: the same task rerun from the start with the current harness, unchanged (how often it then succeeds).
- FORCED A/B: the conversation was restored to the step the debugger blamed; the agent's original action (A) and the
  debugger's proposed alternative (B) were each forced there, and the conversation continued to the end 5 times each.
  Verdict: "holds" if B succeeded at least 2 more times out of 5 than A; "does not hold" if B did not succeed more
  often than A; otherwise "uncertain"."""

CODER = """You are coding a proposed modification to an AI agent's harness (a bank customer-service agent). Read the
edit and classify it. Do not guess the author or condition.

FORM: {form}
IMPLEMENTATION: {impl}

Codes:
"family", one of:
  "review_gate" (the agent is stopped or prompted to re-check / verify / justify its own action before it executes),
  "derived_action" (a separate model call derives the action the policy implies and shows or compares it to the agent),
  "specific_rule" (a rule for a particular situation, product, tool or policy case),
  "general_guidance" (general advice: be careful, follow policy, ask clarifying questions, verify information),
  "no_change", "other".
Answer ONLY with JSON: {{"family": "..."}}"""


def load_meta():
    return {m["traj"]: m for m in json.load(open(HE / "experiments/tau3-recover/meta.json"))}


def attributions():
    rows = []
    for l in open(OUT / "D_attr.jsonl"):
        r = json.loads(l)
        r["traj"] = Path(r["path"]).parents[1].name
        rows.append(r)
    return rows


def tests(_a=None):
    prefix = getattr(_a, "ab_run", "core1AB")
    out_name = getattr(_a, "tests", "tests.json")
    meta = load_meta()
    fresh = json.load(open(HE / "experiments/tau3-recover/analysis_freshstart.json"))["per_traj"]
    res = defaultdict(lambda: {"A": [], "B": []})
    seen = set()
    for side in "AB":
        for p in glob.glob(str(RUNS / f"{prefix}-{side}/*/tau2/results.json")):
            for s in json.load(open(p))["simulations"]:
                if s["task_id"] in seen:
                    continue
                seen.add(s["task_id"])
                FF.apply(s, f"{prefix}-{side}")  # corrected branch scoring (fork_rescore.py)
                traj = s["task_id"].rsplit("__", 2)[0]
                res[traj][side].append(float((s.get("reward_info") or {}).get("reward") or 0) >= 1.0)
    out = {}
    for r in attributions():
        t = r["traj"]
        a, b = res[t]["A"], res[t]["B"]
        if meta[t]["kind"] == "luck":
            v = fresh[t]["V"]["start"]
            rerun = [round(v * 3), 3]
        else:
            rerun = [0, 3]  # E1v2: the other 3 runs of a robust failure all failed
        if len(a) < 3 or len(b) < 3:
            verdict = "untestable"
        else:
            d = sum(b) / len(b) - sum(a) / len(a)
            verdict = "holds" if d >= 0.4 - 1e-9 else ("does not hold" if d <= 1e-9 else "uncertain")
        out[t] = {"kind": meta[t]["kind"], "rerun": rerun, "A": [sum(a), len(a)], "B": [sum(b), len(b)],
                  "verdict": verdict}
    (OUT / out_name).write_text(json.dumps(out, indent=1))
    c = Counter((v["kind"], v["verdict"]) for v in out.values())
    print(json.dumps({" / ".join(k): n for k, n in sorted(c.items())}, indent=1))
    return out


def failure_block(arm, T):
    lines = []
    for j, r in enumerate(attributions()):
        if arm == "F" and T[r["traj"]]["verdict"] != "holds":
            continue  # F (filter arm, addendum 3): only tested-and-held attributions reach the proposer
        d = r["parsed"]
        should = json.dumps(d["should"], ensure_ascii=False)
        s = (f"[F{j + 1:02d}] task {r['task']}\n  root cause: {d.get('root_cause')}\n  blamed step: what the agent did: "
             f"{d.get('did')}\n  should have done: {should[:600]}\n  why: {d.get('why_should')}\n"
             f"  debugger confidence: {d.get('confidence')}")
        if arm in ("T", "F"):
            t = T[r["traj"]]
            s += (f"\n  RERUN from start: {t['rerun'][0]}/{t['rerun'][1]} succeeded\n  FORCED A/B at the blamed step: "
                  f"original action {t['A'][0]}/{t['A'][1]} succeeded, debugger's alternative {t['B'][0]}/{t['B'][1]}"
                  f" succeeded -> {t['verdict']}")
        lines.append(s)
    return "\n\n".join(lines)


def prompt(arm, T):
    n = sum(1 for r in attributions() if arm != "F" or T[r["traj"]]["verdict"] == "holds")
    intro = TESTS_INTRO if arm in ("T", "F") else ""
    if arm == "F":
        intro += "\nOnly the failures whose FORCED A/B verdict was \"holds\" are shown; the others were removed."
    return FRAME.format(scene=SCENE, n=n, tests_intro=intro, failures=failure_block(arm, T))


def propose(a):
    from loop_story3 import call
    from loop_story_probe import parse
    T = json.load(open(OUT / getattr(a, "tests", "tests.json")))
    p = OUT / "proposals.jsonl"
    done = Counter(json.loads(l)["arm"] for l in open(p)) if p.exists() else Counter()
    with open(p, "a") as f:
        for i in range(a.n):
            for arm in getattr(a, "arms", "UT"):  # interleaved, same time window
                if done[arm] > i:
                    continue
                text, usage = call(prompt(arm, T), PROPOSER)
                f.write(json.dumps({"arm": arm, "i": i, "model": PROPOSER, "parsed": parse(text), "raw": text,
                                    "usage": usage}, ensure_ascii=False) + "\n")
                f.flush()
                print(arm, i, "ok", flush=True)


def code(_a):
    from loop_story3 import call
    from loop_story_probe import parse
    rows = [json.loads(l) for l in open(OUT / "proposals.jsonl")]
    order = list(range(len(rows)))
    random.Random(20261119).shuffle(order)  # blind: arms mixed, rationale withheld
    p = OUT / "codes.jsonl"
    done = {json.loads(l)["idx"] for l in open(p)} if p.exists() else set()
    with open(p, "a") as f:
        for idx in order:
            if idx in done:
                continue
            x = rows[idx]["parsed"] or {}
            text, usage = call(CODER.format(form=x.get("form"), impl=json.dumps(x.get("implementation"),
                                                                                  ensure_ascii=False)[:4000]),
                               CODER_MODEL)
            f.write(json.dumps({"idx": idx, "parsed": parse(text), "usage": usage}) + "\n")
            f.flush()


def analyze(_a):
    import numpy as np
    T = json.load(open(OUT / "tests.json"))
    ids = {f"F{j + 1:02d}": r["traj"] for j, r in enumerate(attributions())}
    rows = [json.loads(l) for l in open(OUT / "proposals.jsonl")]
    codes = {json.loads(l)["idx"]: (json.loads(l)["parsed"] or {}).get("family") for l in open(OUT / "codes.jsonl")}
    P = []
    for i, r in enumerate(rows):
        x = r["parsed"] or {}
        based = [ids[b] for b in (x.get("based_on") or []) if b in ids]
        P.append({"arm": r["arm"], "form": x.get("form"), "family": codes.get(i), "based": based,
                  "holds": [T[t]["verdict"] == "holds" for t in based],
                  "luck": [T[t]["kind"] == "luck" for t in based]})
    rng = np.random.default_rng(0)

    def share(ps, key):  # pooled share over all cited failures of the arm's proposals
        num = sum(sum(p[key]) for p in ps)
        den = sum(len(p[key]) for p in ps)
        return num / den if den else float("nan")

    def frac(ps, fam):
        return float(np.mean([p["family"] == fam for p in ps])) if ps else float("nan")

    def contrast(fn):
        U = [p for p in P if p["arm"] == "U"]
        Tt = [p for p in P if p["arm"] == "T"]
        pt = fn(Tt) - fn(U)
        bs = []
        for _ in range(5000):
            u = [U[k] for k in rng.integers(0, len(U), len(U))]
            t = [Tt[k] for k in rng.integers(0, len(Tt), len(Tt))]
            bs.append(fn(t) - fn(u))
        return {"U": round(fn(U), 3), "T": round(fn(Tt), 3), "T_minus_U": round(pt, 3),
                "ci": [round(float(np.nanpercentile(bs, 2.5)), 3), round(float(np.nanpercentile(bs, 97.5)), 3)]}

    fams = sorted({p["family"] for p in P if p["family"]})
    dist = {arm: Counter(p["family"] for p in P if p["arm"] == arm) for arm in ("U", "T")}
    nU, nT = sum(dist["U"].values()), sum(dist["T"].values())
    tv = 0.5 * sum(abs(dist["U"][f] / nU - dist["T"][f] / nT) for f in fams) if nU and nT else None
    n_holds = sum(v["verdict"] == "holds" for v in T.values())
    res = {
        "n_proposals": {"U": nU, "T": nT}, "n_attr_holds": n_holds,
        "verdicts": dict(Counter((v["kind"] + ":" + v["verdict"]) for v in T.values())),
        "C1_share_cited_holds": contrast(lambda ps: share(ps, "holds")) if n_holds >= 3 else "untestable (<3 holds)",
        "C2_derived_action": contrast(lambda ps: frac(ps, "derived_action")),
        "C3_share_cited_luck": contrast(lambda ps: share(ps, "luck")),
        "C4_family_dist": {a: dict(d) for a, d in dist.items()}, "C4_TV": round(tv, 3) if tv is not None else None,
        "no_change": contrast(lambda ps: frac(ps, "no_change")),
        "forms": {a: dict(Counter(p["form"] for p in P if p["arm"] == a)) for a in ("U", "T")},
        "n_cited_mean": {a: round(float(np.mean([len(p["based"]) for p in P if p["arm"] == a])), 2) for a in ("U", "T")},
    }
    (OUT / "analysis.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["tests", "propose", "code", "analyze"])
    ap.add_argument("--n", type=int, default=12)
    ap.add_argument("--arms", default="UT", help="arms to propose for (F = filter arm, addendum 3)")
    ap.add_argument("--tests", default="tests.json", help="D-test verdict file in experiments/tau3-core")
    ap.add_argument("--ab-run", dest="ab_run", default="core1AB", help="run-name prefix of the forced A/B runs")
    a = ap.parse_args()
    {"tests": tests, "propose": propose, "code": code, "analyze": analyze}[a.cmd](a)

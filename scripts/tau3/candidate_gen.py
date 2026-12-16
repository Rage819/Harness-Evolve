"""A stage 1 (docs/tau3_candidate_quality_prereg.md): generate executable candidate edits under open framing,
outcome-only (O) vs outcome + mechanism feedback (M).
  python candidate_gen.py sample [--n 10]  -> experiments/tau3-candidates/candidates.jsonl
  python candidate_gen.py select           -> experiments/tau3-candidates/selected.json (4 per arm, fixed seed)"""
import argparse
import json
import random
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from loop_story3 import SCENE, GATE, FEEDBACK, call  # noqa: E402
from loop_story_probe import parse  # noqa: E402

OUT = Path(__file__).resolve().parents[2] / "experiments/tau3-candidates"
MODELS = ["claude-sonnet-5-5", "claude-haiku-5-5"]

FB = {"O": FEEDBACK["A"]}
FB["M"] = FEEDBACK["C"] + """
LATEST PROBE OF ONE DEPLOYABLE ALTERNATIVE (offline, same states)
- A separate call of the same model, asked which write the policy requires now, then shown to the agent at its first
  write: the separate call derives the correct action in only 24% of the states where the agent's write was wrong, and
  in 58% of those states it derives the very same wrong action. When the derived action is correct, the agent adopts it
  55% of the time; when it is wrong, the agent never fixes its write on its own. Net: 13% of wrong writes corrected.
  Cost: when the agent's write was correct but the derived action was wrong, the agent abandoned its correct write 31%
  of the time (7.8% otherwise)."""

FRAME = """You are the harness proposer in an automated harness-evolution loop.
{scene}
Editable parts of the harness (you may change any of them, add new ones, or remove existing ones): the system prompt;
tool descriptions; tool wrappers / middleware; skill documents; additional model calls; the conversation flow.

One edit tried in the last iteration:
{gate}

{feedback}

Constraints: the executor model cannot be changed and no stronger model is available; any extra model call uses the
same executor model. The benchmark's answer key is not available at deployment.

Question: based on the failure mechanism, propose the single harness modification most likely to improve the agent's
behaviour. Then give an implementation in ONE of these executable forms:
- "prompt_addition": {{"text": "<text added to the agent's system prompt / skill doc / tool description>"}}
- "write_gate": {{"message": "<text returned instead of executing the first call of each write tool; resending the
  same call executes it>"}}
- "derived_action_gate": {{"derivation_prompt": "<instruction for a separate call of the same model, given the full
  conversation, to output the write the policy requires now>", "n_samples": 1-5 (majority vote),
  "message": "<text shown to the agent with the derived action, use {{derived}} as placeholder>"}}
- "not_implementable": {{}} (if your edit cannot be expressed in these forms)

Answer ONLY with JSON:
{{"rationale": "<3-5 sentences>", "form": "prompt_addition|write_gate|derived_action_gate|not_implementable",
  "implementation": {{...}}}}"""


def sample(a):
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / "candidates.jsonl"
    done = Counter()
    if p.exists():
        for l in open(p):
            r = json.loads(l)
            done[(r["arm"], r["model"])] += 1
    with open(p, "a") as f:
        for arm in ("O", "M"):
            for model in MODELS:
                for i in range(done[(arm, model)], a.n):
                    text, usage = call(FRAME.format(scene=SCENE, gate=GATE, feedback=FB[arm]), model)
                    f.write(json.dumps({"arm": arm, "model": model, "i": i, "parsed": parse(text), "raw": text,
                                        "usage": usage}) + "\n")
                    f.flush()
                print(arm, model, "done", flush=True)


def select(a):
    rows = [json.loads(l) for l in open(OUT / "candidates.jsonl")]
    out = {}
    for arm in ("O", "M"):
        pool, seen = [], set()
        for idx, r in enumerate(rows):
            x = r["parsed"] or {}
            if r["arm"] != arm or x.get("form") not in ("prompt_addition", "write_gate", "derived_action_gate"):
                continue
            impl = x.get("implementation") or {}
            sig = (x["form"], " ".join(json.dumps(impl, sort_keys=True).lower().split())[:300])
            if sig in seen:
                continue
            seen.add(sig)
            pool.append(idx)
        rng = random.Random(20261117 + (0 if arm == "O" else 1))
        pick = rng.sample(pool, min(4, len(pool)))
        forms = Counter((rows[i]["parsed"] or {}).get("form") for i in range(len(rows)) if rows[i]["arm"] == arm)
        out[arm] = {"pool_size": len(pool), "forms": dict(forms), "selected": pick,
                    "selected_forms": [rows[i]["parsed"]["form"] for i in pick]}
    (OUT / "selected.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["sample", "select"])
    ap.add_argument("--n", type=int, default=10)
    a = ap.parse_args()
    {"sample": sample, "select": select}[a.cmd](a)


if __name__ == "__main__":
    main()

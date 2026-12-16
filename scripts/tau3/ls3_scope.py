"""L-story 3 re-analysis (scope / trigger rate r of the proposed next edit), for P3 (docs/tau3_H3c_prereg.md line).
Blind Haiku coding of each free-text next_edit_description into a v2 trigger rule (h3c.TRIG_CODER, arm/feedback hidden),
then offline replay on the H3c h0 pool (200 conversations).
  python ls3_scope.py code      -> experiments/tau3-loopstory/s3_scope_codes.jsonl   (needs .env)
  python ls3_scope.py analyze   -> experiments/tau3-loopstory/s3_scope.json"""
import json, random, sys
from collections import defaultdict
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import h3c as H  # noqa: E402
OUT = HERE.parents[1] / "experiments/tau3-loopstory"
EXTRA = """
Additional answer option: if the modification is not tied to any tool call or result (system prompt text, skill document
read on demand, general guidance), answer {"rule": {"on": "before_model"}, "dropped_condition": null} (fires every turn).
If it acts on writes in general, use "tool_class": "write". If it names specific tools, use "tool" / "inner_tool".
If the proposal is to remove the gate or make no change, answer {"rule": null, "dropped_condition": "no trigger"}."""


def code():
    from loop_story3 import call
    from loop_story_probe import parse
    rows = [json.loads(l) for l in open(OUT / "s3_samples.jsonl")]
    order = list(range(len(rows))); random.Random(20261120).shuffle(order)
    p = OUT / "s3_scope_codes.jsonl"
    done = {json.loads(l)["idx"] for l in open(p)} if p.exists() else set()
    with open(p, "a") as f:
        for idx in order:
            if idx in done:
                continue
            x = rows[idx]["parsed"] or {}
            desc = x.get("next_edit_description") or ""
            t, u = call(H.TRIG_CODER.format(form="free-text proposal", impl=desc[:3000]) + EXTRA, H.CODER_MODEL)
            f.write(json.dumps({"idx": idx, "code": parse(t), "usage": u}, ensure_ascii=False) + "\n"); f.flush()


def analyze():
    import numpy as np
    sims = H.pool()
    rows = [json.loads(l) for l in open(OUT / "s3_samples.jsonl")]
    codes = {json.loads(l)["idx"]: json.loads(l) for l in open(OUT / "s3_scope_codes.jsonl")}
    per, cells = [], defaultdict(list)
    for idx, r in enumerate(rows):
        c = (codes.get(idx) or {}).get("code") or {}
        rule = c.get("rule")
        rr = None
        if isinstance(rule, dict) and rule.get("on"):
            rule = {k: v for k, v in rule.items() if k in ("on", "tool", "inner_tool", "tool_class", "fire", "state")}
            if rule.get("on") == "before_model" and not rule.get("state"):
                rr = 1.0
            else:
                try:
                    rr = round(sum(H.fires(rule, s) for s in sims) / len(sims), 4)
                except Exception as e:
                    rule = {"error": repr(e), "rule": rule}
        per.append({"idx": idx, "model": r["model"], "fb": r["fb"], "frame": r["frame"], "r": rr, "rule": rule,
                    "dropped": c.get("dropped_condition")})
        if rr is not None:
            cells[(r["fb"], r["frame"])].append(rr)
            cells[(r["fb"], "all")].append(rr)
    summ = {f"{fb}|{fr}": {"n": len(v), "median_r": float(np.median(v)), "mean_r": round(float(np.mean(v)), 3),
                           "share_r<0.5": round(sum(x < 0.5 for x in v) / len(v), 3)}
            for (fb, fr), v in sorted(cells.items())}
    U = [json.loads(l)["usage"] for l in open(OUT / "s3_scope_codes.jsonl")]
    cost = sum(u["input_tokens"] for u in U) * 1e-6 + sum(u["output_tokens"] for u in U) * 5e-6
    res = {"pool_n": len(sims), "n_coded": len(codes), "n_with_r": sum(1 for p in per if p["r"] is not None),
           "cells": summ, "api_cost_est": round(cost, 3), "per": per}
    (OUT / "s3_scope.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps({k: v for k, v in res.items() if k != "per"}, indent=1))


if __name__ == "__main__":
    {"code": code, "analyze": analyze}[sys.argv[1]]()

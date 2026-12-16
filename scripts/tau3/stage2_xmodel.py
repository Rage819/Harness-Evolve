"""Cross-model offline check (docs/stage2_xmodel_prereg.md, frozen 11-21 19:15): the arm-3 clean review prompts, verbatim,
to claude-haiku-5-5. Login node, API only. Cap $1 (stop and ask if the extrapolation exceeds $2.5).
    .venv/bin/python scripts/tau3/stage2_xmodel.py run      -> experiments/tau3-S2/xmodel_raw.jsonl (resumable)
    .venv/bin/python scripts/tau3/stage2_xmodel.py analyze  -> experiments/tau3-S2/xmodel_analysis.json
"""
import json, random, re, sys
from collections import Counter, defaultdict
from pathlib import Path
import numpy as np
HE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HE / "scripts/tau3"))
import stage2_runtime as S2
import ob_error_taxonomy as O

E = HE / "experiments/tau3-S2"
RAW = E / "xmodel_raw.jsonl"
MODEL = "claude-haiku-5-5"
P_IN, P_OUT, HI = 0.10, 0.50, 5.0
CAP, ASK = 1.00, 2.50
SEL = json.load(open(HE / "experiments/tau3-DQ/stage2_states.json"))["selection"]
GROUP = {s: "wrong" for s in SEL["wrong"]} | {s: "right" for s in SEL["right_F"] + SEL["right_S"]}
CAT = {s: {"task_070": "A_promo", "task_071": "A_promo", "task_075": "B_fee", "task_062": "E_filter", "task_059": "C_combo",
           "task_067": "C_combo"}.get(s.split("__")[0]) for s in SEL["wrong"]}
CAT.update({"task_068__1132d7bd__ob": "D_naming", "task_068__f0d7a91f__ob": "D_naming",
            "task_068__70c04b53__ob": "C_combo", "task_068__204e7184__ob": "C_combo"})


def cost(u):
    prompt = u.input_tokens + (u.cache_creation_input_tokens or 0) + (u.cache_read_input_tokens or 0)
    m = HI if prompt > 100_000 else 1.0
    return m * (u.input_tokens * P_IN + (u.cache_creation_input_tokens or 0) * P_IN * 1.25
                + (u.cache_read_input_tokens or 0) * P_IN * 0.1 + u.output_tokens * P_OUT) / 1e6


def jobs():
    order = [(s, 2) for s in SEL["wrong"]] + [(s, 1) for s in SEL["right_F"] + SEL["right_S"]]
    return [(s, j) for s, k in order for j in range(k)]


def run():
    import anthropic
    cfg = json.load(open(E / "cfg_S2.json")); chk = json.load(open(E / "build_check.json"))
    pol = (E / "domain_policy.txt").read_text(); toks = json.load(open(E / "xmodel_token_counts.json"))
    done = {(r["state"], r["j"]) for r in map(json.loads, open(RAW))} if RAW.exists() else set()
    spent = sum(r["usd"] for r in map(json.loads, open(RAW))) if RAW.exists() else 0.0
    client = anthropic.Anthropic(); J = jobs(); n_done = len(done)
    for st, j in J:
        if (st, j) in done:
            continue
        est = (toks[st] * P_IN * (1.25 if j == 0 else 0.1) + 8000 * P_OUT) / 1e6
        if spent + est > CAP:
            print(f"STOP: cap ${CAP} would be exceeded (spent {spent:.3f})"); break
        if n_done >= 6 and spent / n_done * len(J) > ASK:
            print(f"STOP: extrapolated ${spent / n_done * len(J):.2f} > ${ASK}"); break
        prompt = S2.review_prompt(cfg, st, pol, chk[st]["a0_call"].get("account_type"))
        with client.messages.stream(model=MODEL, max_tokens=16000, thinking={"type": "adaptive"}, output_config={"effort": "high"},
                                    messages=[{"role": "user", "content": [{"type": "text", "text": prompt, "cache_control": {"type": "ephemeral"}}]}]) as s:
            r = s.get_final_message()
        c = cost(r.usage); spent += c; n_done += 1
        text = "\n".join(b.text for b in r.content if b.type == "text")
        think = "\n".join(getattr(b, "thinking", "") or "" for b in r.content if b.type == "thinking")
        rec = {"state": st, "j": j, "group": GROUP[st], "text": text, "thinking": think, "stop": r.stop_reason, "usd": round(c, 5),
               "usage": {"in": r.usage.input_tokens, "cw": r.usage.cache_creation_input_tokens, "cr": r.usage.cache_read_input_tokens, "out": r.usage.output_tokens}}
        with open(RAW, "a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(n_done, st, j, round(c, 4), round(spent, 3), flush=True)
    print("spent", round(spent, 4))


def parse(text):
    objs = []
    for m in re.finditer(r"\{[^{}]*\}", text or ""):
        try:
            o = json.loads(m.group(0))
            if isinstance(o, dict) and "account_class" in o:
                objs.append(o)
        except Exception:
            pass
    if not objs:
        return None
    o = objs[-1]
    if str(o.get("account_class", "")).strip() in ("", "...", "…") or str(o.get("account_type", "")).strip() in ("", "...", "…"):
        return None
    return o


def ok(o, task):
    return int(bool(o) and any(str(g.get("account_class")) == str(o.get("account_class")) and str(g.get("account_type")) == str(o.get("account_type"))
                               for g in O.ob_gold_args(task)))


def boot(by, nb=20000, seed=20261121):
    tasks = sorted(by); rng = random.Random(seed); B = []
    for _ in range(nb):
        xs = []
        for _ in tasks:
            it = by[tasks[rng.randrange(len(tasks))]]
            xs += [it[rng.randrange(len(it))] for _ in it]
        B.append(np.mean(xs))
    return {"pt_pp": round(100 * float(np.mean([v for t in tasks for v in by[t]])), 1),
            "ci95_pp": [round(100 * float(np.percentile(B, 2.5)), 1), round(100 * float(np.percentile(B, 97.5)), 1)], "n_states": sum(map(len, by.values())), "n_tasks": len(tasks)}


def analyze():
    chk = json.load(open(E / "build_check.json"))
    rows = []
    for r in map(json.loads, open(RAW)):
        st = r["state"]; task = st.split("__")[0]; o = parse(r["text"])
        a0 = chk[st]["a0_call"].get("account_class")
        rows.append({"state": st, "j": r["j"], "group": r["group"], "derived": o, "correct": ok(o, task), "no_conclusion": o is None,
                     "same_as_qwen_a0": int(bool(o) and o.get("account_class") == a0), "a0_class": a0, "usd": r["usd"], "stop": r["stop"]})
    per = defaultdict(lambda: defaultdict(list))
    for x in rows:
        per[x["state"]]["c"].append(x["correct"]); per[x["state"]]["s"].append(x["same_as_qwen_a0"])
    out = {"n_calls": len(rows), "usd": round(sum(x["usd"] for x in rows), 4), "no_conclusion": dict(Counter(x["group"] for x in rows if x["no_conclusion"])),
           "stop_reasons": dict(Counter(x["stop"] for x in rows))}
    for g, key in (("wrong", "c"), ("wrong", "s"), ("right", "c")):
        by = defaultdict(list)
        for st in per:
            if GROUP[st] == g:
                by[st.split("__")[0]].append(float(np.mean(per[st][key])))
        out[{("wrong", "c"): "fix_rate", ("wrong", "s"): "same_error_rate", ("right", "c"): "control_correct"}[(g, key)]] = boot(by)
    cc, fx, se = out["control_correct"], out["fix_rate"], out["same_error_rate"]
    if cc["pt_pp"] < 80:
        v = "不可判（对照组正确率 < 80%）"
    elif fx["ci95_pp"][0] > 30:
        v = "偏 E"
    elif fx["ci95_pp"][1] < 15 and se["pt_pp"] >= 50:
        v = "偏 B"
    else:
        v = "不可判"
    out["verdict"] = v
    out["by_category"] = {c: {"n_states": sum(CAT[s] == c for s in SEL["wrong"]),
                              "fix": round(float(np.mean([np.mean(per[s]["c"]) for s in SEL["wrong"] if CAT[s] == c])), 3),
                              "same_as_qwen": round(float(np.mean([np.mean(per[s]["s"]) for s in SEL["wrong"] if CAT[s] == c])), 3)}
                          for c in sorted(set(CAT.values()))}
    out["by_task_wrong"] = {t: {"fix": round(float(np.mean([np.mean(per[s]["c"]) for s in SEL["wrong"] if s.startswith(t)])), 3),
                                "same": round(float(np.mean([np.mean(per[s]["s"]) for s in SEL["wrong"] if s.startswith(t)])), 3)}
                            for t in sorted({s.split("__")[0] for s in SEL["wrong"]})}
    out["derived_classes_wrong"] = dict(Counter(f'{x["state"].split("__")[0]}: {(x["derived"] or {}).get("account_class")}' for x in rows if x["group"] == "wrong"))
    out["audit10"] = random.Random(20261121).sample(rows, 10)
    out["rows"] = rows
    json.dump(out, open(E / "xmodel_analysis.json", "w"), indent=1, ensure_ascii=False, default=str)
    print(json.dumps({k: v for k, v in out.items() if k not in ("rows", "audit10")}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    {"run": run, "analyze": analyze}[sys.argv[1]]()

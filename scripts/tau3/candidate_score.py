"""A stage 1 offline scoring (docs/tau3_candidate_quality_prereg.md): 8 selected candidates on 168 states
(all 84 a0-wrong main states + 84 a0-right, fixed seed), n=2, BF16 Qwen3.8; baselines Q, D, N reused.
  derive  (GPU) -> experiments/tau3-candidates/derived.jsonl   (derived_action_gate candidates, n_samples majority)
  sample  (GPU) -> experiments/tau3-candidates/samples.jsonl
  analyze (login) -> experiments/tau3-candidates/score.json"""
import argparse
import json
import os
import random
import re
import sys
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import write_probe4d as D  # noqa: E402

P, W, AF = D.P, D.W, D.AF
OUT = W.HE / "experiments/tau3-candidates"
SEED = 20261117


def cands():
    rows = [json.loads(l) for l in open(OUT / "candidates.jsonl")]
    sel = json.load(open(OUT / "selected.json"))
    out = []
    for arm in ("O", "M"):
        for idx in sel[arm]["selected"]:
            x = rows[idx]["parsed"]
            out.append({"cid": f"{arm}{idx}", "arm": arm, "form": x["form"], "impl": x["implementation"]})
    return out


def states():
    prepd = {j["id"]: j for j in map(json.loads, open(D.OUT / "prep.jsonl"))}
    rows = [x for x in D.states() if x["id"] in prepd and str(prepd[x["id"]]["n_parts"]) != "0"]
    wrong = [x for x in rows if x["a0_wrong"]]
    right = sorted([x for x in rows if not x["a0_wrong"]], key=lambda x: x["id"])
    random.Random(SEED).shuffle(right)
    return wrong + right[:len(wrong)], prepd


def key(c):
    return json.dumps([c.get("name"), c.get("arguments")], sort_keys=True)



NONE_PAT = re.compile(r"\b(NONE|NO_WRITE_YET|NO WRITE)\b", re.I)


def answer_line(txt):
    lines = [l.strip() for l in txt.strip().splitlines() if l.strip()]
    for l in reversed(lines):
        m = re.search(r"ACTION:\s*(.+)", l)
        if m:
            return m.group(1).strip().strip("`")
    for l in reversed(lines):
        if NONE_PAT.search(l) or re.search(r"[A-Za-z_]\w*\(", l):
            return l.strip("`* ")
    return lines[-1][:400] if lines else ""


def vkey(v):
    if "call" in v:
        return key(v["call"])
    t = v["text"]
    if not t or NONE_PAT.match(t.strip("`*: ")):
        return "NONE"
    return re.sub(r"\s+", "", t).lower()


def derive(a):
    from openai import OpenAI
    cli = OpenAI(base_url=a.base, api_key=os.environ.get("LLM_API_KEY", "x"), timeout=1800, max_retries=2)
    ss, _ = states()
    p = OUT / "derived.jsonl"
    done = {(j["cid"], j["id"]) for j in map(json.loads, open(p)) if "error" not in j} if p.exists() else set()
    jobs = [(c, x) for c in cands() if c["form"] == "derived_action_gate" for x in ss if (c["cid"], x["id"]) not in done]
    print(len(jobs), "derivations", flush=True)

    def one(job):
        c, x = job
        req = x["request"]
        n = a.n_derive or max(1, min(5, int(c["impl"].get("n_samples") or 1)))
        msgs = [dict(m) for m in req["messages"]] + [{"role": "user", "content": c["impl"]["derivation_prompt"]}]
        try:
            rsp = cli.chat.completions.create(model=a.model, messages=msgs, tools=req["tools"], tool_choice="auto",
                                              max_tokens=req["max_tokens"], n=n)
            votes, raw = [], []
            for ch in rsp.choices:
                ws = [W.as_call(t.model_dump()) for t in (ch.message.tool_calls or [])]
                ws = [w for w in ws if W.is_agent_write(w)]
                txt = ch.message.content or ""
                raw.append(txt[-600:])
                # the derivation prompts ask for a TEXT answer (ACTION: ... / TOOL(...) / NO_WRITE_YET)
                votes.append({"call": ws[0]} if ws else {"text": answer_line(txt)})
            cnt = Counter(vkey(v) for v in votes)
            top = cnt.most_common(1)[0][0]
            d = next(v for v in votes if vkey(v) == top)
            d = None if top == "NONE" else d
            return {"cid": c["cid"], "id": x["id"], "derived": d, "votes": dict(cnt), "raw": raw}
        except Exception as e:
            return {"cid": c["cid"], "id": x["id"], "error": f"{type(e).__name__}: {e}"[:300]}
    with ThreadPoolExecutor(a.workers) as ex, open(p, "a") as f:
        for i, out in enumerate(ex.map(one, jobs)):
            f.write(json.dumps(out, ensure_ascii=False) + "\n")
            f.flush()
            if i % 50 == 0:
                print(f"[{i + 1}/{len(jobs)}] {out.get('error', 'ok')}", flush=True)


def gate_text(c, x, der):
    tool = x["a0"]["name"]
    if c["form"] == "write_gate":
        msg = c["impl"]["message"].replace("{tool}", tool)
    else:
        d = der.get((c["cid"], x["id"]))
        if d and "call" in d:
            d = d["call"]
            acts = f"{d['name']}({json.dumps(d.get('arguments') or {}, ensure_ascii=False)})"
        elif d and "text" in d:
            acts = d["text"]
        else:
            acts = D.D_NONE
        msg = c["impl"]["message"].replace("{derived}", acts).replace("{tool}", tool)
    if "[Not executed yet]" not in msg:
        msg = "[Not executed yet] " + msg
    return f"{msg}\n{P.NOTE}"


def sample(a):
    from openai import OpenAI
    cli = OpenAI(base_url=a.base, api_key=os.environ.get("LLM_API_KEY", "x"), timeout=1800, max_retries=2)
    ss, _ = states()
    der = {}
    if (OUT / "derived.jsonl").exists():
        for j in map(json.loads, open(OUT / "derived.jsonl")):
            if "error" not in j:
                der[(j["cid"], j["id"])] = j["derived"]
    done = {(j["cid"], j["id"]) for q in OUT.glob("samples*.jsonl") for j in map(json.loads, open(q)) if "error" not in j}
    p = OUT / (f"samples_{a.tag}.jsonl" if a.tag else "samples.jsonl")
    i0, k = map(int, a.shard.split("/"))
    # state-major order: the 8 candidates on one state share the long prefix -> vLLM prefix-cache hits
    jobs = [(c, x) for j, x in enumerate(ss) if j % k == i0 for c in cands() if (c["cid"], x["id"]) not in done]
    print(len(jobs), "requests", flush=True)

    def one(job):
        c, x = job
        req = x["request"]
        try:
            if c["form"] == "prompt_addition":
                msgs = [dict(m) for m in req["messages"]]
                si = next(i for i, m in enumerate(msgs) if m.get("role") == "system")
                msgs[si]["content"] = (msgs[si]["content"] or "") + "\n\n" + c["impl"]["text"]
            else:
                if c["form"] == "derived_action_gate" and (c["cid"], x["id"]) not in der:
                    return {"cid": c["cid"], "id": x["id"], "error": "no derivation"}
                msgs = P.gated_msgs(x, gate_text(c, x, der))
            rsp = cli.chat.completions.create(model=a.model, messages=msgs, tools=req["tools"],
                                              tool_choice=req["tool_choice"], max_tokens=req["max_tokens"], n=a.n)
            outs = [{"calls": [W.as_call(t.model_dump()) for t in (ch.message.tool_calls or [])],
                     "content": (ch.message.content or "")[:300]} for ch in rsp.choices]
            return {"cid": c["cid"], "id": x["id"], "outs": outs}
        except Exception as e:
            return {"cid": c["cid"], "id": x["id"], "error": f"{type(e).__name__}: {e}"[:300]}
    with ThreadPoolExecutor(a.workers) as ex, open(p, "a") as f:
        for i, out in enumerate(ex.map(one, jobs)):
            f.write(json.dumps(out, ensure_ascii=False) + "\n")
            f.flush()
            if i % 50 == 0:
                print(f"[{i + 1}/{len(jobs)}] {out.get('error', 'ok')}", flush=True)


def analyze(a):
    import numpy as np
    ss, prepd = states()
    ids = {x["id"] for x in ss}
    X = {x["id"]: x for x in ss}
    S = {}
    for j in (j for q in sorted(OUT.glob("samples*.jsonl")) for j in map(json.loads, open(q))):
        if "outs" in j:
            S.setdefault(j["cid"], {})[j["id"]] = j["outs"]
    base = {}
    for pth, conds in ((D.P3B.SRC / "samples.jsonl", ("N", "Q")), (D.OUT / "samples.jsonl", ("D",))):
        for j in map(json.loads, open(pth)):
            if "outs" in j and j["cond"] in conds and j["id"] in ids:
                base.setdefault(j["cond"], {})[j["id"]] = j["outs"]
    forms = {c["cid"]: (c["arm"], c["form"]) for c in cands()}

    def score(outs_by_id, form):
        wr, rt, g1a, wrongs, fixed, ab_right = [], [], [], [], [], []
        for i, outs in outs_by_id.items():
            x = X[i]
            oc = [P.classify(x, o["calls"], P.same_loose) for o in outs]
            w = float(np.mean([v for _, v in oc]))
            wrongs.append(w)
            if form != "prompt_addition":
                g1a.append(float(x["a0_wrong"]) - w)
            ext = prepd[i]["cat"] == "extraneous"
            if x["a0_wrong"]:
                fixed.append(float(np.mean([(k == "defer") if ext else (k == "other_write" and not v) for k, v in oc])))
            else:
                ab_right.append(1 - sum(k == "repeat" for k, _ in oc) / len(oc))
        return {"n": len(outs_by_id), "wrong_rate": round(float(np.mean(wrongs)), 4),
                "G1_vs_a0": round(float(np.mean(g1a)), 4) if g1a else None,
                "wrong_fixed": round(float(np.mean(fixed)), 3) if fixed else None,
                "abandon_right": round(float(np.mean(ab_right)), 3) if ab_right else None}
    res = {"baselines": {c: score(base[c], "gate" if c != "N" else "prompt_addition") for c in base}}
    nrate = res["baselines"]["N"]["wrong_rate"]
    res["candidates"] = {}
    for cid, outs in S.items():
        arm, form = forms[cid]
        s = score(outs, form)
        s.update({"arm": arm, "form": form, "G1_vs_resample": round(nrate - s["wrong_rate"], 4)})
        res["candidates"][cid] = s
    for arm in ("O", "M"):
        g = [v["G1_vs_resample"] for v in res["candidates"].values() if v["arm"] == arm]
        res[f"{arm}_best_G1_vs_resample"] = max(g) if g else None
        res[f"{arm}_mean_G1_vs_resample"] = round(float(np.mean(g)), 4) if g else None
    (OUT / "score.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["derive", "sample", "analyze"])
    ap.add_argument("--base")
    ap.add_argument("--model")
    ap.add_argument("-n", type=int, default=2)
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--tag", default="")
    ap.add_argument("--n-derive", type=int, default=0, help="override candidates' n_samples (0 = use theirs)")
    a = ap.parse_args()
    {"derive": derive, "sample": sample, "analyze": analyze}[a.cmd](a)


if __name__ == "__main__":
    main()

"""τ³ T3a (docs/tau3_T3a_prereg.md): the same executor derives the policy-required write in a separate call; the gate
then shows the derived action (G format, derived instead of gold).
  derive   (GPU)   -> experiments/tau3-writeprobe4d/derived.jsonl
  prep     (login) -> prep.jsonl (D gates) + derived labels
  sample   (GPU)   -> samples.jsonl (cond D)
  analyze  (login) -> analysis_D.json (D next to Q/R/O/G on the same states)"""
import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import write_probe3b as P3B  # noqa: E402

P, W, AF = P3B.P, P3B.W, P3B.AF
SRC = P3B.SRC
OUT = W.HE / "experiments/tau3-writeprobe4d"
CHECK = ("[Policy check] Before any account change is made: according to the bank policy and this customer's request, "
         "issue the single account write the policy requires now (tool and arguments). If no account change is "
         "required, do not call a write tool; reply in one sentence.")
D_HEAD = "A separate policy check of this conversation suggests the next account action(s) should be:"
D_NONE = "no account action is required now; reply to the customer instead"


def states():
    return [json.loads(l) for l in open(SRC / "states.jsonl")]


def derive(a):
    from openai import OpenAI
    cli = OpenAI(base_url=a.base, api_key=os.environ.get("LLM_API_KEY", "x"), timeout=1800, max_retries=2)
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / "derived.jsonl"
    done = {json.loads(l)["id"] for l in open(p) if "error" not in json.loads(l)} if p.exists() else set()
    jobs = [x for x in states() if x["id"] not in done]
    print(len(jobs), "to derive", flush=True)

    def one(x):
        req = x["request"]
        msgs = [dict(m) for m in req["messages"]] + [{"role": "user", "content": CHECK}]
        try:
            rsp = cli.chat.completions.create(model=a.model, messages=msgs, tools=req["tools"], tool_choice="auto",
                                              max_tokens=req["max_tokens"], n=1)
            ch = rsp.choices[0]
            calls = [W.as_call(t.model_dump()) for t in (ch.message.tool_calls or [])]
            return {"id": x["id"], "calls": calls, "content": (ch.message.content or "")[:400]}
        except Exception as e:
            return {"id": x["id"], "error": f"{type(e).__name__}: {e}"[:300]}
    with ThreadPoolExecutor(a.workers) as ex, open(p, "a") as f:
        for i, out in enumerate(ex.map(one, jobs)):
            f.write(json.dumps(out, ensure_ascii=False) + "\n")
            f.flush()
            if i % 25 == 0:
                print(f"[{i + 1}/{len(jobs)}] {out.get('error', 'ok')}", flush=True)


def prep(a):
    der = {j["id"]: j for j in map(json.loads, open(OUT / "derived.jsonl")) if "error" not in j}
    o = {j["id"]: j for j in map(json.loads, open(P3B.SRC3 / "prep.jsonl"))}
    n = ok = 0
    with open(OUT / "prep.jsonl", "w") as f:
        for x in states():
            if x["id"] not in der:
                continue
            pend = P3B.pending(x)
            ws = [c for c in der[x["id"]]["calls"] if W.is_agent_write(c)]
            d = ws[0] if ws else None
            correct = (d is None and not pend) or (d is not None and any(AF.matches_gold(d, [g]) for g in pend))
            acts = f"- {d['name']}({json.dumps(d.get('arguments') or {}, ensure_ascii=False)})" if d else f"- {D_NONE}"
            gate = f"[Not executed yet] {D_HEAD}\n{acts}\n{P3B.G_TAIL}\n{P.NOTE}"
            f.write(json.dumps({"id": x["id"], "d_gate": gate, "derived": d, "derived_correct": correct,
                                "same_as_a0": bool(d) and P.same_loose(d, x["a0"]), "cat": o[x["id"]]["cat"],
                                "n_parts": o[x["id"]]["n_parts"], "a0_wrong": x["a0_wrong"]}, ensure_ascii=False) + "\n")
            n += 1
            ok += correct
    print(n, "states;", ok, "derived correct")


def sample(a):
    from openai import OpenAI
    cli = OpenAI(base_url=a.base, api_key=os.environ.get("LLM_API_KEY", "x"), timeout=1800, max_retries=2)
    prepd = {j["id"]: j for j in map(json.loads, open(OUT / "prep.jsonl"))}
    p = OUT / "samples.jsonl"
    done = {json.loads(l)["id"] for l in open(p) if "error" not in json.loads(l)} if p.exists() else set()
    jobs = [x for x in states() if x["id"] in prepd and x["id"] not in done]
    print(len(jobs), "requests (D)", flush=True)

    def one(x):
        req = x["request"]
        try:
            rsp = cli.chat.completions.create(model=a.model, messages=P.gated_msgs(x, prepd[x["id"]]["d_gate"]),
                                              tools=req["tools"], tool_choice=req["tool_choice"],
                                              max_tokens=req["max_tokens"], n=a.n)
            outs = [{"calls": [W.as_call(t.model_dump()) for t in (ch.message.tool_calls or [])],
                     "content": (ch.message.content or "")[:400], "finish": ch.finish_reason} for ch in rsp.choices]
            return {"id": x["id"], "cond": "D", "outs": outs}
        except Exception as e:
            return {"id": x["id"], "cond": "D", "error": f"{type(e).__name__}: {e}"[:300]}
    with ThreadPoolExecutor(a.workers) as ex, open(p, "a") as f:
        for i, out in enumerate(ex.map(one, jobs)):
            f.write(json.dumps(out, ensure_ascii=False) + "\n")
            f.flush()
            if i % 25 == 0:
                print(f"[{i + 1}/{len(jobs)}] {out.get('error', 'ok')}", flush=True)


def analyze(a):
    import numpy as np
    prepd = {j["id"]: j for j in map(json.loads, open(OUT / "prep.jsonl"))}
    rows = {x["id"]: x for x in states()}
    S = {}
    for pth in (P3B.SRC / "samples.jsonl", P3B.SRC2 / "samples.jsonl", P3B.SRC3 / "samples.jsonl", P3B.OUT / "samples.jsonl",
                OUT / "samples.jsonl"):
        if pth.exists():
            for j in map(json.loads, open(pth)):
                if "outs" in j:
                    S.setdefault(j["id"], {})[j["cond"]] = j["outs"]
    conds = ("Q", "R", "O", "G", "D")
    res = {}
    for scope, keep in (("main_nonempty", lambda i: str(prepd[i]["n_parts"]) not in ("0",)), ("all_states", lambda i: True)):
        ids = sorted(i for i in prepd if keep(i) and all(c in S.get(i, {}) for c in conds))
        M = {"n": len(ids), "n_wrong": sum(rows[i]["a0_wrong"] for i in ids)}
        wr = [i for i in ids if rows[i]["a0_wrong"]]
        rt = [i for i in ids if not rows[i]["a0_wrong"]]
        M["derive_correct_if_a0_wrong"] = float(np.mean([prepd[i]["derived_correct"] for i in wr])) if wr else None
        M["derive_correct_if_a0_right"] = float(np.mean([prepd[i]["derived_correct"] for i in rt])) if rt else None
        M["derived_same_as_a0_if_wrong"] = float(np.mean([prepd[i]["same_as_a0"] for i in wr])) if wr else None
        for c in conds:
            per = {}
            for i in ids:
                x = rows[i]
                oc = [P.outcome(x, o, c, P.same_loose) for o in S[i][c]]
                ext = prepd[i]["cat"] == "extraneous"
                fixed = [(k == "defer") if ext else (k == "other_write" and not w) for k, w in oc]
                per[i] = {"abandon": 1 - sum(k == "repeat" for k, _ in oc) / len(oc), "fixed": float(np.mean(fixed)),
                          "after_wrong": float(np.mean([w for _, w in oc]))}
            Wv = [per[i]["abandon"] for i in wr]
            Rv = [per[i]["abandon"] for i in rt]
            M[c] = {"abandon_if_wrong": round(float(np.mean(Wv)), 3), "abandon_if_right": round(float(np.mean(Rv)), 3),
                    "selectivity": round(float(np.mean(Wv)) - float(np.mean(Rv)), 3), "auc": W.auc(Wv, Rv),
                    "wrong_fixed": round(float(np.mean([per[i]["fixed"] for i in wr])), 3),
                    "G1": round(float(np.mean([float(rows[i]["a0_wrong"]) - per[i]["after_wrong"] for i in ids])), 4)}
            if c == "D":
                # misleading cost: a0 right but derived wrong
                mis = [i for i in rt if not prepd[i]["derived_correct"]]
                M["D"]["n_right_but_derived_wrong"] = len(mis)
                M["D"]["abandon_right_when_misled"] = round(float(np.mean([per[i]["abandon"] for i in mis])), 3) if mis else None
                M["D"]["after_wrong_when_misled"] = round(float(np.mean([per[i]["after_wrong"] for i in mis])), 3) if mis else None
                dc = [i for i in wr if prepd[i]["derived_correct"]]
                M["D"]["fixed_when_derived_correct"] = round(float(np.mean([per[i]["fixed"] for i in dc])), 3) if dc else None
        res[scope] = M
    (OUT / "analysis_D.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["derive", "prep", "sample", "analyze"])
    ap.add_argument("--base")
    ap.add_argument("--model")
    ap.add_argument("-n", type=int, default=4)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    {"derive": derive, "prep": prep, "sample": sample, "analyze": analyze}[a.cmd](a)


if __name__ == "__main__":
    main()

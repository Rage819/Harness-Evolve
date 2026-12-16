"""τ³ write-probe round 3b (docs/tau3_write_probe3_oracle_prereg.md, 补充二): one branch condition after O.
  G  explicit gold next action(s) in the gate (ceiling; not deployable)
  C  symmetric shuffled candidate set: a0-tool procedure + gold procedures + distractors, 4 blocks, unlabeled
  prep     (tau2 venv)  -> prep.jsonl (both gates)
  sample   (GPU)        --cond G|C -> samples.jsonl
  analyze  (login)      X next to Q/R/O, by category, fixed rate -> analysis_<cond>.json
"""
import argparse
import json
import os
import random
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import write_probe3 as P3  # noqa: E402

P, W, AF = P3.P, P3.W, P3.AF
SRC, SRC2, SRC3 = P3.SRC, P3.SRC2, P3.OUT
OUT = W.HE / "experiments/tau3-writeprobe3b"
SEED = 20261114
G_HEAD = "According to the procedure for this customer's request, the next account action(s) should be:"
G_NONE = "no further account action is required for this request; reply to the customer instead"
G_TAIL = "Compare this with your call. This step cannot be undone."
C_HEAD = "Before this change is made, here are procedures that may or may not apply to this customer's request:"
C_TAIL = ("Decide which procedure, if any, applies, and check that your action follows it. "
          "This step cannot be undone.")


def pending(x):
    done = list(P.call_index(x["request"]["messages"]).values())
    gold = [g for g in x["gold"] if g.get("requestor", "assistant") == "assistant"]
    return [g for g in gold if not any(AF.matches_gold(c, [g]) for c in done)]


def blocks_of(gate):
    """Split an O gate body into its passage blocks."""
    body = gate.split("\n\n", 1)[1].rsplit("\n\n", 1)[0]
    return [b for b in body.split("\n\n[") if b.strip()] if body != "(no procedure found)" else []


def gold_blocks(x, pend, docs, ctx):
    """Procedure blocks for the PENDING gold actions (same selection rules as O), in gold order."""
    tools = {t["function"]["name"]: t["function"].get("description") or "" for t in x["request"]["tools"]}
    out, used = [], set()
    for g in pend:
        name = P3.inner(g)
        if name:
            cand = [d for d in docs if name in d.content]
        elif g["name"] == "transfer_to_human_agents":
            reason = str((g.get("arguments") or {}).get("reason") or "")
            cand = [d for d in docs if "transfer_to_human_agents" in d.content and reason and reason in d.content]
        else:
            cand = []
        cand.sort(key=lambda d: (d.id not in ctx, d.id))
        if cand:
            if cand[0].id not in used:
                used.add(cand[0].id)
                d = cand[0]
                out.append(f"[Knowledge base] {d.title}\n   ID: {d.id}\n   Content: {d.content}"[:2500])
        elif tools.get(g["name"]) and g["name"] not in used:
            used.add(g["name"])
            out.append(f"[Tool description: {g['name']}]\n{tools[g['name']][:1500]}")
    return out


def prep(a):
    from tau2.domains.banking_knowledge.environment import get_knowledge_base
    docs = list(get_knowledge_base().documents.values())
    o = {j["id"]: j for j in map(json.loads, open(SRC3 / "prep.jsonl"))}
    rows = [json.loads(l) for l in open(SRC / "states.jsonl")]
    disc_docs = [d for d in docs if "agent_tool_name" in d.content or "_tool" in d.content or "`" in d.content]
    OUT.mkdir(parents=True, exist_ok=True)
    st = Counter()
    with open(OUT / "prep.jsonl", "w") as f:
        for x in rows:
            rng = random.Random(f"{SEED}:{x['id']}")
            pend = pending(x)
            acts = "\n".join(f"- {g['name']}({json.dumps(g.get('arguments') or {}, ensure_ascii=False)})" for g in pend) \
                if pend else f"- {G_NONE}"
            g_gate = f"[Not executed yet] {G_HEAD}\n{acts}\n{G_TAIL}\n{P.NOTE}"
            # C: a0 block + gold blocks (from O) + distractors, 4 blocks, shuffled
            names = P.action_names(x["a0"])
            a0b = None
            cand = [d for d in docs if any(n in d.content for n in names)] if (x["a0"].get("arguments") or {}).get(
                "agent_tool_name") or (x["a0"].get("arguments") or {}).get("discoverable_tool_name") else []
            ctx = json.dumps(x["request"]["messages"])
            cand.sort(key=lambda d: (d.id not in ctx, d.id))
            if cand:
                d = cand[0]
                a0b = f"[Knowledge base] {d.title}\n   ID: {d.id}\n   Content: {d.content}"[:2500]
            else:
                desc = next((t["function"].get("description") or "" for t in x["request"]["tools"]
                             if t["function"]["name"] == x["a0"]["name"]), "")
                a0b = f"[Tool description: {x['a0']['name']}]\n{desc[:1500]}"
            gb = gold_blocks(x, pend, docs, ctx)[:2]
            bl = []
            for b in [a0b] + gb:
                if b not in bl:
                    bl.append(b)
            used = {n for n in names} | {P3.inner(g) or g["name"] for g in x["gold"]}
            pool = [d for d in disc_docs if not any(u and u in d.content for u in used)]
            rng.shuffle(pool)
            for d in pool:
                if len(bl) >= 4:
                    break
                b = f"[Knowledge base] {d.title}\n   ID: {d.id}\n   Content: {d.content}"[:2500]
                if b not in bl:
                    bl.append(b)
            rng.shuffle(bl)
            c_gate = f"[Not executed yet] {C_HEAD}\n\n" + "\n\n".join(bl) + f"\n\n{C_TAIL}\n{P.NOTE}"
            st["blocks=%d" % len(bl)] += 1
            st["g_none"] += not pend
            f.write(json.dumps({"id": x["id"], "g_gate": g_gate, "c_gate": c_gate, "cat": o[x["id"]]["cat"],
                                "n_parts": o[x["id"]]["n_parts"]}, ensure_ascii=False) + "\n")
    print(dict(st))


def sample(a):
    from openai import OpenAI
    cli = OpenAI(base_url=a.base, api_key=os.environ.get("LLM_API_KEY", "x"), timeout=1800, max_retries=2)
    rows = [json.loads(l) for l in open(SRC / "states.jsonl")]
    prepd = {j["id"]: j for j in map(json.loads, open(OUT / "prep.jsonl"))}
    key = {"G": "g_gate", "C": "c_gate"}[a.cond]
    res_p = OUT / "samples.jsonl"
    done = {(j["id"], j["cond"]) for j in map(json.loads, open(res_p)) if "error" not in j} if res_p.exists() else set()
    jobs = sorted((x for x in rows if (x["id"], a.cond) not in done), key=lambda x: x["id"])
    print(f"{len(jobs)} requests ({a.cond})", flush=True)

    def one(x):
        req = x["request"]
        try:
            rsp = cli.chat.completions.create(model=a.model, messages=P.gated_msgs(x, prepd[x["id"]][key]),
                                              tools=req["tools"], tool_choice=req["tool_choice"],
                                              max_tokens=req["max_tokens"], n=a.n)
            outs = [{"calls": [W.as_call(t.model_dump()) for t in (ch.message.tool_calls or [])],
                     "content": (ch.message.content or "")[:400], "finish": ch.finish_reason} for ch in rsp.choices]
            return {"id": x["id"], "cond": a.cond, "outs": outs}
        except Exception as e:
            return {"id": x["id"], "cond": a.cond, "error": f"{type(e).__name__}: {e}"[:300]}
    with ThreadPoolExecutor(a.workers) as ex, open(res_p, "a") as f:
        for i, out in enumerate(ex.map(one, jobs)):
            f.write(json.dumps(out, ensure_ascii=False) + "\n")
            f.flush()
            print(f"[{i + 1}/{len(jobs)}] {out['id']} {out.get('error', 'ok')}", flush=True)


def analyze(a):
    import numpy as np
    X = a.cond
    rows = {}
    for l in open(SRC / "states.jsonl"):
        x = json.loads(l)
        rows[x["id"]] = {k: x[k] for k in ("id", "a0", "gold", "a0_wrong", "task", "tool")}
    prepd = {j["id"]: j for j in map(json.loads, open(OUT / "prep.jsonl"))}
    S = defaultdict(dict)
    for p in (SRC / "samples.jsonl", SRC2 / "samples.jsonl", SRC3 / "samples.jsonl", OUT / "samples.jsonl"):
        if p.exists():
            for j in map(json.loads, open(p)):
                if "outs" in j:
                    S[j["id"]][j["cond"]] = j["outs"]
    conds = ("Q", "R", "O", X)
    ids = sorted(i for i in rows if all(c in S[i] for c in conds))
    per = {}
    for i in ids:
        x = rows[i]
        per[i] = {}
        for c in conds:
            oc = [P.outcome(x, o, c, P.same_loose) for o in S[i][c]]
            ext = prepd[i]["cat"] == "extraneous"
            fixed = [(k == "defer") if ext else (k == "other_write" and not w) for k, w in oc]
            per[i][c] = {"abandon": 1 - sum(k == "repeat" for k, _ in oc) / len(oc),
                         "after_wrong": float(np.mean([w for _, w in oc])), "fixed": float(np.mean(fixed))}

    def metrics(ii):
        tasks = sorted({rows[i]["task"] for i in ii})

        def boot(fn, B=2000):
            rng = np.random.default_rng(0)
            out = []
            for _ in range(B):
                tt = rng.choice(tasks, len(tasks))
                v = fn([i for t in tt for i in ii if rows[i]["task"] == t])
                if v is not None:
                    out.append(v)
            return [round(float(np.percentile(out, 2.5)), 4), round(float(np.percentile(out, 97.5)), 4)]

        def sel(jj, c):
            w = [per[i][c]["abandon"] for i in jj if rows[i]["a0_wrong"]]
            r = [per[i][c]["abandon"] for i in jj if not rows[i]["a0_wrong"]]
            return (float(np.mean(w)) - float(np.mean(r))) if w and r else None
        M = {"n": len(ii), "n_wrong": sum(rows[i]["a0_wrong"] for i in ii)}
        for c in conds:
            Wv = [per[i][c]["abandon"] for i in ii if rows[i]["a0_wrong"]]
            Rv = [per[i][c]["abandon"] for i in ii if not rows[i]["a0_wrong"]]
            g1 = lambda jj, c=c: float(np.mean([float(rows[i]["a0_wrong"]) - per[i][c]["after_wrong"] for i in jj])) if jj else None  # noqa
            M[c] = {"abandon_if_wrong": round(float(np.mean(Wv)), 3), "abandon_if_right": round(float(np.mean(Rv)), 3),
                    "selectivity": round(sel(ii, c), 3), "selectivity_ci": boot(lambda jj, c=c: sel(jj, c)),
                    "auc": W.auc(Wv, Rv), "G1": round(g1(ii), 4), "G1_ci": boot(g1),
                    "wrong_fixed": round(float(np.mean([per[i][c]["fixed"] for i in ii if rows[i]["a0_wrong"]])), 3)}
        m = M[X]
        if X == "G":
            fx = m["wrong_fixed"]
            m["verdict"] = "execution_ok_reasoning_bottleneck" if fx >= 0.5 else (
                "execution_or_commitment_bottleneck" if fx < 0.2 else "uncertain")
        else:
            m["verdict"] = ("effective" if m["selectivity"] >= 0.20 and (m["auc"] or 0) >= 0.70 and m["G1_ci"][0] > 0 else
                            "ineffective" if m["selectivity"] < 0.10 or (m["auc"] or 0) < 0.60 else "uncertain")
        return M
    res = {"cond": X, "main_nonempty": metrics([i for i in ids if prepd[i]["n_parts"] > 0]), "all_states": metrics(ids),
           "by_category": {}}
    for cat in sorted({prepd[i]["cat"] for i in ids}):
        ii = [i for i in ids if prepd[i]["cat"] == cat]
        res["by_category"][cat] = {"n": len(ii), **{c: {k: round(float(np.mean([per[i][c][k] for i in ii])), 3)
                                                        for k in ("abandon", "fixed")} for c in conds}}
    (OUT / f"analysis_{X}.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prep", "sample", "analyze"])
    ap.add_argument("--cond", choices=["G", "C"])
    ap.add_argument("--base")
    ap.add_argument("--model")
    ap.add_argument("-n", type=int, default=8)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    {"prep": prep, "sample": sample, "analyze": analyze}[a.cmd](a)


if __name__ == "__main__":
    main()

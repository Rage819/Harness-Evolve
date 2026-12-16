"""τ³ write-probe round 3 (docs/tau3_write_probe3_oracle_prereg.md): ORACLE diagnostic O — the gate shows the procedures
for the task's gold assistant actions (chosen with gold; not deployable). Same 372 states as rounds 1-2.
  prep     (tau2 venv)  oracle gate texts -> prep.jsonl
  sample   (GPU)        one step, k samples -> samples.jsonl
  analyze  (login)      O next to N/Q/S/E/R, by error category, switch-to-correct -> analysis.json
"""
import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import write_probe2 as P  # noqa: E402

W, AF = P.W, P.AF
SRC, SRC2 = P.SRC, P.OUT
OUT = W.HE / "experiments/tau3-writeprobe3"
HEAD = ("Before this change is made, here are the procedures from the knowledge base and tool documentation that apply "
        "to this customer's request:")
TAIL = ("Check that your action follows them: the right action, for the right customer, account or card, with every "
        "argument as required. This step cannot be undone.")


def inner(g):
    a = g.get("arguments") or {}
    return a.get("agent_tool_name") or a.get("discoverable_tool_name")


def category(x):
    if not x["a0_wrong"]:
        return "right"
    done = list(P.call_index(x["request"]["messages"]).values())
    gold = [g for g in x["gold"] if g.get("requestor", "assistant") == "assistant"]
    pend = [g for g in gold if not any(AF.matches_gold(c, [g]) for c in done)]
    if not pend:
        return "extraneous"
    return "args_wrong" if any(W.tool_key(g) == x["tool"] for g in pend) else "substitute_tool"


def prep(a):
    from tau2.domains.banking_knowledge.environment import get_knowledge_base
    kb = get_knowledge_base()
    docs = list(kb.documents.values())
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in open(SRC / "states.jsonl")]
    stats, lens = Counter(), []
    with open(OUT / "prep.jsonl", "w") as f:
        for x in rows:
            ctx = json.dumps(x["request"]["messages"])
            tools = {t["function"]["name"]: t["function"].get("description") or "" for t in x["request"]["tools"]}
            parts, used = [], set()
            gold = [g for g in x["gold"] if g.get("requestor", "assistant") == "assistant"]
            ndoc = 0
            for g in gold:
                name = inner(g)
                if name:
                    cand = [d for d in docs if name in d.content]
                elif g["name"] == "transfer_to_human_agents":
                    reason = str((g.get("arguments") or {}).get("reason") or "")
                    cand = [d for d in docs if "transfer_to_human_agents" in d.content and reason and reason in d.content]
                    if not cand and g["name"] not in used and tools.get(g["name"]):  # no doc names this reason
                        used.add(g["name"])
                        parts.append(f"[Tool description: {g['name']}]\n{tools[g['name']][:1500]}")
                else:
                    if g["name"] not in used and tools.get(g["name"]):
                        used.add(g["name"])
                        parts.append(f"[Tool description: {g['name']}]\n{tools[g['name']][:1500]}")
                    continue
                cand.sort(key=lambda d: (d.id not in ctx, d.id))  # documents already in context first
                for d in cand[:2]:
                    if d.id in used or ndoc >= 4:
                        continue
                    used.add(d.id)
                    ndoc += 1
                    stats["doc_in_ctx" if d.id in ctx else "doc_new"] += 1
                    parts.append(f"[Knowledge base] {d.title}\n   ID: {d.id}\n   Content: {d.content}"[:2500])
            body = "\n\n".join(parts) if parts else "(no procedure found)"
            gate = f"[Not executed yet] {HEAD}\n\n{body}\n\n{TAIL}\n{P.NOTE}"
            cat = category(x)
            stats[("empty_" if not parts else "has_") + cat] += 1
            lens.append(len(gate))
            f.write(json.dumps({"id": x["id"], "o_gate": gate, "cat": cat, "n_parts": len(parts)}, ensure_ascii=False) + "\n")
    lens.sort()
    print(f"{len(rows)} states; {dict(stats)}; gate chars median {lens[len(lens) // 2]} max {lens[-1]}")


def sample(a):
    from openai import OpenAI
    cli = OpenAI(base_url=a.base, api_key=os.environ.get("LLM_API_KEY", "x"), timeout=1800, max_retries=2)
    rows = [json.loads(l) for l in open(SRC / "states.jsonl")]
    prepd = {j["id"]: j for j in map(json.loads, open(OUT / "prep.jsonl"))}
    res_p = OUT / "samples.jsonl"
    done = {j["id"] for j in map(json.loads, open(res_p)) if "error" not in j} if res_p.exists() else set()
    jobs = sorted((x for x in rows if x["id"] not in done), key=lambda x: x["id"])
    print(f"{len(jobs)} requests", flush=True)

    def one(x):
        req = x["request"]
        try:
            rsp = cli.chat.completions.create(model=a.model, messages=P.gated_msgs(x, prepd[x["id"]]["o_gate"]),
                                              tools=req["tools"], tool_choice=req["tool_choice"],
                                              max_tokens=req["max_tokens"], n=a.n)
            outs = [{"calls": [W.as_call(t.model_dump()) for t in (ch.message.tool_calls or [])],
                     "content": (ch.message.content or "")[:400], "finish": ch.finish_reason} for ch in rsp.choices]
            return {"id": x["id"], "cond": "O", "outs": outs}
        except Exception as e:
            return {"id": x["id"], "cond": "O", "error": f"{type(e).__name__}: {e}"[:300]}
    with ThreadPoolExecutor(a.workers) as ex, open(res_p, "a") as f:
        for i, out in enumerate(ex.map(one, jobs)):
            f.write(json.dumps(out, ensure_ascii=False) + "\n")
            f.flush()
            print(f"[{i + 1}/{len(jobs)}] {out['id']} {out.get('error', 'ok')}", flush=True)


def analyze(a):
    import numpy as np
    rows = {}
    for l in open(SRC / "states.jsonl"):
        x = json.loads(l)
        rows[x["id"]] = {k: x[k] for k in ("id", "a0", "gold", "a0_wrong", "task", "ok", "tool", "request")}
    prepd = {j["id"]: j for j in map(json.loads, open(OUT / "prep.jsonl"))}
    S = defaultdict(dict)
    errs = Counter()
    for p in (SRC / "samples.jsonl", SRC2 / "samples.jsonl", OUT / "samples.jsonl"):
        for j in map(json.loads, open(p)):
            if "error" in j:
                errs[j["cond"]] += 1
                continue
            S[j["id"]][j["cond"]] = j["outs"]
    conds = ("N", "Q", "S", "E", "R", "O")
    ids = sorted(i for i in rows if all(c in S[i] for c in conds))
    tasks = sorted({rows[i]["task"] for i in ids})
    per = {}
    for i in ids:
        x = rows[i]
        per[i] = {}
        for c in conds:
            oc = [P.outcome(x, o, c, P.same_loose) for o in S[i][c]]
            per[i][c] = {"abandon": 1 - sum(k == "repeat" for k, _ in oc) / len(oc),
                         "after_wrong": float(np.mean([w for _, w in oc])),
                         "to_correct": sum(("other_write" in k) and not w for k, w in oc) / len(oc)}

    def metrics(ids):
        tasks = sorted({rows[i]["task"] for i in ids})

        def boot(fn, B=2000):
            rng = np.random.default_rng(0)
            out = []
            for _ in range(B):
                tt = rng.choice(tasks, len(tasks))
                v = fn([i for t in tt for i in ids if rows[i]["task"] == t])
                if v is not None:
                    out.append(v)
            return [round(float(np.percentile(out, 2.5)), 4), round(float(np.percentile(out, 97.5)), 4)]

        def s_(jj, cc):
            w = [per[i][cc]["abandon"] for i in jj if rows[i]["a0_wrong"]]
            r = [per[i][cc]["abandon"] for i in jj if not rows[i]["a0_wrong"]]
            return (float(np.mean(w)) - float(np.mean(r))) if w and r else None
        M = {"n": len(ids), "n_wrong": sum(rows[i]["a0_wrong"] for i in ids)}
        for c in conds:
            def g1(jj, c=c):
                return float(np.mean([float(rows[i]["a0_wrong"]) - per[i][c]["after_wrong"] for i in jj])) if jj else None
            Wv = [per[i][c]["abandon"] for i in ids if rows[i]["a0_wrong"]]
            Rv = [per[i][c]["abandon"] for i in ids if not rows[i]["a0_wrong"]]
            wt = []
            for t in tasks:
                p = [per[i][c]["abandon"] for i in ids if rows[i]["task"] == t and rows[i]["a0_wrong"]]
                q = [per[i][c]["abandon"] for i in ids if rows[i]["task"] == t and not rows[i]["a0_wrong"]]
                if p and q:
                    wt.append((W.auc(p, q), len(p) * len(q)))
            M[c] = {"abandon_if_wrong": round(float(np.mean(Wv)), 3), "abandon_if_right": round(float(np.mean(Rv)), 3),
                    "selectivity": round(s_(ids, c), 3), "selectivity_ci": boot(lambda jj, c=c: s_(jj, c)),
                    "auc": W.auc(Wv, Rv),
                    "auc_within_task": round(sum(u * w for u, w in wt) / sum(w for _, w in wt), 3) if wt else None,
                    "G1": round(g1(ids), 4), "G1_ci": boot(g1),
                    "wrong_to_correct": round(float(np.mean([per[i][c]["to_correct"] for i in ids if rows[i]["a0_wrong"]])), 3)}
        for base in ("Q", "R"):
            def dsel(jj, base=base):
                a_, b_ = s_(jj, "O"), s_(jj, base)
                return None if a_ is None or b_ is None else a_ - b_
            M["O"][f"selectivity_minus_{base}"] = round(dsel(ids), 3)
            M["O"][f"selectivity_minus_{base}_ci"] = boot(dsel)
        m = M["O"]
        m["verdict"] = ("effective" if m["selectivity"] >= 0.20 and (m["auc"] or 0) >= 0.70 and m["G1_ci"][0] > 0 else
                        "ineffective" if m["selectivity"] < 0.10 or (m["auc"] or 0) < 0.60 else "uncertain")
        return M
    res = {"n_states": len(ids), "errors": dict(errs),
           "main_nonempty": metrics([i for i in ids if prepd[i]["n_parts"] > 0]),
           "all_states": metrics(ids), "by_category": {}}
    cats = Counter(prepd[i]["cat"] for i in ids)
    for cat in cats:
        ii = [i for i in ids if prepd[i]["cat"] == cat]
        res["by_category"][cat] = {"n": len(ii), **{c: {"abandon": round(float(np.mean([per[i][c]["abandon"] for i in ii])), 3),
                                                        "to_correct": round(float(np.mean([per[i][c]["to_correct"] for i in ii])), 3)}
                                                    for c in conds}}
    (OUT / "analysis.json").write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(res, indent=1, default=str))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prep", "sample", "analyze"])
    ap.add_argument("--base")
    ap.add_argument("--model")
    ap.add_argument("-n", type=int, default=8)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    {"prep": prep, "sample": sample, "analyze": analyze}[a.cmd](a)


if __name__ == "__main__":
    main()

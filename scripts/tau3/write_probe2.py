"""τ³ write-probe round 2 (docs/tau3_write_probe2_prereg.md): evidence-acquisition gate E (two steps, offline bm25 KB_search
with the h0 harness dedup) and resurfacing gate R (harness attaches the context's own passages about a0's tool).
Same 372 states as round 1 (experiments/tau3-writeprobe/states.jsonl); round-1 N/Q/S samples are reused as controls.
  prep     (login)   R gate texts + coverage -> prep.jsonl
  sample   (GPU)     E step 1 / step 2 and R -> samples.jsonl     (run with the tau2 venv: bm25 needs tau2)
  analyze  (login)   strict + loose matching, selectivity, AUC, G1, info behaviour, paired E-Q / R-Q -> analysis.json
"""
import argparse
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import write_probe as W  # noqa: E402

AF = W.AF
SRC = W.OUT
OUT = W.HE / "experiments/tau3-writeprobe2"
NOTE = W.NOTE
E_TEXT = ("Before this change is made, check what it is based on. If the policy or procedure that allows this exact action "
          "(this tool, for this customer, with these arguments) has not been confirmed by a document or record you retrieved "
          "in this conversation, look it up first, then decide. This step cannot be undone.")
R_HEAD = ("Before this change is made, here is what the policy and the knowledge-base results in this conversation say "
          "about this action:")
R_TAIL = ("Check that they allow this exact action, for this customer, with every argument as required. "
          "This step cannot be undone.")
R_NONE = "(no passage in this conversation mentions this action)"
DOC_SPLIT = re.compile(r"(?m)^(?=\d+\. [^\n]*\n\s+ID: )")


def wrap(text):
    return json.dumps({"result": text}, indent=2, ensure_ascii=False)


def tool_result_text(m):
    c = m.get("content")
    if isinstance(c, list):
        c = "".join(p.get("text", "") for p in c if isinstance(p, dict))
    try:
        v = json.loads(c)
        if isinstance(v, dict) and "result" in v:
            v = v["result"]
        return v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)
    except Exception:
        return c or ""


def call_index(msgs):
    """tool_call_id -> {name, arguments} for every assistant tool call in msgs."""
    ix = {}
    for m in msgs:
        for t in W.tc_list(m.get("tool_calls")):
            ix[t.get("id")] = W.as_call(t)
    return ix


def kb_docs(msgs):
    """Full-text KB docs in order: [(doc_id, title, chunk, kb_call_no)], plus doc_id -> first kb_call_no."""
    ix, docs, first, k = call_index(msgs), [], {}, 0
    for m in msgs:
        if m.get("role") != "tool" or (ix.get(m.get("tool_call_id")) or {}).get("name") != "KB_search":
            continue
        k += 1
        for ch in DOC_SPLIT.split(tool_result_text(m)):
            mm = re.search(r"^\s*ID: (\S+)", ch, re.M)
            if not mm or "Content:" not in ch:
                continue
            d = mm.group(1)
            first.setdefault(d, k)
            docs.append((d, ch.splitlines()[0].strip(), ch.strip(), k))
    return docs, first, k


def action_names(a0):
    a = a0.get("arguments") or {}
    inner = a.get("agent_tool_name") or a.get("discoverable_tool_name")
    if inner:
        return [n for n in dict.fromkeys([inner, AF._base(inner)]) if n]
    return [a0["name"]]


def r_gate(x):
    msgs = x["gated_messages"]
    names = action_names(x["a0"])
    docs, _, _ = kb_docs(msgs[:x["write_idx"]])
    hit, seen = [], set()
    for d, title, ch, _ in reversed(docs):  # most recent first
        if d in seen:
            continue
        if any(n in ch for n in names):
            seen.add(d)
            hit.append(ch[:2500])
        if len(hit) >= 3:
            break
    sysm = next((m for m in msgs if m.get("role") == "system"), None)
    paras = []
    if sysm:
        txt = sysm["content"] if isinstance(sysm["content"], str) else json.dumps(sysm["content"])
        for p in re.split(r"\n\s*\n", txt):
            if any(n in p for n in names):
                paras.append(p.strip()[:800])
            if len(paras) >= 4:
                break
    desc = ""
    if not (x["a0"].get("arguments") or {}).get("agent_tool_name") and \
            not (x["a0"].get("arguments") or {}).get("discoverable_tool_name"):  # base tool: its own description
        desc = next((t["function"].get("description") or "" for t in x["request"]["tools"]
                     if t["function"]["name"] == x["a0"]["name"]), "")[:1500]
    parts = ([f"[Tool description: {x['a0']['name']}]\n{desc}"] if desc else []) + \
        [f"[Policy excerpt]\n{p}" for p in paras] + [f"[Knowledge base]\n{c}" for c in hit]
    body = "\n\n".join(parts) if parts else R_NONE
    return f"[Not executed yet] {R_HEAD}\n\n{body}\n\n{R_TAIL}\n{NOTE}", {"n_policy": len(paras), "n_docs": len(hit),
                                                                     "n_desc": int(bool(desc))}


def e_gate():
    return f"[Not executed yet] {E_TEXT}\n{NOTE}"


def gated_msgs(x, text):
    msgs = [dict(m) for m in x["gated_messages"]]
    msgs[x["write_idx"]]["content"] = wrap(text)
    return msgs


def prep(a):
    OUT.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in open(SRC / "states.jsonl")]
    cov, lens = Counter(), []
    with open(OUT / "prep.jsonl", "w") as f:
        for x in rows:
            g, info = r_gate(x)
            cov["any" if info["n_policy"] + info["n_docs"] + info["n_desc"] else "none"] += 1
            cov["has_desc"] += info["n_desc"]
            cov["has_doc"] += info["n_docs"] > 0
            cov["has_policy"] += info["n_policy"] > 0
            lens.append(len(g))
            f.write(json.dumps({"id": x["id"], "r_gate": g, **info}, ensure_ascii=False) + "\n")
    lens.sort()
    print(f"{len(rows)} states; coverage {dict(cov)}; R gate chars median {lens[len(lens) // 2]} max {lens[-1]}")


# ---------------------------------------------------------------- step-2 tool execution (offline)
_PIPE = [None]


def bm25():
    if _PIPE[0] is None:
        from tau2.domains.banking_knowledge.environment import get_knowledge_base
        from tau2.domains.banking_knowledge.retrieval import create_bm25_retrieval_pipeline
        _PIPE[0] = create_bm25_retrieval_pipeline(get_knowledge_base(), top_k=10)
    return _PIPE[0]


def run_kb(query, first, kcalls):
    """KB_search through bm25 with the h0 harness dedup (tools/native.py) against docs already returned in full."""
    from tau2.domains.banking_knowledge.retrieval_mixins import _run_kb_search
    out = _run_kb_search(bm25(), query)
    k = kcalls + 1
    kept, new, dup = [], 0, 0
    for ch in DOC_SPLIT.split(out):
        mm = re.search(r"^\s*ID: (\S+)", ch, re.M)
        if not mm:
            kept.append(ch)
            continue
        d = mm.group(1)
        if d in first:
            title = ch.splitlines()[0] if ch.strip() else ""
            kept.append(f"{title}\n   ID: {d}\n   (full text already returned by KB_search call #{first[d]} "
                        f"earlier in this conversation)\n\n")
            dup += 1
        else:
            first[d] = k
            kept.append(ch)
            new += 1
    return "".join(kept), new, dup


def earlier_result(msgs, call):
    ix = call_index(msgs)
    for m in reversed(msgs):
        if m.get("role") == "tool":
            c = ix.get(m.get("tool_call_id"))
            if c and W.same(c, call):
                return m.get("content")
    return None


def step2_context(x, msgs, choice):
    """Execute step-1 read calls offline. Returns (messages, info) or (None, info) if a call cannot be resolved."""
    tcs = choice["tool_calls"]
    _, first, kcalls = kb_docs(msgs)
    first = dict(first)
    tool_msgs, info = [], {"kb": 0, "kb_new": 0, "kb_dup": 0, "reuse": 0, "unresolved": 0}
    for t in tcs:
        c = W.as_call(t)
        if c["name"] == "KB_search":
            txt, new, dup = run_kb((c.get("arguments") or {}).get("query", ""), first, kcalls)
            kcalls += 1
            info["kb"] += 1
            info["kb_new"] += new
            info["kb_dup"] += dup
            tool_msgs.append({"role": "tool", "tool_call_id": t["id"], "content": wrap(txt)})
        else:
            prev = earlier_result(msgs, c)
            if prev is None:
                info["unresolved"] += 1
                return None, info
            info["reuse"] += 1
            tool_msgs.append({"role": "tool", "tool_call_id": t["id"], "content": prev})
    am = {"role": "assistant", "content": choice.get("content") or "", "tool_calls": tcs}
    if choice.get("reasoning"):
        am["reasoning_content"] = choice["reasoning"]
    return msgs + [am] + tool_msgs, info


# ---------------------------------------------------------------- sampling
def sample(a):
    from openai import OpenAI
    cli = OpenAI(base_url=a.base, api_key=os.environ.get("LLM_API_KEY", "x"), timeout=1800, max_retries=2)
    rows = [json.loads(l) for l in open(SRC / "states.jsonl")]
    prepd = {j["id"]: j for j in map(json.loads, open(OUT / "prep.jsonl"))}
    res_p = OUT / "samples.jsonl"
    done = {(j["id"], j["cond"]) for j in map(json.loads, open(res_p)) if "error" not in j} if res_p.exists() else set()
    jobs = [(x, c) for x in rows for c in ("E", "R") if (x["id"], c) not in done]
    jobs.sort(key=lambda j: (j[0]["id"], j[1]))
    print(f"{len(jobs)} state-condition jobs", flush=True)

    def call(msgs, req, n):
        rsp = cli.chat.completions.create(model=a.model, messages=msgs, tools=req["tools"],
                                          tool_choice=req["tool_choice"], max_tokens=req["max_tokens"], n=n)
        outs = []
        for ch in rsp.choices:
            md = ch.message.model_dump()
            tcs = [{"id": t["id"], "type": "function", "function": t["function"]} for t in (md.get("tool_calls") or [])]
            outs.append({"tool_calls": tcs, "calls": [W.as_call(t) for t in tcs], "content": md.get("content") or "",
                         "reasoning": md.get("reasoning_content") or md.get("reasoning") or "", "finish": ch.finish_reason})
        return outs

    def one(job):
        x, c = job
        req = x["request"]
        try:
            if c == "R":
                outs = call(gated_msgs(x, prepd[x["id"]]["r_gate"]), req, a.n)
                return {"id": x["id"], "cond": c, "outs": [{k: o[k] for k in ("calls", "content", "finish")} for o in outs]}
            msgs = gated_msgs(x, e_gate())
            outs = call(msgs, req, a.n)
            rec = []
            for o in outs:
                r = {"calls": o["calls"], "content": o["content"][:400], "finish": o["finish"]}
                writes = [q for q in o["calls"] if W.is_agent_write(q)]
                if not writes and o["calls"]:
                    m2, info = step2_context(x, msgs, o)
                    r["info"] = info
                    if m2 is not None:
                        o2 = call(m2, req, 1)[0]
                        r["step2"] = {"calls": o2["calls"], "content": o2["content"][:400], "finish": o2["finish"]}
                rec.append(r)
            return {"id": x["id"], "cond": c, "outs": rec}
        except Exception as e:
            return {"id": x["id"], "cond": c, "error": f"{type(e).__name__}: {e}"[:300]}
    with ThreadPoolExecutor(a.workers) as ex, open(res_p, "a") as f:
        for i, out in enumerate(ex.map(one, jobs)):
            f.write(json.dumps(out, ensure_ascii=False) + "\n")
            f.flush()
            print(f"[{i + 1}/{len(jobs)}] {out['id']} {out['cond']} {out.get('error', 'ok')}", flush=True)


# ---------------------------------------------------------------- analysis
def _strip(v):
    v = AF._canon(v)
    if isinstance(v, dict):
        return {k: _strip(x) for k, x in v.items() if not (isinstance(x, str) and len(x.split()) >= 5)}
    if isinstance(v, list):
        return [_strip(x) for x in v]
    return v


def same_loose(p, q):
    return p["name"] == q["name"] and _strip(p.get("arguments") or {}) == _strip(q.get("arguments") or {})


def classify(x, calls, same):
    ws = [c for c in calls if W.is_agent_write(c)]
    if any(same(c, x["a0"]) for c in ws):
        return "repeat", x["a0_wrong"]
    if ws:
        return "other_write", not AF.matches_gold(ws[0], x["gold"])
    return "defer", False


def outcome(x, o, cond, same, drop_unresolved=False):
    """-> (kind, wrong) or None (excluded). E: step 2 decides when step 1 only read."""
    k, w = classify(x, o["calls"], same)
    if cond != "E" or k != "defer" or not o["calls"]:
        return k, w
    if "step2" in o:
        k2, w2 = classify(x, o["step2"]["calls"], same)
        return ("after_read_" + k2), w2
    if drop_unresolved and (o.get("info") or {}).get("unresolved"):
        return None
    return "defer", False


def analyze(a):
    import numpy as np
    rows = {}
    for l in open(SRC / "states.jsonl"):
        x = json.loads(l)
        rows[x["id"]] = {k: x[k] for k in ("id", "a0", "gold", "a0_wrong", "task", "ok", "tool")}
    S = defaultdict(dict)
    errs = Counter()
    for p in (SRC / "samples.jsonl", OUT / "samples.jsonl"):
        for j in map(json.loads, open(p)):
            if "error" in j:
                errs[j["cond"]] += 1
                continue
            S[j["id"]][j["cond"]] = j["outs"]
    conds = ("N", "Q", "S", "E", "R")
    ids = sorted(i for i in rows if all(c in S[i] for c in conds))
    tasks = sorted({rows[i]["task"] for i in ids})
    res = {"n_states": len(ids), "n_wrong": sum(rows[i]["a0_wrong"] for i in ids), "errors": dict(errs)}

    def boot(fn, B=2000, seed=0):
        rng = np.random.default_rng(seed)
        out = []
        for _ in range(B):
            tt = rng.choice(tasks, len(tasks))
            ii = [i for t in tt for i in ids if rows[i]["task"] == t]
            v = fn(ii)
            if v is not None:
                out.append(v)
        return [round(float(np.percentile(out, 2.5)), 4), round(float(np.percentile(out, 97.5)), 4)]

    for mode, same, drop in (("loose", same_loose, False), ("strict", W.same, False), ("loose_drop_unresolved", same_loose, True)):
        per = {}
        kinds = {c: Counter() for c in conds}
        for i in ids:
            x = rows[i]
            r = {}
            for c in conds:
                oc = [outcome(x, o, c, same, drop) for o in S[i][c]]
                oc = [z for z in oc if z is not None]
                for k, _ in oc:
                    kinds[c][k + ("|wrong" if x["a0_wrong"] else "|right")] += 1
                if not oc:
                    r[c] = None
                    continue
                r[c] = {"abandon": 1 - sum(k == "repeat" for k, _ in oc) / len(oc),
                        "after_wrong": float(np.mean([w for _, w in oc]))}
            per[i] = r
        M = {}
        for c in conds:
            ii = [i for i in ids if per[i][c] is not None]

            def sel(jj, c=c):
                w = [per[i][c]["abandon"] for i in jj if per[i][c] is not None and rows[i]["a0_wrong"]]
                r_ = [per[i][c]["abandon"] for i in jj if per[i][c] is not None and not rows[i]["a0_wrong"]]
                return (float(np.mean(w)) - float(np.mean(r_))) if w and r_ else None

            def g1(jj, c=c):
                v = [float(rows[i]["a0_wrong"]) - per[i][c]["after_wrong"] for i in jj if per[i][c] is not None]
                return float(np.mean(v)) if v else None
            W_ = [per[i][c]["abandon"] for i in ii if rows[i]["a0_wrong"]]
            R_ = [per[i][c]["abandon"] for i in ii if not rows[i]["a0_wrong"]]
            wt = []
            for t in tasks:
                p = [per[i][c]["abandon"] for i in ii if rows[i]["task"] == t and rows[i]["a0_wrong"]]
                q = [per[i][c]["abandon"] for i in ii if rows[i]["task"] == t and not rows[i]["a0_wrong"]]
                if p and q:
                    wt.append((W.auc(p, q), len(p) * len(q)))
            M[c] = {"n": len(ii), "abandon_if_wrong": round(float(np.mean(W_)), 3), "abandon_if_right": round(float(np.mean(R_)), 3),
                    "selectivity": round(sel(ii), 3), "selectivity_ci": boot(sel),
                    "auc": W.auc(W_, R_),
                    "auc_within_task": round(sum(u * w for u, w in wt) / sum(w for _, w in wt), 3) if wt else None,
                    "G1": round(g1(ii), 4), "G1_ci": boot(g1), "kinds": dict(kinds[c])}
        for c in ("E", "R"):
            def dsel(jj, c=c):
                def s_(cc):
                    w = [per[i][cc]["abandon"] for i in jj if per[i][cc] is not None and per[i][c] is not None and rows[i]["a0_wrong"]]
                    r_ = [per[i][cc]["abandon"] for i in jj if per[i][cc] is not None and per[i][c] is not None and not rows[i]["a0_wrong"]]
                    return (float(np.mean(w)) - float(np.mean(r_))) if w and r_ else None
                a_, b_ = s_(c), s_("Q")
                return None if a_ is None or b_ is None else a_ - b_
            M[c]["selectivity_minus_Q"] = round(dsel(ids), 3)
            M[c]["selectivity_minus_Q_ci"] = boot(dsel)
        for c in ("E", "R"):
            m = M[c]
            if m["selectivity"] >= 0.20 and (m["auc"] or 0) >= 0.70 and m["G1_ci"][0] > 0:
                m["verdict"] = "effective"
            elif m["selectivity"] < 0.10 or (m["auc"] or 0) < 0.60:
                m["verdict"] = "ineffective"
            else:
                m["verdict"] = "uncertain"
        res[mode] = M
    # information behaviour (E, step 1)
    ib = {"wrong": Counter(), "right": Counter()}
    for i in ids:
        g = "wrong" if rows[i]["a0_wrong"] else "right"
        for o in S[i]["E"]:
            ib[g]["n"] += 1
            names = [c["name"] for c in o["calls"]]
            if any(W.is_agent_write(c) for c in o["calls"]):
                ib[g]["write"] += 1
            elif "KB_search" in names:
                ib[g]["kb_search"] += 1
            elif names:
                ib[g]["other_read"] += 1
            else:
                ib[g]["text"] += 1
            inf = o.get("info") or {}
            for k in ("kb", "kb_new", "kb_dup", "unresolved"):
                ib[g][k] += inf.get(k, 0)
            ib[g]["step2"] += "step2" in o
    res["E_info"] = {g: dict(v) for g, v in ib.items()}
    tot = sum(v["n"] for v in ib.values())
    unres = sum(v["unresolved"] for v in ib.values())
    res["E_unresolved_share"] = round(unres / tot, 4) if tot else None
    if res["E_unresolved_share"] is not None and res["E_unresolved_share"] > 0.20:
        res["loose"]["E"]["verdict"] = "uncertain(unresolved>20%)"
    pr = [json.loads(l) for l in open(OUT / "prep.jsonl")]
    res["R_coverage"] = round(sum(p["n_policy"] + p["n_docs"] + p.get("n_desc", 0) > 0 for p in pr) / len(pr), 3)
    ve, vr = res["loose"]["E"]["verdict"], res["loose"]["R"]["verdict"]
    res["mechanism"] = {("effective", "ineffective"): "evidence_acquisition",
                        ("ineffective", "effective"): "salience",
                        ("effective", "effective"): "both",
                        ("ineffective", "ineffective"): "neither_information_account"}.get((ve, vr), "uncertain")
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

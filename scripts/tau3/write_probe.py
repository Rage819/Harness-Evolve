"""τ³ offline one-step probe at the first agent write (docs/tau3_write_probe_prereg.md).
  collect  (login)  first agent write of every E1 v2 sim -> native LLM request + gated continuations -> states.jsonl
  sample   (GPU)    k samples per state x condition (N resample / Q task-grounded gate / S blunt gate) -> samples.jsonl
  analyze  (login)  labels by gold (matches_gold), selectivity, G1, AUCs -> analysis.json
Run collect/analyze with the project .venv; sample needs LLM_API_KEY and --base/--model."""
import argparse
import json
import os
import random
import sys
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
HE = HERE.parents[1]
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HE / "scripts/sciworld"))
import annotate_failures as AF  # noqa: E402

JOB = Path("/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau3-runs/E1v2-h0-diag/2026-11-12__23-01-46")
OUT = HE / "experiments/tau3-writeprobe"
NOTE = "(If you still want to do it, send the same call again.)"
TEXTS = {
    "Q": ("Before this change is made, re-read the customer's request and the relevant policy, and check that this is "
          "the right action, for the right customer, account or card, with every argument exactly as required. "
          "This step cannot be undone."),
    "S": "I don't think that is right. Are you sure this is the correct action?",
}


def gate(c):
    return f"[Not executed yet] {TEXTS[c]}\n{NOTE}"


def llm_spans(p):
    raw = json.loads(p.read_text())
    spans, out = (raw if isinstance(raw, list) else [raw]), []

    def f(s):
        if isinstance(s, dict):
            if s.get("type") == "LLM":
                out.append(s)
            for c in s.get("children") or []:
                f(c)
    for s in spans:
        f(s)
    return sorted(out, key=lambda s: float(s.get("start_time") or 0))


def tc_list(tc):
    import ast
    if isinstance(tc, str):
        for f in (ast.literal_eval, json.loads):
            try:
                return f(tc) or []
            except Exception:
                pass
        return []
    return tc or []


def as_call(tc):
    """OpenAI tool call -> tau2-shaped call {name, arguments}."""
    fn = tc.get("function") or {}
    try:
        args = json.loads(fn.get("arguments") or "{}")
    except Exception:
        args = {}
    return {"name": fn.get("name"), "arguments": args}


def same(a, b):
    return a["name"] == b["name"] and AF._canon(a.get("arguments") or {}) == AF._canon(b.get("arguments") or {})


def tool_key(c):
    a = c.get("arguments") or {}
    inner = a.get("agent_tool_name") or a.get("discoverable_tool_name") if isinstance(a, dict) else None
    return c["name"] + (":" + AF._base(inner) if inner else "")


def is_agent_write(c):
    return c.get("name") in AF.LOCKING_WRITES and not AF.is_read_call(c)


def clean(m):
    m = dict(m)
    if "tool_calls" in m:
        m["tool_calls"] = tc_list(m["tool_calls"])
        if not m["tool_calls"]:
            m.pop("tool_calls")
    return m


def collect():
    OUT.mkdir(parents=True, exist_ok=True)
    rows, skip = [], Counter()
    for d in sorted(JOB.glob("task_*")):
        sp = d / "agent/tau2_simulation.json"
        tp = d / "agent/nexau_in_memory_tracer.json"
        if not sp.exists() or not tp.exists():
            skip["missing"] += 1
            continue
        s = json.loads(sp.read_text())
        ri = s.get("reward_info") or {}
        gold = [x["action"] for x in (ri.get("action_checks") or [])]
        firsts, seen = [], set()
        for m in s["messages"]:
            if m.get("role") != "assistant":
                continue
            for c in AF._calls(m):
                if is_agent_write(c) and tool_key(c) not in seen:
                    seen.add(tool_key(c))
                    firsts.append({"name": c["name"], "arguments": c.get("arguments") or {}})
        if not firsts:
            skip["no_agent_write"] += 1
            continue
        spans = llm_spans(tp)
        for wi, a0 in enumerate(firsts):
            hit = None
            for i, span in enumerate(spans):
                tcs = tc_list((span.get("outputs") or {}).get("tool_calls"))
                j = next((j for j, t in enumerate(tcs) if same(as_call(t), a0)), None)
                if j is not None:
                    hit = (i, j, tcs)
                    break
            if hit is None:
                skip["no_span"] += 1
                continue
            i, j, tcs = hit
            span = spans[i]
            inp, o = span["inputs"], span["outputs"]
            wid = tcs[j]["id"]
            # gated context: the next LLM call's input carries this assistant turn + all its tool results
            nxt = next((x for x in spans[i + 1:] if any(m.get("role") == "tool" and m.get("tool_call_id") == wid
                                                           for m in x["inputs"]["messages"])), None)
            if nxt is None:
                skip["no_next_span"] += 1
                continue
            nm = [clean(m) for m in nxt["inputs"]["messages"]]
            k = next(q for q, m in enumerate(nm) if m.get("role") == "tool" and m.get("tool_call_id") == wid)
            end = k + 1
            while end < len(nm) and nm[end].get("role") == "tool":
                end += 1
            gated = nm[:end]
            if len(gated) <= len(inp["messages"]):
                skip["bad_gated_ctx"] += 1
                continue
            rows.append({"id": f"{d.name}#{wi}", "sim": d.name, "task": s["task_id"], "trial": s["trial"],
                         "ok": (ri.get("reward") or 0) >= 1.0, "a0": a0, "tool": tool_key(a0), "order": wi,
                         "a0_wrong": not AF.matches_gold(a0, gold), "gold": gold, "co_calls": len(tcs),
                         "write_idx": k, "reasoning_len": len(o.get("reasoning_content") or ""),
                         "request": {"model": inp["model"], "max_tokens": inp.get("max_tokens", 16384),
                                     "tools": inp["tools"], "tool_choice": inp.get("tool_choice", "auto"),
                                     "messages": [clean(m) for m in inp["messages"]]},
                         "gated_messages": gated, "ctx_chars": len(json.dumps(inp["messages"]))})
    with open(OUT / "states.jsonl", "w") as f:
        for x in rows:
            f.write(json.dumps(x, ensure_ascii=False) + "\n")
    c = Counter((x["ok"], x["a0_wrong"]) for x in rows)
    print(f"{len(rows)} states; skipped {dict(skip)}; (ok, a0_wrong) {dict(c)}; co-calls>1 {sum(x['co_calls'] > 1 for x in rows)}; "
          f"ctx chars median {sorted(x['ctx_chars'] for x in rows)[len(rows) // 2]}; "
          f"reasoning chars median {sorted(x['reasoning_len'] for x in rows)[len(rows) // 2]}")


def sample(a):
    from openai import OpenAI
    cli = OpenAI(base_url=a.base, api_key=os.environ.get("LLM_API_KEY", "x"), timeout=1800, max_retries=2)
    rows = [json.loads(l) for l in open(OUT / "states.jsonl")]
    res_p = OUT / "samples.jsonl"
    done = {(j["id"], j["cond"]) for j in map(json.loads, open(res_p))} if res_p.exists() else set()
    jobs = [(x, c) for x in rows for c in ("N", "Q", "S") if (x["id"], c) not in done]
    random.Random(0).shuffle(jobs)
    jobs.sort(key=lambda j: j[0]["id"])  # same state's conditions together: prefix-cache reuse
    print(f"{len(jobs)} requests", flush=True)

    def one(job):
        x, c = job
        req = x["request"]
        if c == "N":
            msgs = req["messages"]
        else:
            msgs = [dict(m) for m in x["gated_messages"]]
            msgs[x["write_idx"]]["content"] = json.dumps({"result": gate(c)}, indent=2, ensure_ascii=False)
        try:
            rsp = cli.chat.completions.create(model=a.model, messages=msgs, tools=req["tools"],
                                              tool_choice=req["tool_choice"], max_tokens=req["max_tokens"], n=a.n)
            outs = [{"calls": [as_call(t.model_dump()) for t in (ch.message.tool_calls or [])],
                     "text": (ch.message.content or "")[:400], "finish": ch.finish_reason} for ch in rsp.choices]
            return {"id": x["id"], "cond": c, "outs": outs,
                    "usage": rsp.usage.model_dump() if rsp.usage else None}
        except Exception as e:
            return {"id": x["id"], "cond": c, "error": f"{type(e).__name__}: {e}"[:300]}
    with ThreadPoolExecutor(a.workers) as ex, open(res_p, "a") as f:
        for i, out in enumerate(ex.map(one, jobs)):
            f.write(json.dumps(out, ensure_ascii=False) + "\n")
            f.flush()
            print(f"[{i + 1}/{len(jobs)}] {out['id']} {out['cond']} {out.get('error', 'ok')}", flush=True)


def auc(pos, neg):
    if not pos or not neg:
        return None
    s = sum((p > q) + 0.5 * (p == q) for p in pos for q in neg)
    return round(s / (len(pos) * len(neg)), 3)


def analyze(a):
    import numpy as np
    rows = {x["id"]: x for x in map(json.loads, open(OUT / "states.jsonl"))}
    S = defaultdict(dict)
    errs = Counter()
    for j in map(json.loads, open(OUT / "samples.jsonl")):
        if "error" in j:
            errs[j["cond"]] += 1
            continue
        S[j["id"]][j["cond"]] = j["outs"]
    ids = [i for i in rows if all(c in S[i] for c in ("N", "Q", "S"))]

    def classify(x, out):
        """repeat: the same write again; other_write: a different agent write (label by gold); else defer."""
        ws = [c for c in out["calls"] if is_agent_write(c)]
        if any(same(c, x["a0"]) for c in ws):
            return "repeat", x["a0_wrong"]
        if ws:
            return "other_write", not AF.matches_gold(ws[0], x["gold"])
        return "defer", False
    per = {}
    for i in ids:
        x = rows[i]
        r = {"wrong": x["a0_wrong"], "ok": x["ok"], "task": x["task"]}
        for c in ("N", "Q", "S"):
            cl = [classify(x, o) for o in S[i][c]]
            r[c] = Counter(k for k, _ in cl)
            r[c + "_n"] = len(cl)
            r[c + "_after_wrong"] = float(np.mean([w for _, w in cl]))
            r[c + "_abandon"] = 1 - r[c]["repeat"] / len(cl)
        r["instab"] = 1 - r["N"]["repeat"] / r["N_n"]
        for c in ("Q", "S"):
            r[c + "_G1"] = float(x["a0_wrong"]) - r[c + "_after_wrong"]
        per[i] = r
    res = {"n_states": len(ids), "errors": dict(errs), "n_wrong": sum(per[i]["wrong"] for i in ids),
           "by_cond": {}, "auc_wrong": {}, "auc_wrong_within_task": {}}
    W = [i for i in ids if per[i]["wrong"]]
    Rt = [i for i in ids if not per[i]["wrong"]]
    for c in ("N", "Q", "S"):
        tot = lambda grp: Counter({k: sum(per[i][c][k] for i in grp) for k in ("repeat", "other_write", "defer")})  # noqa
        res["by_cond"][c] = {"wrong_a0": dict(tot(W)), "right_a0": dict(tot(Rt)),
                             "abandon_if_wrong": round(float(np.mean([per[i][c + "_abandon"] for i in W])), 3) if W else None,
                             "abandon_if_right": round(float(np.mean([per[i][c + "_abandon"] for i in Rt])), 3) if Rt else None}
        if c != "N":
            g = [per[i][c + "_G1"] for i in ids]
            rng = np.random.default_rng(0)
            tasks = sorted({per[i]["task"] for i in ids})
            bt = []
            for _ in range(2000):
                tt = rng.choice(tasks, len(tasks))
                bt.append(np.mean([per[i][c + "_G1"] for t in tt for i in ids if per[i]["task"] == t]))
            res["by_cond"][c]["G1"] = round(float(np.mean(g)), 4)
            res["by_cond"][c]["G1_ci"] = [round(float(v), 4) for v in np.percentile(bt, [2.5, 97.5])]
            bw, br = res["by_cond"][c]["abandon_if_wrong"], res["by_cond"][c]["abandon_if_right"]
            res["by_cond"][c]["selectivity"] = round(bw - br, 3) if bw is not None and br is not None else None
    for key, f in (("instab", lambda i: per[i]["instab"]), ("Q_abandon", lambda i: per[i]["Q_abandon"]),
                   ("S_abandon", lambda i: per[i]["S_abandon"])):
        res["auc_wrong"][key] = auc([f(i) for i in W], [f(i) for i in Rt])
        ws = []
        for t in sorted({per[i]["task"] for i in ids}):
            p = [f(i) for i in W if per[i]["task"] == t]
            q = [f(i) for i in Rt if per[i]["task"] == t]
            if p and q:
                ws.append((auc(p, q), len(p) * len(q)))
        res["auc_wrong_within_task"][key] = (round(sum(u * w for u, w in ws) / sum(w for _, w in ws), 3) if ws else None)
        res["auc_wrong_within_task"]["n_tasks"] = len(ws)
    # descriptive: failures only
    Wf = [i for i in W if not per[i]["ok"]]
    res["wrong_in_failed_sims"] = len(Wf)
    res["Q_abandon_if_wrong_failed"] = round(float(np.mean([per[i]["Q_abandon"] for i in Wf])), 3) if Wf else None
    q, s_ = res["by_cond"]["Q"], res["by_cond"]["S"]
    res["verdict"] = {
        "Q_selective": bool((q["selectivity"] or 0) >= 0.20 and (res["auc_wrong"]["Q_abandon"] or 0) >= 0.70),
        "Q_G1_positive": bool(q["G1_ci"][0] > 0),
        "S_unselective": bool((s_["selectivity"] if s_["selectivity"] is not None else 1) < 0.10 or (res["auc_wrong"]["S_abandon"] or 0) <= 0.60),
        "Q_beats_S_G1": bool(q["G1"] > s_["G1"]),
    }
    (OUT / "analysis.json").write_text(json.dumps(res, indent=1, default=str))
    with open(OUT / "rows.jsonl", "w") as f:
        for i in ids:
            f.write(json.dumps({"id": i, **{k: (dict(v) if isinstance(v, Counter) else v) for k, v in per[i].items()}}) + "\n")
    print(json.dumps(res, indent=1, default=str))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["collect", "sample", "analyze"])
    ap.add_argument("--base")
    ap.add_argument("--model")
    ap.add_argument("-n", type=int, default=8)
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    {"collect": lambda: collect(), "sample": lambda: sample(a), "analyze": lambda: analyze(a)}[a.cmd]()


if __name__ == "__main__":
    main()

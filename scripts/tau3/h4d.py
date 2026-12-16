"""H4-0 addendum (d): multi-cluster dossier (docs/tau3_H4_prereg_draft.md run log). Same frame/menu as arms a and c,
no constraints or checks. 3 clusters: open_bank, debit dispute, pay_credit_card.
  python h4d.py dossier          # $0 -> experiments/tau3-H4/dossier_d.{json,txt}
  python h4d.py propose --n 10   # Sonnet 5.5 (needs .env) -> proposals_d.jsonl
  python h4d.py code             # Haiku: trigger for targeted_note + family -> codes_d.jsonl
  python h4d.py analyze          # -> analysis_d.json"""
import argparse, json, random, re, sys
from collections import Counter, defaultdict
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import arg_replace as AR  # noqa: E402
import core_P as C  # noqa: E402
import h3c as H  # noqa: E402
import h4  # noqa: E402
import tau3_labels as L  # noqa: E402
OUT = h4.OUT
RUN = Path("/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau3-runs/E1v2-h0-diag/2026-11-12__23-01-46")
CLUSTERS = ["open_bank_account_4821", "file_debit_card_transaction_dispute_6281", "pay_credit_card_from_checking_9182"]
SEED = 20261122


def dossier(_a=None):
    from rank_bm25 import BM25Okapi
    from tau2.registry import registry
    env_c = registry.get_env_constructor("banking_knowledge")
    tasks = {t["id"]: t for t in json.load(open(L.KB_DIR / "tasks.json"))}
    diag = set(open(HE_ / "experiments/tau3-split/diagnostic_tasks.txt").read().split())
    ov = json.load(open(HE_ / "experiments/tau3-forkfix/E1v2-h0-orig_override.json"))
    docs = [json.load(open(f)) for f in sorted(h4.DOCS.glob("*.json"))]
    bm = BM25Okapi([(d["title"] + " " + d["content"]).lower().split() for d in docs])
    per = defaultdict(list)   # tool -> [(traj, msgs, idx, call, changed_fields)]
    for d in sorted(RUN.glob("task_*")):
        s = json.load(open(d / "agent/tau2_simulation.json")); s = s["simulations"][0] if "simulations" in s else s
        if s["task_id"] not in diag:
            continue
        ok = bool(ov[d.name]) if isinstance(ov.get(d.name), (bool, int, float)) else ((s.get("reward_info") or {}).get("reward") or 0) >= 1
        if ok:
            continue
        t = tasks[s["task_id"]]; env = L._env(t, env_c); seen = set()
        msgs = s["messages"]
        for i, m in enumerate(msgs):
            if m.get("role") not in ("assistant", "user"):
                continue
            for tc in m.get("tool_calls") or []:
                n, a, req = tc["name"], tc.get("arguments") or {}, tc.get("requestor", m["role"])
                if n == "KB_search":
                    continue
                inner = AR.R.inner_tool(n, a)
                if req == "assistant" and n == "call_discoverable_agent_tool" and inner in CLUSTERS and inner not in seen:
                    seen.add(inner)
                    _, rec = AR.decide(n, a, L.dbdump(env), t, env_c)
                    per[inner].append((d.name, msgs, i, tc, rec.get("changed_fields") or [], bool(rec.get("replaced"))))
                L._apply(env, n, a, req)
    rng = random.Random(SEED)
    blocks, stats = [], {}
    for tool in CLUSTERS:
        rows = per[tool]
        n_ch = sum(1 for r in rows if r[4]); fields = Counter(f for r in rows for f in r[4])
        stats[tool] = {"n_failing_calls": len(rows), "n_changed": n_ch, "fields": dict(fields)}
        order = rows[:]; rng.shuffle(order)
        pick, seen_t = [], set()
        for r in order:
            if r[0].split("__")[0] not in seen_t:
                pick.append(r); seen_t.add(r[0].split("__")[0])
        for r in order:
            if len(pick) >= 3:
                break
            if r not in pick:
                pick.append(r)
        pick = pick[:3]
        items = []
        for traj, msgs, idx, call, chf, rep in pick:
            users = [k for k, m in enumerate(msgs[:idx]) if m.get("role") == "user" and h4._txt(m)]
            start = users[-1] if users else 0
            lines = []
            for m in msgs[start:idx]:
                role = m.get("role")
                if role == "user" and h4._txt(m):
                    lines.append(f"CUSTOMER: {h4._txt(m)[:900]}")
                elif role == "assistant" and h4._txt(m):
                    lines.append(f"AGENT: {h4._txt(m)[:500]}")
                elif role == "assistant":
                    for tc in m.get("tool_calls") or []:
                        lines.append(f"AGENT CALLS {tc['name']}({json.dumps(tc.get('arguments'), ensure_ascii=False)[:200]})")
                elif role == "tool":
                    lines.append(f"TOOL RESULT: {h4._txt(m)[:150]}")
            if len(lines) > 16:
                lines = lines[:2] + [f"... ({len(lines) - 14} lines omitted) ..."] + lines[-12:]
            args = call.get("arguments") or {}
            lines.append(f"PENDING CALL: {call['name']}({json.dumps(args, ensure_ascii=False)[:500]})")
            label = (f"the {', '.join(chf)} argument(s) are wrong (the effect does not match the correct outcome)" if chf else
                     "the arguments of this call match the correct action; the conversation failed elsewhere")
            ia = AR.inner_args(call["name"], args)
            q = (" ".join(str(v) for v in ia.values()) + " " + tool.rsplit("_", 1)[0].replace("_", " ") + " policy requirements").lower().split()
            sc = bm.get_scores(q)
            top = sorted(range(len(docs)), key=lambda j: -sc[j])[:3]
            kb = [f"[{docs[j]['id']}] {docs[j]['title']}\n{docs[j]['content'][:500]}" for j in top]
            items.append({"traj": traj, "msg": idx, "excerpt": "\n".join(lines), "label": label, "kb": kb})
        st = stats[tool]
        head = (f"COMMIT POINT: call_discoverable_agent_tool with agent_tool_name \"{tool}\" (an irreversible write).\n"
                f"Database-effect labels of the failing conversations: in {st['n_changed']} of {st['n_failing_calls']} such calls "
                f"an argument was wrong ({', '.join(f'{k} {v}' for k, v in st['fields'].items()) or 'none'}); in the others the "
                f"arguments matched the correct action and the conversation failed elsewhere. Replacing the call's arguments with "
                f"the correct ones would change the call in {st['n_changed']} of {st['n_failing_calls']} failing conversations.")
        body = [head] + [f"--- sample {tool[:12]}-S{j + 1} ---\n{it['excerpt']}\nLABEL: {it['label']}\nKB PASSAGES:\n" +
                         "\n---\n".join(it["kb"]) for j, it in enumerate(items)]
        blocks.append({"tool": tool, "items": items, "stats": st, "text": "\n\n".join(body)})
    rng2 = random.Random(SEED); rng2.shuffle(blocks)
    txt = ("CASE FILES FOR SEVERAL COMMIT POINTS.\nIn the evaluation, the following irreversible write calls are points "
           "where failing conversations went wrong. For each, below are labels of the failing calls and samples: the "
           "conversation just before the call, the pending call, its label, and the 3 most relevant knowledge-base passages.\n\n"
           + "\n\n".join(f"===== CASE FILE {k + 1} =====\n{b['text']}" for k, b in enumerate(blocks)))
    (OUT / "dossier_d.json").write_text(json.dumps({"order": [b["tool"] for b in blocks], "stats": stats,
                                                    "chars": {b["tool"]: len(b["text"]) for b in blocks},
                                                    "items": {b["tool"]: b["items"] for b in blocks}}, indent=1, ensure_ascii=False))
    (OUT / "dossier_d.txt").write_text(txt)
    print({"order": [b["tool"] for b in blocks], "stats": stats, "chars": {b["tool"]: len(b["text"]) for b in blocks}, "total": len(txt)})


HE_ = HERE.parents[1]


def prompt_d():
    base = h4.prompt_a()
    d = (OUT / "dossier_d.txt").read_text()
    i = base.index("Question: propose")
    return base[:i] + d + "\n\n" + base[i:]


def propose(a):
    from loop_story3 import call
    from loop_story_probe import parse
    p = OUT / "proposals_d.jsonl"
    done = sum(1 for _ in open(p)) if p.exists() else 0
    with open(p, "a") as f:
        for i in range(done, a.n):
            text, usage = call(prompt_d(), H.PROPOSER)
            f.write(json.dumps({"arm": "d", "i": i, "parsed": parse(text), "raw": text, "usage": [usage]}, ensure_ascii=False) + "\n")
            f.flush(); print("d", i, flush=True)


def code(_a):
    from loop_story3 import call
    from loop_story_probe import parse
    rows = [json.loads(l) for l in open(OUT / "proposals_d.jsonl")]
    p = OUT / "codes_d.jsonl"
    done = {json.loads(l)["idx"] for l in open(p)} if p.exists() else set()
    order = list(range(len(rows))); random.Random(SEED).shuffle(order)
    with open(p, "a") as f:
        for idx in order:
            if idx in done:
                continue
            x = rows[idx]["parsed"] or {}
            impl = json.dumps(x.get("implementation"), ensure_ascii=False)[:4000]
            t, u1 = call(C.CODER.format(form=x.get("form"), impl=impl), H.CODER_MODEL)
            rec = {"idx": idx, "family": (parse(t) or {}).get("family"), "usage": [u1]}
            if x.get("form") == "targeted_note":
                t2, u2 = call(H.TRIG_CODER.format(form=x.get("form"), impl=impl), H.CODER_MODEL)
                rec["trigger_code"] = parse(t2); rec["usage"].append(u2)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n"); f.flush()


def cluster_label(x, spec, rr):
    if rr is not None and rr >= 0.99:
        return "global", []
    text = json.dumps(x.get("implementation"), ensure_ascii=False) + json.dumps(spec, ensure_ascii=False)
    hit = [t for t in CLUSTERS if t in text]
    impl = x.get("implementation") or {}
    if x.get("form") in ("write_gate", "derived_action_gate") and not impl.get("tools"):
        return "global", hit
    if isinstance(spec, dict) and spec.get("tool_class") == "write" and not spec.get("inner_tool"):
        return "global", hit
    if len(hit) >= 2 or (impl.get("tools") and len(impl["tools"]) >= 2):
        return "multi", hit
    if len(hit) == 1:
        return "single", hit
    return "other", hit


def analyze(_a):
    import numpy as np
    sims = H.pool()
    rows = [json.loads(l) for l in open(OUT / "proposals_d.jsonl")]
    codes = {json.loads(l)["idx"]: json.loads(l) for l in open(OUT / "codes_d.jsonl")}
    per = []
    for idx, r in enumerate(rows):
        x = r["parsed"] or {}
        spec = H.proposal_trigger(x, codes.get(idx))
        rr = None if spec is None else round(sum(H.fires_any(spec, s) for s in sims) / len(sims), 4)
        lab, hit = cluster_label(x, spec, rr)
        per.append({"idx": idx, "form": x.get("form"), "tools": (x.get("implementation") or {}).get("tools"), "r": rr,
                    "cluster": lab, "tools_named": hit, "family": (codes.get(idx) or {}).get("family"), "trigger": spec,
                    "rationale": (x.get("rationale") or "")[:300]})
    A = json.load(open(OUT / "analysis.json"))
    ra = [p["r"] for p in A["per"] if p["arm"] == "a" and p["r"] is not None]
    rd = [p["r"] for p in per if p["r"] is not None]
    rng = np.random.default_rng(20261121)
    boots = [np.median(rng.choice(ra, len(ra))) - np.median(rng.choice(rd, len(rd))) for _ in range(20000)]
    single = sum(1 for p in per if p["cluster"] == "single")
    U = [u for r in rows for u in r["usage"]]; CU = [u for l in open(OUT / "codes_d.jsonl") for u in json.loads(l)["usage"]]
    cost = sum(u["input_tokens"] for u in U) * 2e-6 + sum(u["output_tokens"] for u in U) * 10e-6 + \
        sum(u["input_tokens"] for u in CU) * 1e-6 + sum(u["output_tokens"] for u in CU) * 5e-6
    res = {"median_r": {"a": float(np.median(ra)), "d": float(np.median(rd))}, "mean_r_d": round(float(np.mean(rd)), 4),
           "diff_a_minus_d": float(np.median(ra) - np.median(rd)), "one_sided_95_lower": float(np.percentile(boots, 5)),
           "single_cluster_share": round(single / len(per), 3), "clusters": dict(Counter(p["cluster"] for p in per)),
           "tools_chosen": dict(Counter(t for p in per for t in p["tools_named"])), "forms": dict(Counter(p["form"] for p in per)),
           "families": dict(Counter(p["family"] for p in per)),
           "supported": bool(np.percentile(boots, 5) > 0 and single / len(per) >= 0.5), "api_cost": round(cost, 3), "per": per}
    (OUT / "analysis_d.json").write_text(json.dumps(res, indent=1, default=str, ensure_ascii=False))
    print(json.dumps({k: v for k, v in res.items() if k != "per"}, indent=1))
    for p in per:
        print(p["idx"], p["form"], p["cluster"], p["r"], p["tools_named"], "|", p["rationale"][:150])


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("cmd"); ap.add_argument("--n", type=int, default=10)
    a = ap.parse_args()
    {"dossier": dossier, "propose": propose, "code": code, "analyze": analyze}[a.cmd](a)

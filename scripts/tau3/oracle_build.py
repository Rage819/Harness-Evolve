"""Oracle decision-point probe (docs/tau3_oracle_probe_prereg.md): states, oracle hints, branch tasks, native seeds.
No LLM calls.

    $TAU/.venv/bin/python scripts/tau3/oracle_build.py prep     -> experiments/tau3-oracle/prep.jsonl (all pool states)
    $VLLM_ENV/bin/python  scripts/tau3/oracle_build.py tokens   -> tokens.json (executor tokenizer, chat template)
    $TAU/.venv/bin/python scripts/tau3/oracle_build.py build    -> states.json, hints.json, dryrun.json,
                                                                   run/{bt,seeds}_{OE,OA}.json

States: A2 bridge gated-write states, unified DB labels (tau3_labels). Failed group = first DB-WRONG gated write of
each failed trajectory, task-stratified round robin (seed 20261120), 20 states; success group = RIGHT gated writes on
successful trajectories that already have nsfix A0 (A0_native_merged.json), seed 20261121, 10 states (E arm only).
Hint: the gold actions whose touched rows still differ from the gold DB after replaying the prefix (in gold order,
full arguments) + up to 2 KB paragraphs per action, found by exact (case-insensitive) match of its categorical string
argument values, ties broken by BM25 (query = tool name + value). Appended to the last native tool result (all
prefixes end with a tool result). Arm OE = hint, arm OA = same seed without hint (failed group only; the success
group reuses the nsfix A0). States whose prefix + hint + max_tokens exceeds the context limit are 'not runnable' and
replaced in the same seeded order (same task first, else the next in round-robin order).
"""
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import native_seed as N  # noqa: E402
import tau3_labels as L  # noqa: E402

HE = HERE.parents[1]
OUT = HE / "experiments/tau3-oracle"
KB = Path("/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau2-bench/data/tau2/domains/banking_knowledge")
TOK = "/home/users/astar/cfar/yux/data/harness-evolve/models/Qwen3.8-27B"
CTX = 262_144
K = 2
N_F, N_S = 20, 10
SKIP_KEYS = {"agent_tool_name", "discoverable_tool_name", "user_id", "customer_name", "name", "email", "address",
             "phone_number", "date_of_birth", "summary"}


def tname(n, a):
    return a.get("agent_tool_name") or a.get("discoverable_tool_name") or n


def inner(a):
    x = a.get("arguments")
    if isinstance(x, str):
        try:
            return json.loads(x)
        except Exception:
            return {}
    return x if isinstance(x, dict) else {}


def call_key(n, a):
    if n == "call_discoverable_agent_tool":
        return (a.get("agent_tool_name"), json.dumps(inner(a), sort_keys=True))
    return (n, json.dumps(a, sort_keys=True))


def strat_order(ids, seed):
    by = defaultdict(list)
    for i in ids:
        by[i.split("__")[0]].append(i)
    rng = random.Random(seed)
    ks = sorted(by)
    for k in ks:
        by[k].sort()
        rng.shuffle(by[k])
    rng.shuffle(ks)
    out = []
    while any(by[k] for k in ks):
        for k in ks:
            if by[k]:
                out.append(by[k].pop())
    return out


def pools():
    lab = {r["traj"]: r for r in json.load(open(HE / "experiments/tau3-v2/labels_E1v2-h0-diag.json"))}
    meta = json.load(open(HE / "experiments/tau3-A2bridge/meta.json"))
    lbl = {}
    for x in meta:
        traj = x["branch_id"].rsplit("__w", 1)[0]
        k = call_key(x["a0"]["name"], x["a0"]["arguments"])
        m = [c["label"] for c in lab[traj]["calls"] if c["name"] != "KB_search"
             and call_key(c["name"], c.get("args") or {}) == k]
        lbl[x["branch_id"]] = m[0] if m else None
    by = defaultdict(list)
    for x in meta:
        traj, w = x["branch_id"].rsplit("__w", 1)
        by[traj].append((int(w), x["branch_id"], x["orig_ok"]))
    failed = []
    for traj, ws in by.items():
        ws.sort()
        if ws[0][2]:
            continue
        wr = [b for _, b, _ in ws if lbl[b] == "WRONG"]
        if wr:
            failed.append(wr[0])
    mg = json.load(open(HE / "experiments/tau3-A2bridge/A0_native_merged.json"))
    a0 = {r["state"] for r in mg["rows"]}
    mm = {x["branch_id"]: x for x in meta}
    succ = [s for s in a0 if mm[s]["orig_ok"] and lbl.get(s) == "RIGHT"]
    return strat_order(failed, 20261120), strat_order(succ, 20261121), mm, lbl, a0


def kb_docs():
    docs = []
    for p in sorted((KB / "documents").glob("*.json")):
        d = json.load(open(p))
        docs.append((d["id"], d.get("title") or "", d.get("content") or ""))
    return docs


def tok(s):
    return re.findall(r"[a-z0-9]+", s.lower())


def clauses(action, docs):
    from rank_bm25 import BM25Okapi
    name = tname(action["name"], action.get("arguments") or {})
    args = inner(action.get("arguments") or {}) if action["name"] == "call_discoverable_agent_tool" else (
        action.get("arguments") or {})
    vals = []
    for k, v in args.items():
        if k in SKIP_KEYS or not isinstance(v, str):
            continue
        v = v.strip()
        if not v or len(v) > 60 or re.fullmatch(r"[0-9a-f]{6,}|[a-z]{2}[0-9a-f]{6,}|[\d/\-:. ]+|\$?[\d,.]+", v.lower()):
            continue
        vals.append(v)
    out = []
    for v in vals:
        hit = [d for d in docs if v.lower() in (d[1] + "\n" + d[2]).lower()]
        if not hit:
            continue
        bm = BM25Okapi([tok(d[1] + " " + d[2]) for d in hit])
        sc = bm.get_scores(tok(name.replace("_", " ") + " " + v))
        best = max(range(len(hit)), key=lambda i: (sc[i], -i))
        did, title, content = hit[best]
        paras = re.split(r"\n\s*\n", content)
        para = next((p for p in paras if v.lower() in p.lower()), content)
        if len(para) > 800:
            j = para.lower().find(v.lower())
            s0 = max(0, j - 400)
            para = para[s0:s0 + 800]
        out.append({"value": v, "doc": did, "title": title, "text": para.strip()})
        if len(out) >= 2:
            break
    return vals, out


def remaining(task, hist, env_c):
    """Gold actions not yet realized in the prefix DB. Action i (touching rows R_i in the gold replay) counts as done
    when, for every row r in R_i, the prefix value of r equals its value in some gold state at or after action i
    (a later gold action may modify the same row, e.g. a deposit changes the balance of an account opened earlier)."""
    gold = (task.get("evaluation_criteria") or {}).get("actions") or []
    genv = L._env(task, env_c)
    touch, after = [], []
    for g in gold:
        b = L.dbdump(genv)
        L._apply(genv, g["name"], g.get("arguments") or {}, g.get("requestor", "assistant"))
        a = L.dbdump(genv)
        touch.append(L.diff(b, a))
        after.append(a)
    env = L._env(task, env_c)
    for m in hist:
        if m.get("role") not in ("assistant", "user"):
            continue
        for tc in m.get("tool_calls") or []:
            if tc["name"] == "KB_search":
                continue
            L._apply(env, tc["name"], tc.get("arguments") or {}, tc.get("requestor", m["role"]))
    P = L.dbdump(env)
    rem = []
    for i, g in enumerate(gold):
        if not touch[i]:
            continue
        done = all(P.get(r) in {after[j].get(r) for j in range(i, len(gold))} for r in touch[i])
        if not done:
            rem.append(g)
    return rem


def fmt_action(g):
    a = g.get("arguments") or {}
    who = "" if g.get("requestor", "assistant") == "assistant" else " (performed by the customer)"
    if g["name"] == "call_discoverable_agent_tool":
        return f"call_discoverable_agent_tool(agent_tool_name={a.get('agent_tool_name')!r}, arguments={json.dumps(inner(a), ensure_ascii=False)}){who}"
    return f"{g['name']}({json.dumps(a, ensure_ascii=False)}){who}"


def hint_text(rem, cl):
    lines = ["[Harness note — not from the customer] Verified guidance for this conversation. "
             "The remaining account actions required by bank policy are, in order:"]
    lines += [f"({i + 1}) {fmt_action(g)}" for i, g in enumerate(rem)] or ["(none) No further account action is required."]
    lines.append("Make only these account changes.")
    seen = set()
    pol = []
    for c in cl:
        if (c["doc"], c["text"]) in seen:
            continue
        seen.add((c["doc"], c["text"]))
        pol.append(f"\"{c['text']}\" ({c['doc']})")
    if pol:
        lines.append("Relevant policy text: " + " ".join(pol))
    return "\n".join(lines)


def with_hint(native, h):
    nat = json.loads(json.dumps(native))
    last = nat[-1]
    assert last["role"] == "tool", "prefix must end with a tool result"
    d = json.loads(last["content"])
    d["result"] = (d.get("result") or "") + "\n\n" + h
    last["content"] = json.dumps(d, indent=2, ensure_ascii=False)
    return nat


def ntokens(tk, req_sys, tools, native):
    msgs = [req_sys] + native
    try:
        ids = tk.apply_chat_template(msgs, tools=tools, tokenize=True, add_generation_prompt=True)
        return len(ids)
    except Exception:
        txt = json.dumps(msgs, ensure_ascii=False) + json.dumps(tools, ensure_ascii=False)
        return len(tk(txt)["input_ids"])


PREP = OUT / "prep.jsonl"
TOKS = OUT / "tokens.json"


def cmd_prep():
    """All pool states (tau2 venv): remaining gold actions, clauses, hint, native seeds."""
    from tau2.registry import registry
    env_c = registry.get_env_constructor("banking_knowledge")
    tasks = {t["id"]: t for t in json.load(open(KB / "tasks.json"))}
    bt_d = {t["id"]: t for t in json.load(open(HE / "experiments/tau3-A2bridge/bt_D.json"))}
    a0_bt = {t["id"]: t for t in json.load(open(HE / "experiments/tau3-nativeseed/run/bt_A0.json"))}
    a0_seeds = json.load(open(HE / "experiments/tau3-nativeseed/run/seeds_A0.json"))
    docs = kb_docs()
    f_order, s_order, mm, lbl, a0 = pools()
    OUT.mkdir(parents=True, exist_ok=True)
    with open(PREP, "w") as f:
        for group, order in (("failed", f_order), ("success", s_order)):
            for state in order:
                traj = state.rsplit("__w", 1)[0]
                task = tasks[mm[state]["task"]]
                if group == "success":
                    hist = a0_bt[f"{state}__k0"]["initial_state"]["message_history"]
                    nat = a0_seeds[f"{state}__k0"]["native"]
                    moved = 0
                else:
                    # same rule as pc_build.py: if the cut sits inside a parallel tool-call batch, move it back to
                    # the start of that batch (at most 12 messages)
                    msgs = N.orig_msgs(traj)
                    reqs = N.requests(N.ORIG / traj)
                    n0 = n = len(bt_d[state]["initial_state"]["message_history"])
                    nat = N.native_prefix(reqs, msgs, n)
                    while nat is None and n > 0 and msgs[n - 1].get("role") in ("assistant", "tool") and n0 - n < 12:
                        n -= 1
                        nat = N.native_prefix(reqs, msgs, n)
                    hist = [{k: v for k, v in m.items() if k not in ("turn_idx", "timestamp")} for m in msgs[:n]]
                    moved = n0 - n
                rec = {"state": state, "group": group, "task": mm[state]["task"], "label": lbl[state],
                       "orig_ok": mm[state]["orig_ok"], "prefix_chars": len(json.dumps(hist)), "cut_moved_back": moved}
                if nat is not None and (not nat or nat[-1]["role"] != "tool"):
                    rec.update(native_ok=False, why_native="prefix does not end with a tool result")
                    f.write(json.dumps(rec) + "\n")
                    continue
                if nat is None:
                    rec.update(native_ok=False)
                    f.write(json.dumps(rec) + "\n")
                    continue
                t = json.load(open(N.ORIG / traj / "agent/nexau_in_memory_tracer.json"))
                sp = sorted((s for s in N._spans(t, []) if s["type"] == "LLM"), key=lambda s: s["start_time"])[0]["inputs"]
                sysm = next(m for m in sp["messages"] if m["role"] == "system")
                rem = remaining(task, hist, env_c)
                cl, vals = [], []
                for g in rem:
                    v, c = clauses(g, docs)
                    vals += v
                    cl += c
                h = hint_text(rem, cl)
                w = mm[state]["a0"]
                rec.update(native_ok=True, n_remaining=len(rem), remaining=rem, values=vals, clauses=cl, hint=h,
                           max_tokens=sp.get("max_tokens") or 16000,
                           orig_call={"name": tname(w["name"], w["arguments"]),
                                      "args": inner(w["arguments"]) if w["name"] == "call_discoverable_agent_tool" else w["arguments"]},
                           _sys=sysm, _tools=sp.get("tools"), _hist=hist, _nat=nat, _nat_h=with_hint(nat, h))
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                print(group, state, len(rem), len(cl), flush=True)


def cmd_tokens():
    """vLLM-env python (has transformers): executor-tokenizer counts for prefix and prefix + hint."""
    from transformers import AutoTokenizer
    tk = AutoTokenizer.from_pretrained(TOK)
    out = {}
    for line in open(PREP):
        r = json.loads(line)
        if not r.get("native_ok"):
            continue
        out[r["state"]] = [ntokens(tk, r["_sys"], r["_tools"], r["_nat"]), ntokens(tk, r["_sys"], r["_tools"], r["_nat_h"])]
        print(r["state"], out[r["state"]], flush=True)
    TOKS.write_text(json.dumps(out, indent=1))


def cmd_build():
    from tau2.data_model.tasks import Task
    tasks = {t["id"]: t for t in json.load(open(KB / "tasks.json"))}
    P = {}
    order = {"failed": [], "success": []}
    for line in open(PREP):
        r = json.loads(line)
        P[r["state"]] = r
        order[r["group"]].append(r["state"])
    T = json.load(open(TOKS))
    for s, r in P.items():
        if not r.get("native_ok"):
            r.update(runnable=False, why=r.get("why_native") or "native prefix not representable")
            continue
        n0, n1 = T[s]
        r.update(tokens_prefix=n0, tokens_with_hint=n1, runnable=n1 + r["max_tokens"] <= CTX,
                 why=None if n1 + r["max_tokens"] <= CTX else f"{n1}+{r['max_tokens']} > {CTX}")

    def pick(order, n):
        sel, rest = order[:n], order[n:]
        out, replaced = [], []
        for s in sel:
            while s is not None and not P[s]["runnable"]:
                same = [x for x in rest if x.split("__")[0] == s.split("__")[0]]
                nxt = same[0] if same else (rest[0] if rest else None)
                replaced.append({"state": s, "why": P[s]["why"], "replacement": nxt})
                if nxt is not None:
                    rest.remove(nxt)
                s = nxt
            if s is not None:
                out.append(P[s])
        return out, replaced

    F, rf = pick(order["failed"], N_F)
    S, rs = pick(order["success"], N_S)
    (OUT / "run").mkdir(parents=True, exist_ok=True)
    bt = {"OE": [], "OA": []}
    seeds = {"OE": {}, "OA": {}}
    for r in F + S:
        for j in range(K):
            t = json.loads(json.dumps(tasks[r["task"]]))
            t["id"] = f"{r['state']}__k{j}"
            t["initial_state"] = dict(t.get("initial_state") or {}, message_history=[
                {k: v for k, v in m.items() if k not in ("turn_idx", "timestamp")} for m in r["_hist"]])
            Task.model_validate(t)
            bt["OE"].append(t)
            seeds["OE"][t["id"]] = {"native": r["_nat_h"], "ends_with_tool": True}
            if r["group"] == "failed":
                bt["OA"].append(t)
                seeds["OA"][t["id"]] = {"native": r["_nat"], "ends_with_tool": True}
    for arm in bt:
        ln = {t["id"]: len(json.dumps(t["initial_state"]["message_history"])) for t in bt[arm]}
        bt[arm].sort(key=lambda t: (int(t["id"].rsplit("__k", 1)[1]), ln[t["id"]]))
        (OUT / "run" / f"bt_{arm}.json").write_text(json.dumps(bt[arm], ensure_ascii=False))
        (OUT / "run" / f"seeds_{arm}.json").write_text(json.dumps(seeds[arm], ensure_ascii=False))
    pub = [{k: v for k, v in r.items() if not k.startswith("_")} for r in F + S]
    (OUT / "states.json").write_text(json.dumps({"failed": [r["state"] for r in F], "success": [r["state"] for r in S],
                                                 "replaced_failed": rf, "replaced_success": rs,
                                                 "failed_pool_order": order["failed"],
                                                 "success_pool_order": order["success"]}, indent=1))
    (OUT / "hints.json").write_text(json.dumps(pub, indent=1, ensure_ascii=False, default=str))
    summ = {"n_failed": len(F), "n_success": len(S), "replaced_failed": rf, "replaced_success": rs,
            "branches": {a: len(bt[a]) for a in bt},
            "clause_coverage": {g: [sum(1 for r in X if r["clauses"]), len(X)] for g, X in (("failed", F), ("success", S))},
            "n_remaining": {g: [r["n_remaining"] for r in X] for g, X in (("failed", F), ("success", S))},
            "zero_remaining": [r["state"] for r in F + S if r["n_remaining"] == 0],
            "max_tokens_with_hint": max(r["tokens_with_hint"] for r in F + S),
            "over_600k_chars": [(r["state"], r["prefix_chars"], r["tokens_prefix"], r["tokens_with_hint"])
                                for r in F + S if r["prefix_chars"] > 600_000],
            "hint_chars": {r["state"]: len(r["hint"]) for r in F + S}}
    (OUT / "dryrun.json").write_text(json.dumps(summ, indent=1, ensure_ascii=False))
    print(json.dumps(summ, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    {"prep": cmd_prep, "tokens": cmd_tokens, "build": cmd_build}[sys.argv[1]]()

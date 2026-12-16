"""Stage 2 build (docs/stage2_form_prereg.md). tau2 venv, CPU, $0. Reads no gold except to VERIFY nothing leaks.
For the 48 frozen states (experiments/tau3-DQ/stage2_states.json):
  - tau2 history = the A0 branch's messages up to (not incl.) its first open_bank call after the cut
  - native seed  = that A0 branch's own NexAU request messages, up to and including the open_bank call message
  - arm-3 context = customer's verbatim turns, record look-up results, today's date, unique retrieved KB documents
  - tasks <state>__s2a<arm>__k<j>: wrong states 2 samples per arm, right states 1; state-major order
    .../tau2-bench/.venv/bin/python scripts/tau3/stage2_build.py -> experiments/tau3-S2/{bt_S2.json, seeds_S2.json, arm3_ctx.json, build_check.json}
"""
import glob, hashlib, json, re, sys
from collections import defaultdict
from pathlib import Path
HE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HE / "scripts/tau3"))
import native_seed as N

RUNS = Path("/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau3-runs")
OUT = HE / "experiments/tau3-S2"
DOCS = Path("/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau2-bench/data/tau2/domains/banking_knowledge/documents")
OB = "open_bank_account_4821"
ARMS = (0, 1, 2, 3)  # arm 4 deferred (11-21: run arms 0–3 first)
SKIP_RECORD = {"KB_search", "unlock_discoverable_agent_tool"}


def ff_src():
    src = {}
    for run in ("dq22-A0", "dq22b-A0"):
        for l in open(HE / f"experiments/tau3-forkfix/{run}.jsonl"):
            src[json.loads(l)["task_id"].rsplit("__k", 1)[0]] = run
    return src


def sims(run):
    out = {}
    for p in glob.glob(str(RUNS / run / "*/tau2/results.json")):
        for s in json.load(open(p))["simulations"]:
            out[s["task_id"]] = s
    return out


def calls(m):
    return m.get("tool_calls") or [] if m.get("role") == "assistant" else []


def args_of(c):
    a = c.get("arguments")
    return json.loads(a) if isinstance(a, str) else (a or {})


def is_ob_tau2(c):
    return c["name"] == "call_discoverable_agent_tool" and args_of(c).get("agent_tool_name") == OB


def trace_path(run, state):
    c = glob.glob(str(RUNS / run / f"*/{state}__k0__*/agent/nexau_in_memory_tracer.json")) + \
        glob.glob(str(RUNS / run / f"*/_traces/{state}__k0__*/nexau_in_memory_tracer.json"))
    assert len(c) == 1, (run, state, c)
    return Path(c[0])


def native_seed(tp, a0_inner):
    t = json.load(open(tp))
    S = sorted((s for s in N._spans(t, []) if s["type"] == "LLM"), key=lambda s: s["start_time"])
    for s in S:  # a later request that already holds the open_bank call message (byte-faithful)
        msgs = s["inputs"]["messages"]
        for i, m in enumerate(msgs):
            for c in m.get("tool_calls") or []:
                f = c.get("function") or {}
                a = json.loads(f.get("arguments") or "{}")
                if f.get("name") == "call_discoverable_agent_tool" and a.get("agent_tool_name") == OB:
                    inner = json.loads(a["arguments"]) if isinstance(a.get("arguments"), str) else a.get("arguments")
                    if inner == a0_inner:
                        body = [x for x in msgs[:i + 1] if x.get("role") != "system"]
                        last = dict(body[-1]); last["tool_calls"] = [c]  # only this call (no parallel siblings)
                        return body[:-1] + [last], "later_request"
    for s in S:  # fallback: the request that produced it + its output
        o = s.get("outputs") or {}
        for c in o.get("tool_calls") or []:
            f = c.get("function") or {}
            a = json.loads(f.get("arguments") or "{}")
            if f.get("name") == "call_discoverable_agent_tool" and a.get("agent_tool_name") == OB:
                body = [x for x in s["inputs"]["messages"] if x.get("role") != "system"]
                out = {"role": "assistant", "content": o.get("content") or "", "tool_calls": [c]}
                if o.get("reasoning_content"):
                    out["reasoning_content"] = o["reasoning_content"]
                return body + [out], "producing_request"
    return None, "not_found"


def arm3_ctx(hist, docs):
    customer = [m.get("content") or "" for m in hist if m["role"] == "user"]
    byid = {}
    for m in hist:
        for c in calls(m):
            byid[c["id"]] = c
    records, ids = [], []
    for m in hist:
        if m["role"] != "tool":
            continue
        c = byid.get(m.get("id"))
        nm = c["name"] if c else "?"
        if nm == "KB_search":
            ids += [i for i in re.findall(r"ID: (doc_\S+)", m.get("content") or "") if i in docs]
        elif nm not in SKIP_RECORD:
            label = nm if nm != "call_discoverable_agent_tool" else args_of(c).get("agent_tool_name", nm)
            records.append({"tool": label, "result": m.get("content") or ""})
    ids = list(dict.fromkeys(ids))
    alltxt = "\n".join(m.get("content") or "" for m in hist if m["role"] == "tool")
    d = re.findall(r"Verified at: (\d{4}-\d{2}-\d{2})", alltxt)
    return {"customer": customer, "records": records, "date": d[0] if d else "unknown",
            "docs": [{"id": i, "title": docs[i]["title"], "content": docs[i]["content"]} for i in ids]}


def order(sel):
    def rr(states):
        by = defaultdict(list)
        for s in sorted(states, key=lambda s: hashlib.sha256(("order|" + s).encode()).hexdigest()):
            by[s.split("__")[0]].append(s)
        out, ks = [], sorted(by)
        while any(by[k] for k in ks):
            for k in ks:
                if by[k]:
                    out.append(by[k].pop(0))
        return out
    right = rr(sel["right_F"] + sel["right_S"])
    return [(s, 2) for s in rr(sel["wrong"])] + [(s, 1) for s in right]


def main():
    from tau2.data_model.tasks import Task
    sel = json.load(open(HE / "experiments/tau3-DQ/stage2_states.json"))["selection"]
    base = {t["id"]: t for t in json.load(open(HE / "experiments/tau3-H4/b/dq22i_A0.json"))}
    docs = {json.load(open(f))["id"]: json.load(open(f)) for f in DOCS.glob("*.json")}
    src = ff_src(); SIM = {r: sims(r) for r in set(src.values())}
    bt, seeds, ctx, check = [], {}, {}, {}
    for state, k in order(sel):
        run = src[state]; sm = SIM[run][state + "__k0"]; msgs = sm["messages"]
        ki = next(i for i, m in enumerate(msgs) if any(is_ob_tau2(c) for c in calls(m)) and
                  i >= int(next(x for x in STATES if x["state"] == state)["cut"]))
        a0_call = next(c for c in calls(msgs[ki]) if is_ob_tau2(c))
        a0_inner = args_of(a0_call)["arguments"]; a0_inner = json.loads(a0_inner) if isinstance(a0_inner, str) else a0_inner
        hist = [{kk: v for kk, v in m.items() if kk not in ("turn_idx", "timestamp")} for m in msgs[:ki]]
        assert hist[-1]["role"] == "tool", state
        nat, how = native_seed(trace_path(run, state), a0_inner)
        assert nat is not None, (state, how)
        seeds[state] = {"native": nat, "ends_with_tool": True}
        ctx[state] = arm3_ctx(hist, docs)
        check[state] = {"run": run, "ki": ki, "cut": int(next(x for x in STATES if x["state"] == state)["cut"]), "seed_from": how,
                        "a0_call": a0_inner, "n_native": len(nat), "native_chars": len(json.dumps(nat, ensure_ascii=False)),
                        "n_customer": len(ctx[state]["customer"]), "n_records": len(ctx[state]["records"]), "n_docs": len(ctx[state]["docs"]),
                        "ctx_chars": len(json.dumps(ctx[state], ensure_ascii=False)), "date": ctx[state]["date"]}
        for arm in ARMS:
            for j in range(k):
                t = json.loads(json.dumps(base[state + "__k0"]))
                t["id"] = f"{state}__s2a{arm}__k{j}"
                t["initial_state"] = dict(t.get("initial_state") or {}, message_history=hist)
                Task.model_validate(t)
                bt.append(t)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "bt_S2.json").write_text(json.dumps(bt, ensure_ascii=False))
    (OUT / "seeds_S2.json").write_text(json.dumps(seeds, ensure_ascii=False))
    (OUT / "arm3_ctx.json").write_text(json.dumps(ctx, ensure_ascii=False))
    (OUT / "build_check.json").write_text(json.dumps(check, indent=1, ensure_ascii=False))
    print(len(bt), "tasks;", len(seeds), "states;", {h: sum(c["seed_from"] == h for c in check.values()) for h in ("later_request", "producing_request")})


STATES = json.load(open(HE / "experiments/tau3-H4/b/states.json"))["states"]

if __name__ == "__main__":
    main()

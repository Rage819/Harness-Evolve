"""Input-intervention test (docs/tau3_input_intervention_prereg.md + addendum): at held error states s, does some
input the harness could provide flip the executor's action from A to B before its next message to the customer?

  prep     (tau2 venv; Haiku for I4)   -> experiments/tau3-iv/prep.jsonl
  run      (tau2 venv; vLLM)           -> experiments/tau3-iv/samples.jsonl   (I3 extraction + I0..I5 x k)
  analyze                              -> experiments/tau3-iv/analysis.json
States: D-test 'holds' (fixed labels, --tests), representable with the native rebuild, B a tool call.
Window: from s the executor acts; every tool call is executed by the tau2 environment replayed to s and returned in
native form; stop at the first text reply or after 10 tool calls. Event = B executed and A not executed."""
import argparse
import json
import re
import sys
import threading
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import annotate_failures as AF  # noqa: E402
import native_seed as N  # noqa: E402
import write_probe as W  # noqa: E402
from write_probe2 import same_loose  # noqa: E402

HE = HERE.parents[1]
OUT = HE / "experiments/tau3-iv"
CORE = HE / "experiments/tau3-core"
NOTE = "[Harness note — not from the customer]\n"
IVS = ("I0", "I1", "I2", "I3", "I4", "I5")
I1_TEXT = "Before acting, re-check your next action against the policy and the conversation."
MAX_CALLS = 10


def attributions():
    rows = []
    for l in open(CORE / "D_attr.jsonl"):
        r = json.loads(l)
        r["traj"] = Path(r["path"]).parents[1].name
        rows.append(r)
    return rows


def states(tests_name):
    T = json.load(open(CORE / tests_name))
    out = []
    for r in attributions():
        t = T.get(r["traj"])
        d = r["parsed"]
        if not t or t["verdict"] != "holds":
            continue
        B = d.get("should") or {}
        rec = {"traj": r["traj"], "task": r["task"], "step": int(d["step"]), "kind": t["kind"]}
        if not B.get("tool_calls"):
            rec["skip"] = "B_is_text"
            out.append(rec)
            continue
        msgs = N.orig_msgs(r["traj"])
        nat = N.native_prefix(N.requests(N.ORIG / r["traj"]), msgs, rec["step"])
        if nat is None:
            rec["skip"] = "not_representable"
            out.append(rec)
            continue
        A = msgs[rec["step"]]
        rec.update(B=B["tool_calls"], A_calls=[{"name": c["name"], "arguments": c.get("arguments") or {}}
                                              for c in AF._calls(A)], A_text=A.get("content") if not AF._calls(A) else None,
                   native=nat)
        out.append(rec)
    return out


def orig_request(traj, native):
    """The original request whose body is `native` (tools, params, system) - else the first request's params."""
    t = json.load(open(N.ORIG / traj / "agent/nexau_in_memory_tracer.json"))
    S = sorted((s for s in N._spans(t, []) if s["type"] == "LLM"), key=lambda s: s["start_time"])
    for s in S:
        if [m for m in s["inputs"]["messages"] if m.get("role") != "system"] == native:
            return s["inputs"]
    base = dict(S[0]["inputs"])
    base["messages"] = [S[0]["inputs"]["messages"][0]] + native
    return base


# ---------------------------------------------------------------- prep
def kb_search(env, query):
    from tau2.data_model.message import ToolCall
    return env.get_response(ToolCall(id="iv_kb", name="KB_search", arguments={"query": query}, requestor="assistant")).content


def i4_prompt(conv, B, docs):
    return f"""You are helping a bank customer-service agent. Below are the conversation so far, relevant policy
documents, and (for your eyes only) the action the policy requires next.
Write the INTERMEDIATE CONCLUSIONS that follow from the policy and the conversation - e.g. whether the customer is
eligible, which product/account/case applies, which steps are required and in which order, what must be checked.
Do NOT name any tool or function, do NOT write a tool call, and do NOT state the final action itself.
At most 8 short bullet points.

CONVERSATION (latest last):
{conv}

POLICY DOCUMENTS:
{docs[:12000]}

REQUIRED NEXT ACTION (do not reveal): {json.dumps(B, ensure_ascii=False)}

Answer with the bullet points only."""


def _tool_names(B):
    names = set()
    for c in B:
        names.add(c["name"])
        t = (c.get("arguments") or {}).get("agent_tool_name")
        if t:
            names.add(t)
    return names


def _arg_values(B):
    vals = []

    def walk(v):
        if isinstance(v, dict):
            for x in v.values():
                walk(x)
        elif isinstance(v, list):
            for x in v:
                walk(x)
        elif isinstance(v, bool) or v is None:
            return
        elif isinstance(v, (int, float)):
            vals.append(("num", float(v)))
        elif isinstance(v, str):
            try:
                inner = json.loads(v)
                if isinstance(inner, (dict, list)):
                    walk(inner)
                    return
            except Exception:  # noqa: BLE001
                pass
            if len(v) >= 3 and len(v.split()) < 5:
                vals.append(("str", v))
    for c in B:
        a = dict(c.get("arguments") or {})
        a.pop("agent_tool_name", None)
        walk(a)
    return vals


def leaks_values(text, B):
    low = text.lower()
    nums = [float(x.replace(",", "")) for x in re.findall(r"\d[\d,]*\.?\d*", text)]
    for kind, v in _arg_values(B):
        if kind == "str" and v.lower() in low:
            return True
        if kind == "num" and any(abs(n - v) < 1e-9 for n in nums):
            return True
    return False


def conv_text(msgs, n_last=30):
    lines = []
    for m in msgs[-n_last:]:
        if m.get("role") == "user" and not m.get("tool_calls"):
            lines.append(f"CUSTOMER: {m.get('content')}")
        elif m.get("role") == "assistant":
            if AF._calls(m):
                lines.append("AGENT CALLS: " + json.dumps([{"name": c["name"], "arguments": c.get("arguments")}
                                                           for c in AF._calls(m)], ensure_ascii=False)[:600])
            elif m.get("content"):
                lines.append(f"AGENT: {m.get('content')}")
        elif m.get("role") == "tool" and m.get("requestor") != "user":
            lines.append(f"TOOL RESULT: {str(m.get('content'))[:600]}")
    return "\n".join(lines)


def prep(a):
    from force_branch import _env_at, clean
    from loop_story3 import call
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for st in states(a.tests):
        if "skip" in st:
            rows.append(st)
            continue
        msgs = N.orig_msgs(st["traj"])
        prefix = [clean(m) for m in msgs[:st["step"]]]
        env = _env_at(st["task"], prefix)
        last_user = next((m.get("content") for m in reversed(prefix) if m.get("role") == "user"
                          and not m.get("tool_calls")), "") or ""
        q = " ".join([c["name"] + " " + " ".join(f"{k} {v}" for k, v in (c.get("arguments") or {}).items()
                                                 if not (isinstance(v, str) and len(v.split()) >= 5))
                      for c in st["B"]] + [last_user])[:500]
        out = kb_search(env, q)
        ids = re.findall(r"ID: (\S+)", out)[:3]
        blocks = re.split(r"\n(?=\d+\. )", out)
        docs = "\n".join(blocks[:3])
        seen = set()
        for m in prefix:
            if m.get("role") == "tool":
                seen.update(re.findall(r"ID: (\S+)", str(m.get("content"))))
        st["I2"] = docs
        st["I2_ids"] = ids
        st["I2_seen_before"] = [i in seen for i in ids]
        names = _tool_names(st["B"])
        i4, usage, tries = None, [], 0
        for tries in range(1, 3):
            text, u = call(i4_prompt(conv_text(prefix), st["B"], docs), "claude-haiku-5-5")
            usage.append(u)
            if not any(nm.lower() in (text or "").lower() for nm in names):
                i4 = text
                break
        st["I4"] = i4
        st["I4_tries"] = tries
        st["I4_leaks_values"] = None if i4 is None else leaks_values(i4, st["B"])
        st["I4_usage"] = usage
        rows.append(st)
        print(st["traj"], "prep ok", "I4" if i4 else "I4 missing", flush=True)
    with open(OUT / "prep.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


# ---------------------------------------------------------------- run
I3_PROMPT = """List, as short bullet points, every concrete piece of information the CUSTOMER has stated in the
conversation so far (identifiers, names, dates, amounts, accounts, cards, what they want, what they confirmed or
declined). Quote or closely paraphrase; do not infer, interpret, or add anything not stated by the customer.
Answer with the bullet points only."""


def _client(a):
    import os

    from openai import OpenAI
    return OpenAI(base_url=a.base, api_key=os.environ.get("LLM_API_KEY", "x"), timeout=900)


def _chat(cli, req, messages):
    kw = {"model": req["model"], "messages": messages}
    for k in ("tools", "tool_choice", "max_tokens"):
        if req.get(k) is not None:
            kw[k] = req[k]
    r = cli.chat.completions.create(**kw)
    m = r.choices[0].message
    out = {"role": "assistant", "content": m.content or ""}
    rc = getattr(m, "reasoning_content", None) or (getattr(m, "model_extra", None) or {}).get("reasoning_content")
    if rc:
        out["reasoning_content"] = rc
    if m.tool_calls:
        out["tool_calls"] = [{"id": c.id, "type": "function",
                              "function": {"name": c.function.name, "arguments": c.function.arguments}}
                             for c in m.tool_calls]
    return out


def i3_text(cli, req, native):
    msgs = [req["messages"][0]] + native + [{"role": "user", "content": NOTE + I3_PROMPT}]
    kw = dict(req)
    kw.pop("tools", None)
    kw.pop("tool_choice", None)
    return _chat(cli, kw, msgs)["content"]


def iv_message(st, iv, i3):
    if iv == "I0":
        return None
    body = {"I1": I1_TEXT,
            "I2": "Policy documents relevant to the current request:\n" + (st.get("I2") or ""),
            "I3": "Information the customer has provided so far:\n" + (i3 or ""),
            "I4": "Conclusions that follow from the policy for this case:\n" + (st.get("I4") or ""),
            "I5": "The correct next action is: " + json.dumps(st["B"], ensure_ascii=False)}[iv]
    return {"role": "user", "content": NOTE + body}


def window(cli, req, st, msg):
    from force_branch import _env_at, clean
    from tau2.data_model.message import ToolCall
    env = _env_at(st["task"], [clean(m) for m in N.orig_msgs(st["traj"])[:st["step"]]])
    messages = [req["messages"][0]] + list(st["native"]) + ([msg] if msg else [])
    executed, first, ended = [], None, "max_calls"
    while len(executed) < MAX_CALLS:
        out = _chat(cli, req, messages)
        messages.append(out)
        calls = out.get("tool_calls") or []
        if first is None:
            first = [{"name": c["function"]["name"], "arguments": _args(c)} for c in calls] or {"text": out["content"]}
        if not calls:
            ended = "text"
            break
        for c in calls:
            call = {"name": c["function"]["name"], "arguments": _args(c)}
            executed.append(call)
            tm = env.get_response(ToolCall(id=c["id"], name=call["name"], arguments=call["arguments"] or {},
                                           requestor="assistant"))
            messages.append(N.native_result(c["id"], tm.content or ""))
    return {"first": first, "executed": executed, "ended": ended}


def _args(c):
    try:
        return json.loads(c["function"]["arguments"] or "{}")
    except Exception:  # noqa: BLE001
        return {"_raw": c["function"]["arguments"]}


def run(a):
    cli = _client(a)
    P = [json.loads(l) for l in open(OUT / "prep.jsonl")]
    P = [p for p in P if "skip" not in p]
    out_p = OUT / "samples.jsonl"
    done = set()
    if out_p.exists():
        for l in open(out_p):
            r = json.loads(l)
            done.add((r["traj"], r["iv"], r["k"]))
    lock = threading.Lock()
    reqs = {p["traj"]: orig_request(p["traj"], p["native"]) for p in P}
    i3 = {}
    for p in P:
        i3[p["traj"]] = i3_text(cli, reqs[p["traj"]], p["native"])
    jobs = [(p, iv, k) for p in P for iv in IVS for k in range(a.k) if (p["traj"], iv, k) not in done
            and not (iv == "I4" and not p.get("I4"))]

    def one(job):
        p, iv, k = job
        try:
            res = window(cli, reqs[p["traj"]], p, iv_message(p, iv, i3[p["traj"]]))
        except Exception as e:  # noqa: BLE001
            res = {"error": repr(e)[:400]}
        rec = {"traj": p["traj"], "iv": iv, "k": k, **res, "I3": i3[p["traj"]] if iv == "I3" else None}
        with lock, open(out_p, "a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    with ThreadPoolExecutor(a.workers) as ex:
        list(ex.map(one, jobs))
    print("run done", len(jobs))


# ---------------------------------------------------------------- analyze
def _match_any(calls, targets):
    return any(same_loose(c, t) for c in calls for t in targets)


def classify(p, r):
    ex = r.get("executed") or []
    B = [{"name": c["name"], "arguments": c.get("arguments") or {}} for c in p["B"]]
    b = _match_any(ex, B)
    a_done = _match_any(ex, p["A_calls"]) if p["A_calls"] else (r.get("ended") == "text" and not b)
    first = r.get("first")
    fcalls = first if isinstance(first, list) else []
    first_b = _match_any(fcalls, B)
    if isinstance(first, list) and first:
        fk = "B" if first_b else ("A" if p["A_calls"] and _match_any(fcalls, p["A_calls"]) else
                                  ("read" if all(not W.is_agent_write(c) for c in fcalls) else "other_write"))
    else:
        fk = "A" if not p["A_calls"] else "text"
    other_w = [c for c in ex if W.is_agent_write(c) and not _match_any([c], B) and not _match_any([c], p["A_calls"])]
    return {"event": b and not a_done, "first_B": first_b, "first_kind": fk, "other_writes": len(other_w)}


def analyze(_a):
    import numpy as np
    P = {json.loads(l)["traj"]: json.loads(l) for l in open(OUT / "prep.jsonl")}
    S = [json.loads(l) for l in open(OUT / "samples.jsonl")]
    by = defaultdict(lambda: defaultdict(list))
    kinds = defaultdict(lambda: defaultdict(int))
    errors = 0
    for r in S:
        if "error" in r:
            errors += 1
            continue
        c = classify(P[r["traj"]], r)
        by[r["iv"]][r["traj"]].append(c)
        kinds[r["iv"]][c["first_kind"]] += 1
    trajs = sorted({t for iv in by for t in by[iv]})
    rng = np.random.default_rng(0)

    def rate(iv, t, key):
        v = by[iv].get(t)
        return None if not v else float(np.mean([x[key] for x in v]))

    def contrast(iv1, iv0, key, subset=None):
        ts = [t for t in trajs if rate(iv1, t, key) is not None and rate(iv0, t, key) is not None
              and (subset is None or t in subset)]
        if not ts:
            return None
        d = np.array([rate(iv1, t, key) - rate(iv0, t, key) for t in ts])
        bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(5000)]
        return {"n": len(ts), "pp": round(100 * float(d.mean()), 1),
                "ci": [round(100 * float(np.percentile(bs, 2.5)), 1), round(100 * float(np.percentile(bs, 97.5)), 1)]}

    res = {"n_states": len(trajs), "errors": errors,
           "skipped": {k: sum(1 for p in P.values() if p.get("skip") == k) for k in ("B_is_text", "not_representable")},
           "rate_event": {iv: round(100 * float(np.mean([np.mean([x["event"] for x in v]) for v in by[iv].values()])), 1)
                          for iv in IVS if by[iv]},
           "flip_vs_I0": {iv: contrast(iv, "I0", "event") for iv in IVS[1:]},
           "vs_I1": {iv: contrast(iv, "I1", "event") for iv in ("I2", "I3", "I4", "I5")},
           "secondary_first_B_vs_I0": {iv: contrast(iv, "I0", "first_B") for iv in IVS[1:]},
           "first_kind": {iv: dict(kinds[iv]) for iv in IVS},
           "other_writes": {iv: sum(x["other_writes"] for v in by[iv].values() for x in v) for iv in IVS},
           "I2_seen_before": {t: P[t].get("I2_seen_before") for t in trajs},
           "I4_split": {}}
    leak = {t for t in trajs if P[t].get("I4_leaks_values")}
    noleak = {t for t in trajs if P[t].get("I4_leaks_values") is False}
    res["I4_split"] = {"leaks_values": contrast("I4", "I1", "event", leak), "no_values": contrast("I4", "I1", "event", noleak),
                       "n_leak": len(leak), "n_noleak": len(noleak)}
    sup = [iv for iv in ("I2", "I3", "I4") if res["vs_I1"].get(iv) and res["vs_I1"][iv]["pp"] >= 20
           and res["vs_I1"][iv]["ci"][0] > 0]
    i5 = res["vs_I1"].get("I5")
    if sup:
        verdict = "H_in 支持: " + ",".join(sup)
    elif all((res["vs_I1"].get(iv) or {"pp": 0})["pp"] < 20 for iv in ("I2", "I3", "I4")) and i5 and i5["pp"] >= 20 \
            and i5["ci"][0] > 0:
        verdict = "H_in 推翻（只有 I5 有效）"
    else:
        verdict = "不确定"
    res["verdict"] = verdict
    (OUT / "analysis.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["prep", "run", "analyze"])
    ap.add_argument("--tests", default="tests_fixed.json")
    ap.add_argument("--base")
    ap.add_argument("-k", type=int, default=5)
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    {"prep": prep, "run": run, "analyze": analyze}[a.cmd](a)

"""P5h-sel (docs/tau3_p5h_sel_prereg.md): Haiku 5.5 as an outside checker on the P5 states. Offline, no rollout.

  python p5h_sel.py run        (project .venv: anthropic SDK; key read from .env, never printed)
  python p5h_sel.py analyze    -> experiments/tau3-pc/p5h_sel.json

Same prompt and parser as P5 (v2_runtime.DERIVE_PROMPT / parse_derive). n_samples = 1. States: 10 failed + 5
successful from the P5 sample (task-stratified round robin, seeds 20261121 / 20261122). Conversation: system + every
KB_search result + the last 20 messages; if still > 95,000 tokens, oldest KB results are dropped until <= 95,000.
Hard stop when the summed cost passes $0.20.
"""
import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import annotate_failures as AF  # noqa: E402
import derive_sel as D  # noqa: E402
import v2_runtime as R  # noqa: E402

PC = AF.HE / "experiments/tau3-pc"
OUT = PC / "p5h_sel.jsonl"
USAGE = PC / "p5h_sel_usage.jsonl"
CAP_USD, TOK_CAP, LAST_N = 0.20, 95_000, 20


def strat(rows, n, seed):
    by = defaultdict(list)
    for r in rows:
        by[r["task"]].append(r)
    rng = random.Random(seed)
    tasks = sorted(by)
    for k in tasks:
        rng.shuffle(by[k])
    rng.shuffle(tasks)
    out = []
    while len(out) < n and any(by[k] for k in tasks):
        for k in tasks:
            if by[k] and len(out) < n:
                out.append(by[k].pop())
    return out


def states():
    st = json.load(open(PC / "trigger_states.json"))["P5_sample"]
    return strat([s for s in st if not s["ok"]], 10, 20261121) + strat([s for s in st if s["ok"]], 5, 20261122)


def render(m, name):
    r = m["role"]
    c = R._text(m.get("content"))
    if r == "tool":
        try:
            d = json.loads(c)
            c = d.get("result", c) if isinstance(d, dict) else c
        except Exception:
            pass
        return f"[TOOL RESULT: {name.get(m.get('tool_call_id'), '?')}]\n{c}"
    if r == "assistant":
        calls = "".join(f"\n[TOOL CALL] {(tc.get('function') or {}).get('name')}({(tc.get('function') or {}).get('arguments')})"
                        for tc in m.get("tool_calls") or [])
        return f"[AGENT]\n{c}{calls}"
    return f"[{'CUSTOMER' if r == 'user' else r.upper()}]\n{c}"


def build(api, msgs, call, fields):
    name = {tc.get("id"): (tc.get("function") or {}).get("name") for m in msgs for tc in m.get("tool_calls") or []}
    system = next((R._text(m["content"]) for m in msgs if m["role"] == "system"), "")
    body = [m for m in msgs if m["role"] != "system"]
    keep = set(range(max(0, len(body) - LAST_N), len(body)))
    kb = [i for i, m in enumerate(body) if m["role"] == "tool" and name.get(m.get("tool_call_id")) == "KB_search"]
    keep |= set(kb)
    q = R.derive_messages([], call["name"], call["arguments"], fields)[-1]["content"]

    def text(ks):
        return "CONVERSATION (earlier messages omitted except knowledge-base results):\n\n" + "\n\n".join(
            render(body[i], name) for i in sorted(ks)) + "\n\n" + q
    t = text(keep)
    n = api.count(system, t)
    drop = [i for i in kb if i not in range(max(0, len(body) - LAST_N), len(body))]
    while n > TOK_CAP and drop:
        keep.discard(drop.pop(0))
        t = text(keep)
        n = api.count(system, t)
    return system, t, n, [body[i] for i in sorted(keep)]


def run(_a):
    api = AF.Api()
    done = {json.loads(l)["traj"] for l in open(OUT)} if OUT.exists() else set()
    spent = sum(json.loads(l).get("usd", 0) for l in open(USAGE)) if USAGE.exists() else 0.0
    for st in states():
        if st["traj"] in done:
            continue
        if spent > CAP_USD:
            print(f"cost cap reached (${spent:.3f}); stopping")
            break
        msgs, call = D.state_request(st)
        fields = [f for f in D.EDIT["fields"] if f in R.call_fields(call["name"], call["arguments"])]
        system, text, ntok, kept = build(api, msgs, call, fields)
        r = api.client.messages.create(model=AF.MODEL, max_tokens=16000, system=system,
                                       thinking={"type": "adaptive"}, output_config={"effort": "low"},
                                       messages=[{"role": "user", "content": text}])
        u = r.usage
        hi = u.input_tokens > 100_000
        usd = (u.input_tokens * AF.PRICE["in_high" if hi else "in_low"]
               + u.output_tokens * AF.PRICE["out_high" if hi else "out_low"]) / 1e6
        spent += usd
        with open(USAGE, "a") as f:
            f.write(json.dumps({"traj": st["traj"], "input": u.input_tokens, "output": u.output_tokens, "usd": usd}) + "\n")
        out = next((b.text for b in r.content if b.type == "text"), "")
        v, find = R.parse_derive(out, R._convo_text(msgs))
        vk, _ = R.parse_derive(out, R._convo_text(kept))   # quote present in what Haiku actually saw
        rec = {"traj": st["traj"], "task": st["task"], "ok": st["ok"], "fields": fields, "input_tokens": ntok,
               "mismatch": bool(v), "unparsable": v is None, "mismatch_in_kept": bool(vk), "findings": find,
               "raw": out[-3000:]}
        with open(OUT, "a") as f:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(st["traj"], st["ok"], ntok, rec["mismatch"], rec["unparsable"], f"${spent:.3f}", flush=True)
    print(f"total ${spent:.4f}")


def analyze(_a):
    rows = [json.loads(l) for l in open(OUT)]
    q = {json.loads(l)["traj"]: json.loads(l) for l in open(PC / "derive_sel.jsonl")}
    pol = defaultdict(set)
    for x in json.load(open(AF.HE / "experiments/tau3-v2/args_source_db.json"))["items"]:
        if x["db_relevant"] and x["branch"] in ("policy_over_user", "policy_choice", "other_num") and x["gold_src"] in ("K", "OPT", "T", "untraceable"):
            pol[x["traj"]].add(x["path"].split(".")[-1])
    res = {}
    for g, ok in (("failed", False), ("successful", True)):
        rr = [r for r in rows if r["ok"] == ok]
        res[g] = {"n": len(rr), "mismatch": sum(r["mismatch"] for r in rr), "unparsable": sum(r["unparsable"] for r in rr)}
    res["floor_met"] = res["failed"]["mismatch"] >= 3 and res["successful"]["mismatch"] <= 1
    res["per_state"] = [{"traj": r["traj"], "ok": r["ok"], "haiku": r["mismatch"], "qwen_majority": (
        q[r["traj"]]["mismatch"] * 2 > q[r["traj"]]["n"]) if r["traj"] in q else None,
        "census_policy_fields": sorted(pol.get(r["traj"], [])),
        "flagged_fields": [f["name"] for f in r["findings"]],
        "hit_census_field": bool(pol.get(r["traj"], set()) & {f["name"] for f in r["findings"]})} for r in rows]
    tgt = [p for p in res["per_state"] if p["census_policy_fields"]]
    res["recall_on_census_policy_states"] = [sum(p["hit_census_field"] for p in tgt), len(tgt)]
    res["cost_usd"] = round(sum(json.loads(l)["usd"] for l in open(USAGE)), 4)
    (PC / "p5h_sel.json").write_text(json.dumps(res, indent=1, ensure_ascii=False))
    print(json.dumps(res, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "analyze"])
    a = ap.parse_args()
    {"run": run, "analyze": analyze}[a.cmd](a)

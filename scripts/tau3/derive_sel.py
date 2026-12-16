"""P5 derive selectivity, offline (positive-control prereg, P5 pre-rollout check). GPU only, no user simulator.

  python derive_sel.py run --base URL --model NAME [--workers 6]    (inside a vLLM job: MODE=derivesel)
  python derive_sel.py analyze                                      -> experiments/tau3-pc/derive_sel.json

For each of the 30 sampled P5 states (experiments/tau3-pc/trigger_states.json, P5_sample): the conversation = the
messages of the original executor request that produced the triggering write (nexau trace), the pending call = that
write. Same prompt, n_samples, parser and majority rule as the runtime (v2_runtime.derive_messages / parse_derive).
Rule written before the run: if the share of states judged "does not comply" on failed states is <= the share on
successful states, the checker has no selectivity and P5 is not rolled out.
"""
import argparse
import json
import os
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import v2_runtime as R  # noqa: E402
import write_probe as W  # noqa: E402

HE = HERE.parents[1]
PC = HE / "experiments/tau3-pc"
ORIG = W.JOB
EDIT = json.load(open(PC / "edit_P5.json"))["implementation"]["action"]


def state_request(st):
    """(request messages, pending call) of the LLM span whose output holds the triggering write."""
    s = json.load(open(ORIG / st["traj"] / "agent/tau2_simulation.json"))
    tc = (s["messages"][st["msg"]].get("tool_calls") or [])[st["call"]]
    call = {"name": tc["name"], "arguments": tc.get("arguments") or {}}
    for span in W.llm_spans(ORIG / st["traj"] / "agent/nexau_in_memory_tracer.json"):
        tcs = W.tc_list((span.get("outputs") or {}).get("tool_calls"))
        if any(W.same(W.as_call(t), call) for t in tcs):
            return [W.clean(m) for m in span["inputs"]["messages"]], call
    return None, call


def run(a):
    from openai import OpenAI
    cli = OpenAI(base_url=a.base, api_key=os.environ.get("LLM_API_KEY", "x"), timeout=1800, max_retries=2)
    states = json.load(open(PC / "trigger_states.json"))["P5_sample"]
    out_p = PC / "derive_sel.jsonl"
    done = {json.loads(l)["traj"] for l in open(out_p)} if out_p.exists() else set()

    def one(st):
        msgs, call = state_request(st)
        if msgs is None:
            return {"traj": st["traj"], "ok": st["ok"], "error": "no span"}
        fields = [f for f in EDIT["fields"] if f in R.call_fields(call["name"], call["arguments"])]
        try:
            rsp = cli.chat.completions.create(model=a.model, n=EDIT.get("n_samples", 3),
                                              max_tokens=EDIT.get("max_tokens", 6000),
                                              messages=R.derive_messages(msgs, call["name"], call["arguments"], fields))
            texts = [(c.message.content or "") for c in rsp.choices]
        except Exception as e:  # noqa: BLE001
            return {"traj": st["traj"], "ok": st["ok"], "error": repr(e)[:300]}
        ct = R._convo_text(msgs)
        votes = [R.parse_derive(t, ct) for t in texts]
        return {"traj": st["traj"], "task": st["task"], "ok": st["ok"], "fields": fields,
                "mismatch": sum(1 for v, _ in votes if v), "unparsable": sum(1 for v, _ in votes if v is None),
                "n": len(texts), "findings": [f for v, f in votes if v], "raw": [t[-1500:] for t in texts]}
    jobs = [st for st in states if st["traj"] not in done]
    with ThreadPoolExecutor(a.workers) as ex, open(out_p, "a") as f:
        for r in ex.map(one, jobs):
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()
            print(r["traj"], r.get("mismatch"), r.get("unparsable"), r.get("error", ""), flush=True)


def analyze(_a):
    rows = [json.loads(l) for l in open(PC / "derive_sel.jsonl") if "error" not in json.loads(l)]
    res = {}
    for g, ok in (("failed", False), ("successful", True)):
        rr = [r for r in rows if r["ok"] == ok]
        res[g] = {"n": len(rr), "majority_mismatch": sum(r["mismatch"] * 2 > r["n"] for r in rr),
                  "rate": round(sum(r["mismatch"] * 2 > r["n"] for r in rr) / max(1, len(rr)), 3),
                  "all_unparsable": sum(r["unparsable"] == r["n"] for r in rr)}
    res["selective"] = res["failed"]["rate"] > res["successful"]["rate"]
    res["rule"] = "P5 rolls out only if failed-state block rate > successful-state block rate (written before the run)"
    (PC / "derive_sel.json").write_text(json.dumps(res, indent=1))
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "analyze"])
    ap.add_argument("--base")
    ap.add_argument("--model")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    {"run": run, "analyze": analyze}[a.cmd](a)

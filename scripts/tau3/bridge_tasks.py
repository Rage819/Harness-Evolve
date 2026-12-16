"""A2 bridge (docs/tau3_A2_bridge_prereg.md): branch AT the gated write of the 90 a0-wrong + 45 a0-right scoring states.
History = original tau2 messages up to and including the assistant turn with a0 and its tool results, where a0's tool
result is replaced by the arm's gate text (execution_status=rejected, error=True: tau2 skips it on replay). The agent
then continues live (seed harness) to the end. Arms: D (T3a), M26, O6 - gate texts exactly as in the offline scoring.
Run with the tau2 venv:  $TAU/.venv/bin/python scripts/tau3/bridge_tasks.py"""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import candidate_score as C  # noqa: E402

D, W, AF = C.D, C.W, C.AF
JOB = Path("/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau3-runs/E1v2-h0-diag/2026-11-12__23-01-46")
OUT = W.HE / "experiments/tau3-A2bridge"
ARMS = ("D", "M26", "O6")


def locate(s, order):
    """Index of the assistant message holding the order-th first-of-key agent write (as write_probe.collect)."""
    seen, k = set(), -1
    for i, m in enumerate(s["messages"]):
        if m.get("role") != "assistant":
            continue
        for c in AF._calls(m):
            if W.is_agent_write(c) and W.tool_key(c) not in seen:
                seen.add(W.tool_key(c))
                k += 1
                if k == order:
                    return i, c
    return None, None


def main():
    from tau2.registry import registry
    from tau2.data_model.tasks import Task
    tasks = {t.id: t for t in registry.get_tasks_loader("banking_knowledge")()}
    ss, _ = C.states()
    import random
    right = sorted((x for x in ss if not x["a0_wrong"]), key=lambda x: x["id"])
    random.Random(20261118).shuffle(right)
    ss = [x for x in ss if x["a0_wrong"]] + right[:45]
    S = {}  # offline next-action samples per (arm, state) -> frozen per-state predictions
    for q in sorted(C.OUT.glob("samples*.jsonl")):
        for j in map(json.loads, open(q)):
            if "outs" in j and j["cid"] in ARMS:
                S[(j["cid"], j["id"])] = j["outs"]
    for j in map(json.loads, open(D.OUT / "samples.jsonl")):
        if "outs" in j and j.get("cond") == "D":
            S[("D", j["id"])] = j["outs"]
    der = {}
    for j in map(json.loads, open(C.OUT / "derived.jsonl")):
        if "error" not in j:
            der[(j["cid"], j["id"])] = j["derived"]
    dprep = {j["id"]: j for j in map(json.loads, open(D.OUT / "prep.jsonl"))}
    cands = {c["cid"]: c for c in C.cands()}
    OUT.mkdir(parents=True, exist_ok=True)
    per = {a: [] for a in ARMS}
    meta, skip = [], []
    for x in ss:
        s = json.loads((JOB / x["sim"] / "agent/tau2_simulation.json").read_text())
        i, call = locate(s, x["order"])
        if i is None or not W.same(call, x["a0"]):
            skip.append((x["id"], "locate"))
            continue
        am = s["messages"][i]
        ids = [c["id"] for c in AF._calls(am)]
        j, tms = i + 1, []
        while j < len(s["messages"]) and s["messages"][j].get("role") == "tool":
            tms.append(s["messages"][j])
            j += 1
        if sorted(t.get("id") for t in tms) != sorted(ids):
            skip.append((x["id"], "tool msgs"))
            continue
        gates = {"D": dprep[x["id"]]["d_gate"] if x["id"] in dprep else None}
        for a in ("M26", "O6"):
            gates[a] = None if (a == "M26" and (a, x["id"]) not in der) else C.gate_text(cands[a], x, der)
        if any(v is None for v in gates.values()):
            skip.append((x["id"], "gate missing"))
            continue
        bid = f"{x['id'].replace('#', '__w')}"
        clean = lambda m: {k: v for k, v in m.items() if k not in ("turn_idx", "timestamp")}  # noqa: E731
        for a in ARMS:
            hist = [clean(m) for m in s["messages"][:i + 1]]
            for t in tms:
                t = clean(t)
                if t["id"] == call["id"]:
                    t = dict(t, content=gates[a], error=True, execution_status="rejected")
                hist.append(t)
            tk = tasks[s["task_id"]].model_dump(mode="json")
            tk["id"] = bid
            tk["initial_state"] = dict(tk.get("initial_state") or {}, message_history=hist)
            Task.model_validate(tk)
            per[a].append(tk)
        off = {}
        for a in ARMS:
            oc = [C.P.classify(x, o["calls"], C.P.same_loose) for o in S.get((a, x["id"]), [])]
            off[a] = {"wrong": sum(v for _, v in oc) / len(oc), "repeat": sum(k == "repeat" for k, _ in oc) / len(oc),
                      "kinds": [k for k, _ in oc]} if oc else None
        meta.append({"branch_id": bid, "state": x["id"], "task": x["task"], "a0_wrong": x["a0_wrong"],
                     "orig_ok": x["ok"], "a0": x["a0"], "gold": x["gold"], "co_calls": len(ids),
                     "a0_call_id": call["id"], "offline": off, "gates": gates})
    for a in ARMS:
        (OUT / f"bt_{a}.json").write_text(json.dumps(per[a], ensure_ascii=False))
    (OUT / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    print(len(meta), "branches;", "skipped", skip)


if __name__ == "__main__":
    main()

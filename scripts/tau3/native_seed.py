"""Faithful branch histories (docs/tau3_core1_prereg.md, addendum 2): seed the NexAU worker with the executor's own
native messages from the original run's trace instead of re-rendering tau2's messages.

Why: re-rendering tau2 messages (bridge.public_message) drops reasoning_content, un-wraps tool results (native is
json.dumps({"result": text}, indent=2, ensure_ascii=False)), renames tool-call ids, and - when the branch ends on a
tool result - the worker used to deliver that result as a USER message while the call got a "no tool result"
placeholder. The acceptance test is that the first post-branch request equals the original request byte for byte.

    native_prefix(traj_dir, tau2_msgs, n) -> native messages (no system) representing tau2_msgs[:n], or None
    build(kind, ...) -> {task_id: {"native": [...], "ends_with_tool": bool}}  (see main)

Alignment: each tau2 message maps to signature tokens (U user, X assistant text, T:<name> per tool call, R tool
result); a native message list maps the same way (one native assistant message may carry several tool calls).
A tau2 prefix is representable only if its signature ends at a native message boundary.
    python native_seed.py A0|coreAB --out <seeds.json>   (nexau-host or tau2 python; no LLM calls)"""
import argparse
import json
import uuid
from pathlib import Path

HE = Path(__file__).resolve().parents[2]
ORIG = Path("/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau3-runs/E1v2-h0-diag/2026-11-12__23-01-46")


def _spans(x, out):
    if isinstance(x, list):
        for y in x:
            _spans(y, out)
    elif isinstance(x, dict):
        if "type" in x and "inputs" in x:
            out.append(x)
        for y in x.get("children") or []:
            _spans(y, out)
    return out


def requests(traj_dir):
    """The original run's LLM request message lists, in time order."""
    t = json.load(open(Path(traj_dir) / "agent/nexau_in_memory_tracer.json"))
    S = sorted((s for s in _spans(t, []) if s["type"] == "LLM"), key=lambda s: s["start_time"])
    out = [s["inputs"]["messages"] for s in S]
    if S and isinstance(S[-1].get("outputs"), dict) and not S[-1]["outputs"].get("tool_calls"):
        # the final text reply appears in no later request: add it as a last pseudo-request (fallback only)
        o = S[-1]["outputs"]
        last = {"role": "assistant", "content": o.get("content") or ""}
        if o.get("reasoning_content"):
            last["reasoning_content"] = o["reasoning_content"]
        out.append(out[-1] + [last] + [{"role": "user", "content": "<end>"}])
    return out


def sig_tau2(m):
    """Only what the agent sees: user-side tool calls and their results never reach the agent."""
    r = m.get("role")
    if r == "user":
        return [] if m.get("tool_calls") else ["U"]
    if r == "tool":
        return [] if m.get("requestor") == "user" else ["R"]
    if r == "assistant":
        tc = m.get("tool_calls") or []
        return [f"T:{c['name'] if 'name' in c else c['function']['name']}" for c in tc] if tc else ["X"]
    return []


def sig_native(m):
    r = m.get("role")
    if r == "system":
        return []
    if r == "user":
        return ["U"]
    if r == "tool":
        return ["R"]
    tc = m.get("tool_calls") or []
    return [f"T:{c['function']['name']}" for c in tc] if tc else ["X"]


def _collapse(sig):
    """Consecutive customer messages reach the agent as one user turn."""
    out = []
    for x in sig:
        if not (x == "U" and out and out[-1] == "U"):
            out.append(x)
    return out


def _units(body):
    """Native messages grouped into units: an assistant message with k tool calls plus its k tool results is one
    unit (the bridge executes the calls one by one, so tau2 sees T,R,T,R,...); every other message is a unit."""
    units, j = [], 0
    while j < len(body):
        m = body[j]
        tc = (m.get("tool_calls") or []) if m.get("role") == "assistant" else []
        if tc:
            k = len(tc)
            res = body[j + 1:j + 1 + k]
            units.append((j + 1 + len(res), sorted(c["function"]["name"] for c in tc), len(res)))
            j += 1 + len(res)
        else:
            units.append((j + 1, sig_native(m), None))
            j += 1
    return units


def native_prefix(reqs, tau2_msgs, n):
    """Native message list representing tau2_msgs[:n] (agent's view), ending at a unit boundary, else None.
    Prefers the request that is exactly this state (the byte-identity target)."""
    want = _collapse([s for m in tau2_msgs[:n] for s in sig_tau2(m)])
    exact = partial = None
    for msgs in reqs:
        body = [m for m in msgs if m.get("role") != "system"]
        pos, cut = 0, None
        prev_u = False
        for end, toks, nres in [(0, None, None)] + _units(body):
            if toks is not None:
                if nres is None:  # plain message
                    if toks == ["U"] and prev_u:
                        pass  # merged customer turn
                    else:
                        if want[pos:pos + len(toks)] != toks:
                            break
                        pos += len(toks)
                    prev_u = toks == ["U"]
                else:  # tool-call unit: next 2k tau2 tokens must be T,R pairs with the same names
                    k = len(toks)
                    seg = want[pos:pos + 2 * k]
                    if len(seg) < 2 * k and pos + len(seg) == len(want):
                        break  # tau2 prefix ends inside this unit: not representable here
                    if seg[1::2] != ["R"] * k or sorted(x[2:] for x in seg[0::2]) != toks or nres != k:
                        break
                    pos += 2 * k
                    prev_u = False
            if pos == len(want):
                cut = end
                break
        if cut is None:
            continue
        if cut == len(body) and exact is None:
            exact = body
        elif partial is None:
            partial = body[:cut]
    return exact if exact is not None else partial


def native_call(name, arguments):
    return {"role": "assistant", "content": "", "tool_calls": [{
        "id": f"chatcmpl-tool-{uuid.uuid4().hex[:16]}", "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments, ensure_ascii=False)}}]}


def native_result(call_id, content):
    return {"role": "tool", "tool_call_id": call_id,
            "content": json.dumps({"result": content}, indent=2, ensure_ascii=False)}


def tail_to_native(tail):
    """Forced messages (tau2 dicts after the branch point) in native format: tool calls get native ids and results
    the native wrapper; a forced text reply has no reasoning (none was generated)."""
    out, ids = [], {}
    for m in tail:
        if m["role"] == "assistant" and m.get("tool_calls"):
            for c in m["tool_calls"]:
                nm = native_call(c["name"], c.get("arguments") or {})
                ids[c["id"]] = nm["tool_calls"][0]["id"]
                out.append(nm)
        elif m["role"] == "assistant":
            out.append({"role": "assistant", "content": m.get("content") or ""})
        elif m["role"] == "tool":
            out.append(native_result(ids.get(m["id"], m["id"]), m.get("content") or ""))
        else:
            out.append({"role": m["role"], "content": m.get("content") or ""})
    return out


def orig_msgs(traj):
    s = json.load(open(ORIG / traj / "agent/tau2_simulation.json"))
    s = s["simulations"][0] if "simulations" in s else s
    return s["messages"]


def build_A0():
    bt = json.load(open(HE / "experiments/tau3-A2bridge/A0/bt_A0.json"))
    seeds, bad = {}, []
    for t in bt:
        traj = "__".join(t["id"].split("__")[:2])
        h = t["initial_state"]["message_history"]
        nat = native_prefix(requests(ORIG / traj), orig_msgs(traj), len(h))
        if nat is None:
            bad.append(t["id"])
            continue
        seeds[t["id"]] = {"native": nat, "ends_with_tool": h[-1]["role"] == "tool"}
    return seeds, bad


def build_coreAB():
    meta = {m["traj"]: m for m in json.load(open(HE / "experiments/tau3-core/AB/meta.json"))}
    seeds, bad = {}, []
    for side in "AB":
        for t in json.load(open(HE / f"experiments/tau3-core/AB/bt_{side}.json")):
            traj = t["id"].split(f"__{side}__")[0]
            h = t["initial_state"]["message_history"]
            i = meta[traj]["step"]
            reqs = requests(ORIG / traj)
            if side == "A":
                nat = native_prefix(reqs, orig_msgs(traj), len(h))
            else:
                pre = native_prefix(reqs, orig_msgs(traj), i)
                nat = None if pre is None else pre + tail_to_native(h[i:])
            if nat is None:
                bad.append(t["id"])
                continue
            seeds[t["id"]] = {"native": nat, "ends_with_tool": h[-1]["role"] == "tool"}
    return seeds, bad


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["A0", "coreAB"])
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    seeds, bad = build_A0() if a.kind == "A0" else build_coreAB()
    Path(a.out).write_text(json.dumps(seeds, ensure_ascii=False))
    print(f"{a.kind}: {len(seeds)} seeds, {len(bad)} not representable: {bad[:10]}")

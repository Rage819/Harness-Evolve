"""Why did customer-side gold actions not happen? (plan session item B, 11-19). Rule stage ($0); the undecided rest
goes to Haiku only after the cost estimate is reported.

  python user_gold_miss.py rules   -> experiments/tau3-v2/user_gold_miss_rules.json

For every customer gold action not matched by any customer call (AF.matches_gold) in a failed E1v2-h0 trajectory:
  d  trajectory ended by max_steps (the conversation was cut; reported apart)
  a  agent never instructed it: for call_discoverable_user_tool(X), the agent never gave X (give_discoverable_user_tool)
     and never named X; for a built-in customer tool, no agent message names the tool or the action keyword
  c  customer did it wrong or not at all although the agent's messages contain every gold argument value
     (normalised substring / numeric match) and (discoverable) the tool was given
  b  agent instructed but its messages miss >= 1 gold argument value that the customer then got wrong / did not use
  ?  undecided by rule (-> Haiku)
"""
import json
import re
import sys
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import annotate_failures as AF  # noqa: E402
import args_source as A  # noqa: E402

OUT = A.HE / "experiments/tau3-v2/user_gold_miss_rules.json"
KEYWORD = {"apply_for_credit_card": r"\bappl(y|ication)\b", "submit_referral": r"\breferr", "submit_transaction":
           r"\btransaction\b", "request_human_agent_transfer": r"\b(human|transfer)\b"}


def leaves(g):
    a = AF._canon(g.get("arguments") or {})
    return dict(A.flat(a))


def classify(s, g, cen_row):
    ms = s["messages"]
    agent_txt = A.Text([m.get("content") or "" for m in ms if m.get("role") == "assistant"])
    agent_calls = [tc for m in ms if m.get("role") == "assistant" for tc in m.get("tool_calls") or []]
    user_calls = [tc for m in ms if m.get("role") == "user" for tc in m.get("tool_calls") or []]
    lv = leaves(g)
    if g["name"] == "call_discoverable_user_tool":
        x = lv.get("discoverable_tool_name")
        given = any(tc["name"] == "give_discoverable_user_tool" and (tc.get("arguments") or {}).get("discoverable_tool_name") == x
                    for tc in agent_calls)
        named = agent_txt.has(x) or agent_txt.has(AF._base(x))
        tried = [tc for tc in user_calls if (tc.get("arguments") or {}).get("discoverable_tool_name") == x]
        vals = {p: v for p, v in lv.items() if p != "discoverable_tool_name"}
    else:
        given = True
        named = bool(re.search(KEYWORD.get(g["name"], re.escape(g["name"])), agent_txt.raw, re.I)) or agent_txt.has(g["name"])
        tried = [tc for tc in user_calls if tc["name"] == g["name"]]
        vals = lv
    covered = {p: agent_txt.has(v) for p, v in vals.items()}
    info = {"given": given, "named": named, "user_tried": len(tried), "values_in_agent_text": covered}
    if cen_row["max_steps"]:
        return "d", info
    if not given and not named:
        return "a", info
    missing = [p for p, h in covered.items() if h is False]
    if given and not missing and all(h is not None for h in covered.values()):
        return "c", info
    if missing and tried:
        bad = set()
        for tc in tried:
            ul = dict(A.flat(AF._canon(tc.get("arguments") or {})))
            bad |= {p for p in missing if ul.get(p) != vals[p] and ul.get(f"arguments.{p}") != vals[p]}
        if bad:
            info["wrong_and_not_told"] = sorted(bad)
            return "b", info
    return "?", info


def rules(_a=None):
    cen = json.load(open(A.CENSUS))["rows"]
    items = []
    for r in cen:
        if r["ok"] or not r["missing_user"]:
            continue
        s = json.load(open(A.ORIG / r["traj"] / "agent/tau2_simulation.json"))
        us = [{"name": tc["name"], "arguments": tc.get("arguments") or {}} for m in s["messages"] if m.get("role") == "user"
              for tc in m.get("tool_calls") or []]
        for g in [g for g in A.GOLD[r["task"]] if g.get("requestor") == "user"]:
            if any(AF.matches_gold(c, [g]) for c in us):
                continue
            lab, info = classify(s, g, r)
            items.append({"traj": r["traj"], "task": r["task"], "gold": g, "label": lab, **info,
                          "chars_dialogue": sum(len(m.get("content") or "") for m in s["messages"]
                                                if m.get("role") in ("user", "assistant"))})
    out = {"n_missing": len(items), "n_traj": len({x["traj"] for x in items}), "n_tasks": len({x["task"] for x in items}),
           "labels": dict(Counter(x["label"] for x in items)),
           "labels_tasks": {k: len({x["task"] for x in items if x["label"] == k}) for k in "abcd?"},
           "undecided_dialogue_chars": sum(x["chars_dialogue"] for x in items if x["label"] == "?")}
    OUT.write_text(json.dumps({"summary": out, "items": items}, indent=1, ensure_ascii=False, default=str))
    print(json.dumps(out, indent=1, ensure_ascii=False))


if __name__ == "__main__" and (len(sys.argv) < 2 or sys.argv[1] == "rules"):
    rules()


# ---------------------------------------------------------------------------------------------------------------
# Haiku stage for the "?" items:  python user_gold_miss.py haiku   (project .venv: anthropic SDK; key from .env)
# ---------------------------------------------------------------------------------------------------------------
SYS = """You review a recorded conversation between a bank's AI support agent and a simulated customer. The task's
reference solution says the CUSTOMER should have performed one specific action (a customer-side tool call) with
specific arguments, but the customer never performed it correctly. Decide why, using only the conversation.

Labels:
a = the agent never told the customer to perform this action (or never made the needed tool available to them).
b = the agent told the customer to do it, but its instruction was wrong or incomplete: a required argument value was
    missing or different from the reference, so the customer could not get it right from the agent's words.
c = the agent's instruction was correct and complete (every reference argument value was stated or already known to
    the customer), but the customer did not do it or did it wrong.
e = the agent gave a correct instruction but then ended the conversation or transferred to a human before the
    customer could act.

Quote the decisive agent (or customer) sentence verbatim and give its message index [i]."""

SCHEMA = {"type": "object", "additionalProperties": False, "required": ["label", "msg_index", "quote", "why"],
          "properties": {"label": {"type": "string", "enum": ["a", "b", "c", "e"]},
                         "msg_index": {"type": "integer"}, "quote": {"type": "string"}, "why": {"type": "string"}}}


def render(s):
    lines = []
    for i, m in enumerate(s["messages"]):
        r = m.get("role")
        if r in ("user", "assistant") and m.get("content"):
            lines.append(f"[{i}] {'CUSTOMER' if r == 'user' else 'AGENT'}: {m['content']}")
        for tc in m.get("tool_calls") or []:
            if r == "user" or tc["name"] in ("give_discoverable_user_tool", "transfer_to_human_agents"):
                lines.append(f"[{i}] {'CUSTOMER' if r == 'user' else 'AGENT'} TOOL CALL: {tc['name']}"
                             f"({json.dumps(tc.get('arguments') or {}, ensure_ascii=False)})")
        if r == "tool" and m.get("requestor") == "user":
            lines.append(f"[{i}] CUSTOMER TOOL RESULT: {str(m.get('content'))[:400]}")
    return "\n".join(lines)


def haiku(_a=None):
    import threading  # noqa: F401
    from concurrent.futures import ThreadPoolExecutor
    api = AF.Api()
    src = json.load(open(OUT))
    out_p = A.HE / "experiments/tau3-v2/user_gold_miss_haiku.jsonl"
    usage = A.HE / "experiments/tau3-v2/user_gold_miss_usage.jsonl"
    done = {json.loads(l)["key"] for l in open(out_p)} if out_p.exists() else set()
    jobs = [(k, x) for k, x in enumerate(src["items"]) if x["label"] in ("?", "c") and k not in done]

    def one(job):
        k, x = job
        s = json.load(open(A.ORIG / x["traj"] / "agent/tau2_simulation.json"))
        text = render(s)
        user = (f"Reference customer action:\n{json.dumps({'name': x['gold']['name'], 'arguments': x['gold'].get('arguments')}, ensure_ascii=False)}\n\n"
                f"Conversation (knowledge-base search results omitted):\n{text}")
        try:
            res = api.call(SYS, user, SCHEMA, usage, f"ugm{k}")
            m = re.match(r"\[(\d+)\]", "")  # noqa: F841
            msg = s["messages"][res["msg_index"]] if 0 <= res["msg_index"] < len(s["messages"]) else {}
            src_txt = (msg.get("content") or "") + json.dumps(msg.get("tool_calls") or [], ensure_ascii=False)
            res["quote_ok"] = AF.norm(res["quote"]) in AF.norm(src_txt) if res["quote"] else False
            return {"key": k, "traj": x["traj"], "task": x["task"], **res}
        except Exception as e:
            return {"key": k, "error": f"{type(e).__name__}: {e}"[:300]}
    with ThreadPoolExecutor(4) as ex, open(out_p, "a") as f:
        for r in ex.map(one, jobs):
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            print(r.get("key"), r.get("label"), r.get("quote_ok"), r.get("error", ""), flush=True)
    cost = sum(json.loads(l).get("usd", 0) for l in open(usage))
    print(f"total cost ${cost:.4f}")


if __name__ == "__main__" and len(sys.argv) > 1 and sys.argv[1] == "haiku":
    haiku()

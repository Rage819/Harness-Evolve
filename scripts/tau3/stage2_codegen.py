"""Stage 2, arm 4: an isolated Haiku 5.5 session writes the policy-based account recommendation tool
(docs/stage2_form_prereg_draft.md §3). Login node, API only.

Isolation: the session's only tools are Read / Glob / Grep / Write / Edit confined to a sandbox that holds
  documents/<prefix>.md  - ALL 698 KB documents, grouped mechanically by file-name prefix (no selection by us)
  open_bank_account_tool.md - the open-account tool description as the agent sees it
No tasks.json, task notes, gold, trajectories or our reports are in the sandbox. Budget <= $1, <= 60 turns.
    .venv/bin/python scripts/tau3/stage2_codegen.py -> experiments/tau3-S2/codegen/{sandbox/, session.json}
"""
import glob, json, re, sys
from collections import defaultdict
from pathlib import Path
import anthropic

HE = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(HE / "scripts/tau3"))
import mh_preflight as MH

DOCS = Path("/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau2-bench/data/tau2/domains/banking_knowledge/documents")
OUT = HE / "experiments/tau3-S2/codegen"
BOX = OUT / "sandbox"
MAX_TURNS, CAP, OUT_MAX = 60, 1.00, 32000
TOOL_DOC = """Tool: open_bank_account_4821
Description: Open a new bank account for a customer.
Parameters:
  - user_id: string (required) - The customer's unique identifier in the system
  - account_type: string (required) - Type of account to open. Must be one of: 'checking' (personal checking), 'savings' (personal savings), 'business_checking', 'business_savings'
  - account_class: string (required) - The full official account class name
"""
TASK = """You are writing a deterministic helper tool for a bank's customer-service agent.

Goal: the agent is about to open a new bank account for a customer. Write a Python module that applies the bank's documented policies to recommend which account to open, so the agent does not have to derive it by hand.

Inputs you have (working directory):
- documents/ : the bank's knowledge base (every document, grouped into files by topic prefix).
- open_bank_account_tool.md : the tool the agent uses to open the account.

Deliverables (write both files in the working directory):
1. policy_tool.py, containing a function `compute_account_recommendation(args: dict) -> dict`.
   - `args` is filled in by the agent from what the customer said and from the customer's records. You decide the fields; make them things an agent can know from a conversation and account records.
   - Return a dict with at least: "account_type", "account_class" (the exact official name the open-account tool expects), "reasons" (short list of the rules applied, each citing the document title), and "missing" (list of inputs that were needed but not provided; empty if none).
   - Base every rule only on the documents. Consider every documented rule that can affect which product is allowed or best for the customer.
   - Pure Python standard library, no file or network access, deterministic, must not raise on missing fields (report them in "missing" instead).
2. tool_spec.json: {"name": "compute_account_recommendation", "description": "...", "parameters": <JSON schema of args, with a description for every field>}.

Work method: survey documents/ with Glob and Grep, read what is relevant, then write the files. Keep the code readable. When done, reply with a short summary of what the tool covers and what it does not.
"""


def build_sandbox():
    (BOX / "documents").mkdir(parents=True, exist_ok=True)
    groups = defaultdict(list)
    for f in sorted(DOCS.glob("*.json")):
        d = json.load(open(f))
        groups[re.sub(r"_\d+$", "", d["id"])].append(d)
    for k, ds in groups.items():
        (BOX / "documents" / f"{k}.md").write_text("\n\n".join(f"# {d['title']}\n(id: {d['id']})\n\n{d['content']}" for d in ds))
    (BOX / "open_bank_account_tool.md").write_text(TOOL_DOC)
    return len(groups)


NUDGE = ("Your previous reply hit the output limit before any file was written, so nothing was saved. Write the files in "
         "several smaller tool calls instead: first Write a skeleton of policy_tool.py (under about 6,000 characters), then "
         "extend it with Edit calls of under about 6,000 characters each, then Write tool_spec.json.")


NUDGE2 = ("Again the whole output budget went into private reasoning and no tool call was made. Keep reasoning brief and "
          "start writing now: make the first Write call (a skeleton of policy_tool.py) in this reply.")
EFFORT = "low" if "--low" in sys.argv else "high"


def main():
    resume = "--resume" in sys.argv
    n = build_sandbox() if not resume else len(list((BOX / "documents").glob("*.md")))
    client = anthropic.Anthropic()
    msgs = [{"role": "user", "content": TASK}]
    log, spent, stop, prev_prompt, new_chars = [], 0.0, "completed", 0, len(TASK)
    if resume:
        prev = json.load(open(OUT / "session.json")); log = prev["calls"]; spent = prev["usd"]
        msgs = json.load(open(OUT / "messages.json"))
        if msgs[-1]["role"] == "assistant" and log and log[-1]["stop"] == "max_tokens":
            msgs = msgs[:-1]
        if not any(b.get("type") == "text" and b.get("text") == NUDGE for b in msgs[-1]["content"] if isinstance(b, dict)):
            msgs[-1]["content"].append({"type": "text", "text": NUDGE})
        else:
            msgs[-1]["content"].append({"type": "text", "text": NUDGE2})
        prev_prompt = log[-1]["prompt_total"]; new_chars = len(NUDGE)
        json.dump(prev, open(OUT / "session_part1.json", "w"), indent=1)
    for turn in range(len(log), MAX_TURNS):
        est_prompt = prev_prompt + new_chars // 3
        m = MH.HI_MULT if est_prompt > 100_000 else 1.0
        if spent + m * (est_prompt * MH.P_IN + OUT_MAX * MH.P_OUT) / 1e6 > CAP:
            stop = "stopped: budget cap (pre-call estimate)"; break
        for x in msgs:
            if isinstance(x["content"], list):
                for b in x["content"]:
                    if isinstance(b, dict): b.pop("cache_control", None)
        if isinstance(msgs[-1]["content"], list) and msgs[-1]["content"]:
            msgs[-1]["content"][-1]["cache_control"] = {"type": "ephemeral"}
        with client.messages.stream(model=MH.MODEL, max_tokens=OUT_MAX, tools=MH.TOOLS, messages=msgs,
                                    thinking={"type": "adaptive"}, output_config={"effort": EFFORT}) as st:
            r = st.get_final_message()
        c, prompt = MH.usd(r.usage); spent += c; prev_prompt = prompt
        log.append({"turn": turn, "prompt_total": prompt, "output": r.usage.output_tokens, "usd": round(c, 5), "stop": r.stop_reason})
        content = [b.model_dump(exclude_none=True) for b in r.content]
        msgs.append({"role": "assistant", "content": content})
        uses = [b for b in r.content if b.type == "tool_use"]
        if not uses:
            break
        res = []
        for b in uses:
            out = MH.run_tool(BOX, b.name, b.input)
            res.append({"type": "tool_result", "tool_use_id": b.id, "content": out})
            log[-1].setdefault("tools", []).append({"name": b.name, "input": {k: (v[:160] if isinstance(v, str) else v) for k, v in b.input.items()}})
        msgs.append({"role": "user", "content": res})
        new_chars = sum(len(json.dumps(x, ensure_ascii=False)) for x in content) + sum(len(x["content"]) for x in res)
    else:
        stop = "stopped: turn cap"
    final = "\n".join(b.get("text", "") for b in msgs[-1]["content"] if isinstance(b, dict) and b.get("type") == "text") if msgs[-1]["role"] == "assistant" else ""
    rec = {"n_doc_groups": n, "stop": stop, "turns": len(log), "usd": round(spent, 4), "final_text": final, "calls": log,
           "files": sorted(str(p.relative_to(BOX)) for p in BOX.glob("*") if p.is_file())}
    (OUT / "session.json").write_text(json.dumps(rec, indent=1, ensure_ascii=False))
    (OUT / "messages.json").write_text(json.dumps(msgs, indent=1, ensure_ascii=False, default=str))
    print(json.dumps({k: v for k, v in rec.items() if k != "calls"}, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()

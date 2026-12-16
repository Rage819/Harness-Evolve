"""Generate the τ³-Banking seed harness workspace (AHE NexAU0 analogue) from tau2's tool schemas.

The seed mirrors tau2's own llm_agent: the system prompt is tau2's SYSTEM_PROMPT with the domain policy
(passed in at run time as `native_instructions`), and the tools are exactly the 15 banking agent tools of the
bm25 retrieval config, each forwarded to the tau2 environment through scripts/tau3/tau3_rpc.py. One addition
(2026-11-12, docs/tau3_E_prereg.md section 10): KB_search results are de-duplicated losslessly within a
conversation -- a document already returned in full is shown again only as its title + id + a pointer to the
earlier search. Without it 69% of returned documents were repeats and 43% of runs overflowed the context.

Usage: python3 scripts/tau3/make_seed.py [--schemas scripts/tau3/banking_tools.bm25.json] [--out agents/tau3_banking_seed]
(the schema file comes from scripts/tau3/dump_tools.py, run in the tau2 venv)
"""
import argparse
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]

AGENT_YAML_HEAD = """type: agent
name: tau3_banking_agent
system_prompt: ./systemprompt.md
system_prompt_type: jinja
tool_call_mode: openai
# per user turn: tool calls the agent may make before it has to reply to the customer
max_iterations: 100
max_context_tokens: 230000

llm_config:
  model: ${env.LLM_MODEL}
  base_url: ${env.LLM_BASE_URL}
  api_key: ${env.LLM_API_KEY}
  max_tokens: 16384
  stream: true
  api_type: openai_chat_completion

tools:
"""

AGENT_YAML_TAIL = """
tracers:
  - import: nexau.archs.tracer.adapters.in_memory:InMemoryTracer
"""

SYSTEM_PROMPT = "{{ native_instructions }}\n"

README = """# τ³-Banking harness (AHE seed)

This workspace is the agent harness for the τ³-Banking customer-service benchmark (tau2-bench
`banking_knowledge`, bm25 retrieval). Each episode is a conversation with a simulated bank customer.

How an episode runs:
- `systemprompt.md` is rendered with `native_instructions`, which holds the benchmark's own instructions and
  the Rho-Bank policy. Keep `{{ native_instructions }}` in the prompt; you may add text before or after it.
- Every time the customer speaks, the agent runs until it replies with plain text (no tool call). That reply
  is sent to the customer, and the customer's answer starts the next run. The agent's history carries over.
- `tools/native.py` forwards each named banking tool (KB_search, user lookups, log_verification, the
  discoverable-tool calls, transfer_to_human_agents, ...) to the benchmark environment. The environment, the
  customer simulator and the grader are outside this workspace and immutable.

Context hygiene in the seed: `KB_search` in `tools/native.py` replaces a document that an earlier search in
the same conversation already returned in full by its title, id and a pointer to that earlier search (the full
text stays earlier in the context). This wrapper is part of the harness and may be changed like any other.

What may change: the system prompt (around the native instructions), tool descriptions, the Python wrappers
in `tools/native.py` (e.g. checks before forwarding a call), additional internal tools, middleware, skills.
What must not change: the LLM configuration, the tracer, the tool *names and arguments* the environment
receives (the environment only knows its own tools), and `tau3_rpc`.
"""


KB_SEARCH_STUB = '''
import re as _re

_KB_SEEN = {}  # doc id -> number of the KB_search call that first returned it (one worker process per conversation)
_KB_CALLS = [0]


def KB_search(**arguments):
    out = invoke('KB_search', arguments)
    if not isinstance(out, str):
        return out
    _KB_CALLS[0] += 1
    k = _KB_CALLS[0]
    parts = _re.split(r"(?m)^(?=\\d+\\. [^\\n]*\\n\\s+ID: )", out)  # doc headers only, not numbered lists inside docs
    kept = []
    for ch in parts:
        m = _re.search(r"^\\s*ID: (\\S+)", ch, _re.M)
        if not m:
            kept.append(ch)
            continue
        doc = m.group(1)
        if doc in _KB_SEEN:
            title = ch.splitlines()[0] if ch.strip() else ""
            kept.append(f"{title}\\n   ID: {doc}\\n   (full text already returned by KB_search call #{_KB_SEEN[doc]} "
                        f"earlier in this conversation)\\n\\n")
        else:
            _KB_SEEN[doc] = k
            kept.append(ch)
    return "".join(kept)
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--schemas", default=str(ROOT / "scripts/tau3/banking_tools.bm25.json"))
    ap.add_argument("--out", default=str(ROOT / "agents/tau3_banking_seed"))
    args = ap.parse_args()
    import yaml  # only for writing; available in the project venv

    schemas = json.load(open(args.schemas))
    out = Path(args.out)
    if out.exists():
        shutil.rmtree(out)
    (out / "tool_descriptions").mkdir(parents=True)
    (out / "tools").mkdir()
    lines, stubs = [], ["from tau3_rpc import invoke\n"]
    for s in schemas:
        f = s["function"]
        name = f["name"]
        tool = {"type": "tool", "name": name, "description": f.get("description", ""),
                "input_schema": f.get("parameters", {"type": "object", "properties": {}})}
        with open(out / "tool_descriptions" / f"{name}.tool.yaml", "w") as fh:
            yaml.safe_dump(tool, fh, sort_keys=False, allow_unicode=True, width=110)
        lines.append(f"  - name: {name}\n    yaml_path: ./tool_descriptions/{name}.tool.yaml\n"
                     f"    binding: tools.native:{name}\n")
        if name == "KB_search":
            stubs.append(KB_SEARCH_STUB)
        else:
            stubs.append(f"\ndef {name}(**arguments):\n    return invoke({name!r}, arguments)\n")
    (out / "code_agent.yaml").write_text(AGENT_YAML_HEAD + "".join(lines) + AGENT_YAML_TAIL)
    (out / "tools" / "__init__.py").write_text("")
    (out / "tools" / "native.py").write_text("".join(stubs))
    (out / "systemprompt.md").write_text(SYSTEM_PROMPT)
    (out / "README.md").write_text(README)
    print(f"wrote {out} with {len(schemas)} tools")


if __name__ == "__main__":
    main()

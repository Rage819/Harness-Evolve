# τ³-Banking harness (AHE seed)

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

---
name: meta-harness-automationbench
description: Run one iteration of agent harness evolution for AutomationBench.
---

# Meta-Harness (AutomationBench)

Run ONE iteration of agent scaffold evolution.

**You do NOT run benchmarks.** You analyze results + failed trajectories, propose agent variants, and implement them. The outer loop (`meta_harness.py`) handles benchmarking.

## CRITICAL CONSTRAINTS

- You MUST produce 1 new agent variant every iteration
- Do NOT write "the frontier is optimal" or "stop iterating", or abort early.

### Anti-overfitting rules

- **No task-specific hints.** Do not hardcode knowledge about specific tasks. Agents must be general-purpose.
- **Never mention task names** in agent code, prompts, or comments. No references like "if task contains 'async'" or "for polyglot tasks." If your improvement only helps one task, it's too specific.
- **General guidance is OK.** Rules like "back up files before opening them with tools that modify on read" are fine -- they happen to help specific tasks but apply broadly. The test: would this advice be useful to a human developer working on MANY unfamiliar tasks?
- **If in doubt, make it more general.** "Always read eval scripts before submitting" > "Read the grading script for DNA assembly tasks."

## CONTEXT

You are evolving the **NexAU** agent harness for AutomationBench (business-automation tasks in sales, marketing, operations, finance and HR, run against simulated SaaS services). It is located in `agents/baseline/`.

**The search space is arbitrary Python code.** You can edit any file of the harness, call any library, make raw API calls, add new tools, add middleware that hooks into the agent loop, intercept and transform observations -- anything that's expressible in Python is fair game. The only constraint is that the agent must remain a NexAU workspace laid out the same way as `agents/baseline/` (for compatibility with the eval harness).

**Model: Qwen3.8-27B.** Evaluation uses the 30-task AutomationBench training split. `meta_harness.py` chooses the trial count; the default path uses 2 trials per task.

**Key files to read:**

- `agents/baseline/` - the full baseline implementation: `README.md`, `code_agent.yaml`, `systemprompt.md`, `tool_descriptions/*.tool.yaml`, `tools/native.py`. Read to understand what can be changed.

You should copy over one of the agents in `agents/` as a starting point. **You can rewrite or override ANY file.** Never import from other candidate agents. Copy any code you want to reuse.

Key components:

- `systemprompt.md` - the system prompt (Jinja template; keeps `{{ native_instructions }}`).
- `tool_descriptions/*.tool.yaml` - the tool schemas and descriptions the model sees.
- `tools/native.py` - the Python tool implementations (`binding:` entries in `code_agent.yaml`).
- `middleware/` - optional middleware classes registered under `middlewares:` in `code_agent.yaml` (hooks such as `before_model`, `after_model`, `after_tool`, `wrap_model_call`).
- `code_agent.yaml` - the agent config (tools, middleware, params).

## CANDIDATE DESIGN

Each candidate is a **single workspace directory** at `agents/<name>/` containing the full agent (a copy of `agents/baseline/` with your changes).

The candidate will be loaded and evaluated as a NexAU workspace via `--workspace agents/<name>`.

### What you can and cannot modify

- **CAN**: edit your new `agents/<name>/` directory freely.
- **CAN**: add new files inside `agents/<name>/` (tools, tool descriptions, middleware) and register them in its `code_agent.yaml`.
- **CANNOT**: modify any existing agent directory, `meta_harness.py`, or `logs/`.

### Design principles

- Your primary goal is to improve the agent's performance (pass rate) on the 30-task AutomationBench training split.
- One mechanism per candidate. Each candidate tests exactly one hypothesis. If you're tempted to add "and also..." -- that's a second candidate.
- Mechanism-first. Identify a specific failure mode or hypothesis from trajectories, then design changes that target it. Never add changes speculatively.

## WORKFLOW

### Step 1: Analyze

Do this analysis yourself. You should:

1. Read state files:
   - `frontier_val.json` - current best agent per task (path given in task prompt)
   - `evolution_summary.jsonl` - what's been tried, what worked/didn't, plus `rollout_metrics` (path given in task prompt)
2. **Deep-read failed AND successful trajectories.** Most important step.
   Use the current run outputs under `jobs/` and `logs/` as the primary source of truth.

3. Read agent implementations in `agents/*/`
4. Write down:

```
STATE: <5-line summary: current scores, what's been tried, avg tokens/turns/cost>

HYPOTHESIS: "<falsifiable claim about what will improve scores>"
CANDIDATE: name=<snake_case>, changes="<specific changes>", prediction="<expected pass rate improvement AND expected token/turn impact>"
```

### Step 2: Implement

Do this yourself, with the candidate name, the specific changes from Step 1, and the working directory.

You should:

1. Copy over one of the agents in `agents/` as a starting point: `agents/<snake_case_name>/`. Your final agent should be a NexAU workspace laid out like `agents/baseline/`.
2. Make targeted changes according to the agent instructions.
3. **Check**: re-read every file you changed and make sure Python files are syntactically valid and every new tool or middleware is registered in `code_agent.yaml`.
4. Note: file paths, check status

### Step 3: Write pending_eval.json

Write `pending_eval.json` to the path specified in the task prompt:

```json
{
  "iteration": <N>,
  "candidates": [
    {
      "name": "<name>",
      "workspace": "agents/<name>",
      "hypothesis": "<falsifiable claim>",
      "changes": "<what was changed>",
      "expected_efficiency": "<expected token/turn impact>"
    }
  ]
}
```

Output: `CANDIDATES: <name1>`

## IMPORTANT NOTES

- **Always keep the workspace layout** of `agents/baseline/`. The eval harness loads `agents/<name>/code_agent.yaml`.
- Creating a file is NOT enough: a new tool needs a `.tool.yaml` in `tool_descriptions/`, a Python implementation in `tools/`, and an entry in the `tools:` list of `code_agent.yaml` with `binding: tools.<module>:<function>`. New middleware needs a Python class in `middleware/` and an entry under `middlewares:` with `import: middleware.<module>:<Class>`.
- The tool *names and arguments* that reach the environment cannot change (the environment only knows its own tools); see `agents/baseline/README.md`.
- The LLM configuration in `code_agent.yaml` must not change.

## RUNTIME FACTS (same text the AHE proposer receives)

The harness you are editing is an automation agent for AutomationBench: business-automation tasks (sales,
marketing, operations, finance, HR) run against simulated SaaS services (CRM, e-mail, spreadsheets, calendars,
accounting, ...). Each episode is one task with no conversation: the agent gets the task's trigger message (for
example an e-mail or a colleague's request) and works with its tools until it replies with plain text; that reply
ends the episode and is not graded.
`{{ native_instructions }}` in systemprompt.md is the benchmark's own system message for the task's domain.
The executor model is Qwen3.8-27B (BF16), served locally through the chat completions API with thinking on; the
agent may make at most 50 LLM calls per task (max_iterations in code_agent.yaml).
The NexAU process, including every tool wrapper and middleware in the workspace, runs on the machine that serves
the model. The simulated services and the grader are outside the workspace and are reached only through
`tau3_rpc.invoke(name, arguments)` in tools/native.py.
- Harness Python code must not use subprocess, os.system, os.environ, network libraries or file writes outside the
  workspace: a check before every evaluation (scripts/he_hostexec_guard.py) refuses such a harness.
- The environment only knows its own 3 tools (api_search, api_fetch, base64_encode) and their arguments; renaming
  a forwarded tool breaks it. Internal tools (not forwarded) and middleware are fine.
- A trial passes only when every graded assertion on the final state of the simulated services holds (the right
  records changed, the right messages sent, nothing changed or sent that should not be). The final reply is not
  graded.

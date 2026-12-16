# AppWorld harness (AHE seed)

This workspace is the agent harness for AppWorld: day-to-day tasks for a "supervisor" across simulated apps
(spotify, venmo, gmail, amazon, phone, file_system, simple_note, splitwise, todoist, ...), solved by writing Python
code that calls the apps' APIs. Each task is one episode with no conversation.

How an episode runs (the seed is AppWorld's official simplified ReAct code agent):
- `systemprompt.md` is rendered with `native_instructions`: AppWorld's own instructions rendered for this task
  (how to use the API docs, a worked example task, the app list, the key instructions), written as blocks that
  start with `USER:` / `ASSISTANT:` lines. Keep `{{ native_instructions }}` in the prompt; you may add text before
  or after it. The run message is the task itself (supervisor name, email, phone number and the task instruction).
- `middleware/react_text_protocol.py` turns this into the model's messages exactly as the official agent does: each
  `USER:` / `ASSISTANT:` block becomes one message (text before the first marker becomes a system message), the
  model replies in text with one ```python code block, the code is run, and the output comes back as a user message
  `Output:` + a code fence. No tool schemas are sent to the model. Each reply becomes one call of the forwarded tool
  `execute_code(code)`.
- `tools/native.py` forwards `execute_code` to the task's AppWorld world (a Python REPL where `apis.<app>.<api>(...)`
  calls the apps). Variables persist between executions.
- The episode ends when the code calls `apis.supervisor.complete_task(...)` (with `answer=` when the task asks a
  question) or after 50 code executions. Then AppWorld's evaluator checks the final state of the app databases (and
  the answer): a trial passes only when every check holds (right changes made, nothing else changed).

What may change: the system prompt (around the native instructions), the middleware (how messages are formatted,
how code is extracted, extra checks), tool descriptions, the Python wrapper in `tools/native.py` (e.g. checks before
forwarding code), additional internal tools, middleware, skills.
What must not change: the LLM configuration, the tracer, the forwarded tool's name `execute_code` and its argument
`code` (the environment only knows that tool), `tau3_rpc` (the episode's connection to the environment), the
AppWorld environment, its 50-execution limit and its evaluator (they are outside this workspace).

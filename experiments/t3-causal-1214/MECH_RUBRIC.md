# Failure-mechanism audit rubric (12-15, τ³ banking_knowledge, h0 runs)

Goal: for every FAILED h0 run, label WHY the run failed at its first divergence from gold. Answer the question "what share of failures is missing-info vs misapplied-rule vs ambiguous-gold vs process?"

## Inputs (read-only)
- `mech_runs.json` (this dir): one row per failed run with these fields:
  - `tid`, `split`;
  - `sim`: path to the run's `tau2_simulation.json`, which holds the full message list;
  - `fam`: coarse family, F1 choice / F2 write-param / F3 extra write / F4 out of steps / F5 process;
  - `first`: message index of the first wrong write, or null;
  - `tool`: the first wrong tool, or the first missing gold tool;
  - `term`: termination reason;
  - `missing`: gold tools never matched.
- Task file (scenario + gold actions): `/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau2-bench/data/tau2/domains/banking_knowledge/tasks/<tid>.json`.
  - Open ONLY the tids assigned to you. The test set is sealed. Never glob or load `tasks.json` or any other task file.
- Policy docs: `.../banking_knowledge/documents/*.json` (field `content`). grep is fine.
- `failure_census.py` / `coverage_h0.py` in this dir show how the first divergence was computed.

## Labels (one primary label per failed run)
- **K — info missing.** The policy text, or the DB/tool fact, that determines the gold action was NOT in the agent's context before the divergence. The agent never retrieved it, or retrieved something else, and the fact was retrievable. Evidence: the governing clause is absent from all earlier tool results.
- **J — misapplied.** The governing text and the needed facts WERE in context before the divergence, the gold action follows uniquely from them under every reasonable reading, and the agent still acted wrongly (wrong arithmetic, wrong condition, ignored a clause, wrong field mapping, wrong account picked).
- **A-pol — gold not derivable from policy.** The docs are contradictory or silent, or the gold needs information that no tool or customer message provides.
- **A-obj — objective ambiguity.** The customer's request admits more than one reasonable reading. Under the agent's reading its action is defensible; gold follows another reading. Example: task_075, where "lowest total ATM fees" either includes or excludes unknown third-party surcharges that rebates offset.
- **P — process/execution.** The agent knew what to do, or the failure is not about a decision, e.g.:
  - ran out of steps (search loops);
  - transferred or ended early;
  - never called the required tool although it said it would;
  - tool-protocol errors (forgot to unlock a discoverable tool, wrong tool name);
  - a lapse while the decision itself was right elsewhere in the same run.
- **U — user simulator.** The simulated customer deviated from its instructions, refused, gave wrong info, or never did its required tool call, and the agent's behaviour was reasonable.
- **G — grader/gold artefact.** The run's actions are equivalent to gold but were scored wrong (argument formatting, order, duplicate harmless call).
- **X — unclear.** Use sparingly, and say why.

If two labels apply, give the primary (the one whose fix would most likely have made the run pass) plus a secondary.

## Procedure per task
1. Read the task file: the scenario and the gold actions.
2. Identify the decision that determines success.
3. Read every failed run of the task in `mech_runs.json`. Go to the first divergence, and if there is none, look for why the gold tool was missing. Check what was in context before it: grep the earlier tool results and customer messages for the governing clause and facts.
4. Label each failed run. Runs of the same task often share a label; still check each one at least briefly. For tasks with 8 failed runs, read at least 4 fully and skim the rest.
5. Note the governing doc id and quote (≤ 2 lines) or the missing fact.

## Output
Write `mech_<group>.json` in this dir:

```
{"<tid>": {"decision": "...", "governing": "doc id + short quote or 'n/a'",
           "runs": [{"sim": "...", "label": "K|J|A-pol|A-obj|P|U|G|X", "secondary": null, "why": "<=30 words"}],
           "task_note": "<=60 words"}}
```

Then report a short summary: per-label run counts and the tasks per label.

Rules:
- No API/LLM calls, no Slurm jobs, no modifying other files.
- Keep python one-liners light and wrap them in `timeout 60` (this is a login node).
- Be skeptical of "J": confirm that the governing text was in context AND that gold is the only reasonable answer.

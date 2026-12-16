"""Generic predicate vocabulary of the v7 core (benchmark-independent; each adapter maps it, README "v7").

  conditions   ctx_*: task-type classes computed by code from what the agent can see (AppWorld: the task text;
               τ³: the customer's first two messages, never the hidden instruction). A condition is never a cause on
               its own: it only scopes one (relations.layer_allowed: a bare ctx_* only against the write-level DB
               check, i.e. "this write, made in a task of this type").
  decision     every write call + the END step (AppWorld: supervisor.complete_task; τ³: transfer_to_human_agents).
  episode      predicates at the END step only (None elsewhere):
                 answer_given      the end call returns an answer (None without an answer channel, τ³)
                 no_write_yet      no successful write before ending
                 target_unwritten  an entity / app named in the visible request was read but never written
                 last_tool_error   the previous tool call / execution failed (discovery only: a veto itself produces
                                   an error output, so it is never an auto-rule target)
  structural   no_provenance, customer_only_value, no_read_*, lacks:<key>:<label>, ... (plugin core, unchanged)
  bench-only   predicates that only one benchmark has (τ³ no_policy_since_turn, ...) stay in its adapter / plugin.

relations.py (shared byte-identical with experiments/causal-evolve-v6-aw) holds the AppWorld names in its constants;
register(bench) adds the END step and episode names of the other benchmarks to those same sets at start-up (a no-op for
AppWorld), so the core files stay identical and the vocabulary is declared here once.
"""
from __future__ import annotations

CONDITIONS = ("ctx_question", "ctx_operation")
EPISODE = ("answer_given", "no_write_yet", "target_unwritten", "last_tool_error")
DISCOVERY_ONLY = ("last_tool_error",)
NAMES = {   # generic name -> the benchmark's predicate name
    "appworld": {"answer_given": "answer_given", "no_write_yet": "no_write_yet",
                 "target_unwritten": "target_app_unwritten", "last_tool_error": "last_exec_error"},
    "tau3": {k: k for k in EPISODE},
    "swe": {k: k for k in EPISODE},   # [swe 12-10] additive (FROZEN.txt)
}
END_STEP = {"appworld": "supervisor.complete_task", "tau3": "transfer_to_human_agents", "swe": "finish"}


def register(bench: str) -> None:
    """Add bench's END step / episode names to relations' sets (idempotent; nothing changes for AppWorld)."""
    import relations as R
    m = NAMES[bench]
    R.DECISION_WTYPES.add(END_STEP[bench])
    R.ENDING_PREDS.update(m[k] for k in EPISODE)
    R.NO_VETO.update(m[k] for k in DISCOVERY_ONLY)

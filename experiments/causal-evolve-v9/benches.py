"""[v8.3 FINAL4 2026-12-11: mw_sha of the FINAL4 plugin files (instantiation sentence).]
Per-benchmark hooks of the v7 loop (the only benchmark switch in loop.py; README "v7").

What differs per
benchmark is behind this table plus the adapter (adapters/<bench>.py, the five calls of adapters/base.py):
  runner     module with task_num / row_seed / usersim / run-row (bench_aw.py, bench_t3.py)
  workspace  module with build / top_tools (workspace.py = AppWorld, workspace_t3.py = τ³)
  plugin     the pinned middleware file and its sha256 (= the runner's guard: guard.py / guard_t3.py)
  agent      one-line description of the agent for the proposer prompt
  dry_src    default pool of h0 runs for dry runs; dry_pool(c) -> {task: [trial dirs]}
  setup(c)   start-up registration (vocab.register; proposer descriptions of the benchmark's predicates)
"""
from __future__ import annotations

import json
from pathlib import Path

X = Path(__file__).resolve().parent
HE = X.parents[1]

AGENT_T3 = ("a customer-service agent for a bank (it talks with a customer and handles the customer's requests by calling "
            "the bank's tools under the bank's policy)")
AGENT_AW = ("a code agent for AppWorld, a simulated world of everyday apps (it solves one task per episode for a "
            "supervisor by writing Python code that calls the apps' APIs, e.g. apis.spotify.login(...), reads the "
            "output and continues; the episode ends with apis.supervisor.complete_task)")

PRED_DESC_T3 = {   # proposer descriptions of the v7 generic predicates on τ³
    "ctx_question": "condition: the customer's first messages ask for information (no action requested); as a "
                    "structure of a write it means 'this write is made for an information request'",
    "ctx_operation": "condition: the customer's first messages ask for an action (close / dispute / change / ...)",
    "no_write_yet": "(transfer_to_human_agents only) no change was made for the customer before handing over",
    "target_unwritten": "(transfer_to_human_agents only) a record type the customer named was looked up but never "
                        "changed before handing over",
    "last_tool_error": "(transfer_to_human_agents only) the previous tool call returned an error",
    "<p>@<ctx>": "structure p only inside condition ctx (e.g. no_write_yet@ctx_operation = handing over an action "
                 "request without having made any change)",
}


def _aw_pool(c) -> dict:
    """Graded h0 runs of the AppWorld pilot (<APPWORLD_ROOT>/experiments/outputs/<run>/tasks/<task>; train / dev)."""
    from adapters.appworld import AW as _AW, EVOLUTION
    pool: dict = {}
    for run in str(c["dry"]["src"]).split(","):
        for q in sorted((_AW / "experiments/outputs" / run.strip() / "tasks").glob("*/evaluation/report.md")):
            td = q.parent.parent
            if td.name in EVOLUTION:
                pool.setdefault(td.name, []).append(td)
    return pool


def _t3_pool(c) -> dict:
    """τ³ h0 trials under dry.src (tau2 simulations; the task id is the trial dir name before '__')."""
    pool: dict = {}
    for q in sorted((HE / c["dry"]["src"]).glob("**/agent/tau2_simulation.json")):
        pool.setdefault(q.parent.parent.name.rsplit("__", 1)[0], []).append(q.parent.parent)
    return pool


def _aw_setup(c) -> None:
    # [v8 2026-12-11] the config's AppWorld protocol must equal the environment's (AW_SPLIT; aw_split.py), and a run
    # dir never switches protocol (aw_split.stamp)
    import os
    import sys as _sys
    _sys.path.insert(0, str(HE / "experiments/appworld-common"))
    import aw_split as _AWS
    want = c.get("aw_split", "std")
    if want != _AWS.name():
        raise SystemExit(f"config is for AW_SPLIT={want}, environment has AW_SPLIT={os.environ.get('AW_SPLIT', 'std')}")
    _AWS.stamp(c["out"])
    import vocab
    vocab.register("appworld")


def _t3_setup(c) -> None:
    import proposer as P
    import relations as R
    import vocab
    from adapters import tau3 as T
    vocab.register("tau3")
    R.END_HINTS.update(T.END_HINTS)   # end-step wording from the adapter (review 4)
    R.END_WRITE_PREDS |= T.END_WRITE_PREDS
    for k, v in PRED_DESC_T3.items():
        P.PRED_DESC.setdefault(k, v)


# [swe 12-10] additive SWE-bench Pro V2 entry (README_swe_design.md; FROZEN.txt). Everything SWE-specific that the shared
# proposer / interventions read (agent text, predicate wording, tool note, placebo pool, end-step hints) is set in
# _swe_setup, which runs only in an SWE loop process; the appworld / tau3 entries and code paths are unchanged.
AGENT_SWE = ("a software-engineering agent (it resolves one issue per episode in a code repository with a single shell "
             "tool, run_shell_command: it reads files, edits them with shell commands or scripts, runs tests, and ends "
             "the episode with a final message without a tool call)")
PRED_DESC_SWE = {
    "missing": "a source file the fix needed was never changed in the run (graded: offline only)",
    "unwanted": "(unused on SWE)",
    "no_read_target": "the edit changes a file that no earlier command of the run displayed or searched",
    "repeated_failing": "two or more earlier commands of the run failed (non-zero exit), or one of the same kind",
    "edits_tests": "the run had already edited a test file before this point",
    "no_test_before_write": "no test or reproduction command was run before this edit",
    "no_write_yet": "(finish only) no source file had been changed when the agent ended the episode",
    "target_unwritten": "(finish only) a file / module named in the issue was looked at but never changed",
    "last_tool_error": "(finish only) the last command before ending the episode failed",
    "no_test_after_write": "(finish only) no test command was run after the last edit",
}
OBJ_DESC_SWE = "write types: edit_source / edit_test / edit_other (file role of the edited files); finish = ending the episode"
BENCH_TEXT_SWE = {"tool_note": "(the agent's only tool is run_shell_command; its description can be edited like a tool "
                               "description).",
                  "check_note": "it stops that command (or the final message) once before it runs and shows a note "
                                "built from this run's own files and commands",
                  "content": "for every task with this structure"}


def _swe_dry_src() -> str:
    """12-10: h0 trials of the selected SWE benchmark's pilot (SWE_BENCH pro2 -> experiments/swe-pro2-pilot/runs, the
    value that was here; rebench -> experiments/swe-rebench-pilot/runs)."""
    import sys as _sys
    _sys.path.insert(0, str(HE / "experiments/swe-common"))
    import bench as _SB
    return str(Path(_SB.cfg()["exp_dir"]).relative_to(HE) / "runs")


def _swe_pool(c) -> dict:
    """SWE h0 trials under dry.src (harbor trial dirs with an agent tracer; V2 train only, adapters/swe.check_task)."""
    from adapters.swe import set_of
    pool: dict = {}
    for q in sorted((HE / c["dry"]["src"]).glob("**/agent/nexau_in_memory_tracer.cleaned.json")):
        td = q.parent.parent
        try:
            task = json.loads((td / "result.json").read_text()).get("task_name")
        except Exception:  # noqa: BLE001
            continue
        if set_of().get(task) == "train":
            pool.setdefault(task, []).append(td)
    return pool


def _swe_setup(c) -> None:
    # 12-10: a config that names its SWE benchmark (configs/swe_rb_v9.json: "swe_bench") runs only under that SWE_BENCH
    import sys as _sys
    _sys.path.insert(0, str(HE / "experiments/swe-common"))
    import bench as _SB
    if c.get("swe_bench") and c["swe_bench"] != _SB.name():
        raise SystemExit(f"config is for SWE_BENCH={c['swe_bench']}, environment has SWE_BENCH={_SB.name()}")
    import proposer as P
    import relations as R
    import vocab
    from adapters import swe as S
    vocab.register("swe")
    R.ENDING_PREDS.add("no_test_after_write")
    R.END_HINTS.update(S.END_HINTS)
    P.PRED_DESC = {**P.PRED_DESC, **PRED_DESC_SWE}
    P.OBJ_DESC = OBJ_DESC_SWE
    P.BENCH_TEXT["swe"] = BENCH_TEXT_SWE
    # 12-10 bug fix (found by the rebench dry check; affected pro2 too): adapters/base.get (parity-pinned, unchanged)
    # knows only tau3 / appworld, so loop.adapter(c) raised KeyError 'swe' at the first build stage. The SWE adapter is
    # registered here, in the SWE-only setup hook; other names go to the original get.
    from adapters import base as AB
    if not getattr(AB.get, "_with_swe", False):
        _orig_get = AB.get

        def _get(name, _o=_orig_get):
            return S.SWEAdapter() if name == "swe" else _o(name)
        _get._with_swe = True
        AB.get = _get


BENCH = {
    "appworld": {"runner": "bench_aw", "workspace": "workspace", "plugin": "middleware/v6_plugin_aw.py",
                 "mw_sha": "549f435dee6ce90e389dc24bdb41820c6d09bb49021a5fb36f05c8b8ae4aeb88", "agent": AGENT_AW,
                 "dry_src": "hepilot_r1,hepilot_r2,hepilot_r3,hepilot_r4,hepilot_r5,hepilot_r6",
                 "dry_pool": _aw_pool, "setup": _aw_setup},
    "tau3": {"runner": "bench_t3", "workspace": "workspace_t3", "plugin": "middleware/v6_plugin_t3.py",
             "mw_sha": "9513d4109cd7688c1a3db6bd9d480d9f84a2cbadcfbf12da040910775344d8e0", "agent": AGENT_T3,
             "dry_src": "experiments/h0-orion-rep", "dry_pool": _t3_pool, "setup": _t3_setup},
    "swe": {"runner": "bench_swe", "workspace": "workspace_swe", "plugin": "middleware/v6_plugin_swe.py",
            "mw_sha": "4a5983762699778226e407d2ffd20770e20e1d1dac98066912f7a72f00fe0ac0", "agent": AGENT_SWE,
            "dry_src": _swe_dry_src(), "dry_pool": _swe_pool, "setup": _swe_setup},
}


def name_of(c) -> str:
    return (c or {}).get("bench", "tau3")


def get(c) -> dict:
    return BENCH[name_of(c)]

"""Corrected rewards for branched runs (see fork_rescore.py for the tau2 gold-db double-application bug).

    apply(s, run_name) -> s with reward_info.reward replaced by the corrected reward (stored value kept as
                          reward_info.reward_stored), if experiments/tau3-forkfix/<run_name>.jsonl has it.
Set FORKFIX=0 to reproduce the old (buggy) numbers."""
import json
import os
from pathlib import Path

DIR = Path(__file__).resolve().parents[2] / "experiments/tau3-forkfix"
_CACHE = {}


def table(run_name):
    if run_name not in _CACHE:
        p = DIR / f"{run_name}.jsonl"
        t = {}
        if p.exists():
            for line in open(p):
                r = json.loads(line)
                if r.get("new") is not None:
                    t[(r["task_id"], r.get("trial"))] = float(r["new"])
        _CACHE[run_name] = t
    return _CACHE[run_name]


def apply(s, run_name):
    if os.environ.get("FORKFIX", "1") == "0":
        return s
    v = table(run_name).get((s["task_id"], s.get("trial")))
    if v is None:
        return s
    if s.get("termination_reason") not in ("agent_stop", "user_stop"):
        return s  # tau2 scores a premature termination 0 regardless of the db (evaluator.py): keep stored
    ri = dict(s.get("reward_info") or {})
    ri.setdefault("reward_stored", ri.get("reward"))
    ri["reward"] = v
    s["reward_info"] = ri
    return s


def orig_ok(traj, stored):
    """Original (un-branched) E1v2-h0 trajectory success, re-scored offline with the same deterministic replay as the
    branches (1/128 DB-basis trajectories disagrees with the stored online score: task_080__6b733e57, 0 -> 1)."""
    if os.environ.get("FORKFIX", "1") == "0":
        return stored
    p = DIR / "E1v2-h0-orig_override.json"
    if "orig" not in _CACHE:
        _CACHE["orig"] = json.load(open(p)) if p.exists() else {}
    v = _CACHE["orig"].get(traj)
    return stored if v is None else (v >= 1.0)

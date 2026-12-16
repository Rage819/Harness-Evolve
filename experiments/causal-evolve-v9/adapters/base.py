"""Per-benchmark adapter interface of the v6 loop (README "适配器接口").

Everything benchmark-specific lives behind this interface; graph.py / relations.py / interventions.py / loop.py and the
plugin core are benchmark-agnostic. An adapter provides:

  name                      "tau3", later "appworld"
  spec()                    the plugin-core spec (middleware/v6_plugin.py): tool_ops (read / write per tool, from the
                            benchmark's tool schema), wrappers (a call that runs another tool), suffix_re, obj_rules
                            (write type -> object type), policy_read, read_objs, error_re, listing_re
  load_run(trial_dir)       -> {"task", "run_id", "passed" (1 / 0 / None = infra), "graph": RunGraph events,
                                "expected": raw grading record (adapter-private), "meta": {...}}
  attach(run, graph)        -> (slots, unattached): deterministic check attachment. A slot is one check attached to
                            one write node (or to a "missing write" node):
                            {"sid", "ctype", "wtype", "obj", "node" (event index | None), "missing", "unwanted",
                             "passed", "actor", "detail"}; checks that cannot be attached go to `unattached` (kept,
                            never forced onto a node)
  trials(job_dir)           trial dirs of one row's job dir
  tasks(split)              task ids of a split ("evolution", "diagnostic"; the test split is refused)

The AppWorld adapter (next step) will implement the same five calls on top of scripts/appworld/ (not written here).
"""
from __future__ import annotations


class Adapter:
    name = "base"

    def spec(self) -> dict:
        raise NotImplementedError

    def load_run(self, trial_dir) -> dict:
        raise NotImplementedError

    def attach(self, run: dict, graph) -> tuple[list, list]:
        raise NotImplementedError

    def trials(self, job_dir) -> list:
        raise NotImplementedError

    def tasks(self, split: str) -> list:
        raise NotImplementedError


def get(name: str) -> Adapter:
    if name == "tau3":
        from adapters.tau3 import Tau3Adapter
        return Tau3Adapter()
    if name == "appworld":
        from adapters.appworld import AppWorldAdapter
        return AppWorldAdapter()
    raise KeyError(f"no adapter {name!r}")

"""SWE adapter of the v7 loop (SWE-bench Pro V2, or SWE-rebench with SWE_BENCH=rebench) (adapters/base.py; design README_swe_design.md). Pure code, no LLM.

Run graph source: agent/nexau_in_memory_tracer.cleaned.json (the agent's own messages: the task message, every
run_shell_command call with its result {content, exit_code, output_dir}); the plugin sees exactly these at call time
(middleware/v6_plugin_swe.py, whose SWERunGraph / classify this adapter uses). Diff truth (offline only): harbor's
hb_steps.jsonl logs every container command with the repo's git diff after it; a tracer call is paired with its
container command by the NexAU result dir (output_dir) in the wrapped command, and the files whose per-file diff
changed are the files that command really wrote (used for check attachment and for auditing the classifier).

Splits: evolution = V2 train, diagnostic = V2 dev; test and reserve are refused everywhere.
"""
from __future__ import annotations

import importlib.util
import json
import re
import sys
from pathlib import Path

from adapters.base import Adapter

X = Path(__file__).resolve().parents[1]
HE = X.parents[1]
# 12-10: SWE_BENCH = rebench (default since 12-10 evening, SWE-rebench) | pro2 (SWE-bench Pro V2, the values that were here), one table in
# experiments/swe-common/bench.py shared by the three SWE arms; the split file is read lazily (set_of)
sys.path.insert(0, str(HE / "experiments/swe-common"))
import bench as _SWE_BENCH  # noqa: E402
_BC = _SWE_BENCH.cfg()
SPLIT = Path(_BC["split"])
DATASET = Path(_BC["dataset"])
SPLITS = {"evolution": "train", "diagnostic": "dev"}

_PS = X / "middleware/v6_plugin_swe.py"
if "v6_plugin_swe_core" in sys.modules:
    PS = sys.modules["v6_plugin_swe_core"]
else:
    _s = importlib.util.spec_from_file_location("v6_plugin_swe_core", _PS)
    PS = importlib.util.module_from_spec(_s)
    sys.modules["v6_plugin_swe_core"] = PS
    _s.loader.exec_module(PS)

_SET_OF = None


def set_of() -> dict:
    global _SET_OF
    if _SET_OF is None:
        _SET_OF = json.loads(SPLIT.read_text())["set_of"]
    return _SET_OF


def check_task(task: str) -> str:
    s = set_of().get(task)
    if s not in ("train", "dev"):
        raise PermissionError(f"SWE task {task!r} refused: in split {s!r}, only train / dev are used")
    return s


def spec() -> dict:
    return {"bench": "swe", "tool_ops": {}, "default_op": "read", "obj_rules": [], "read_objs": [],
            "error_re": r"(?!x)x", "listing_re": r"(?!x)x"}


# ------------------------------------------------------------------ tracer / hb_steps
def tracer_calls(tr: Path) -> tuple[str, list]:
    """(task message, [{command, output, exit_code, output_dir}] in call order) from the agent's tracer."""
    t = json.loads((tr / "agent/nexau_in_memory_tracer.cleaned.json").read_text())
    task_msg, calls, turn = "", [], 0
    for m in t.get("messages") or []:
        if m.get("role") == "user" and not task_msg:
            task_msg = m.get("content") if isinstance(m.get("content"), str) else json.dumps(m.get("content"))
        tcs = m.get("tool_calls")
        if m.get("role") != "assistant" or not isinstance(tcs, list):
            continue
        turn += 1
        for c in tcs:
            par = ((c.get("input") or {}).get("parameters") or {})
            if "command" not in par:
                continue
            out, code = PS.tool_output(c.get("output"))
            r = (c.get("output") or {}).get("result") if isinstance(c.get("output"), dict) else None
            calls.append({"command": str(par["command"]), "output": out, "exit_code": code, "turn": turn,
                          "output_dir": (r or {}).get("output_dir") if isinstance(r, dict) else None})
    return task_msg, calls


DIFF_FILE_RE = re.compile(r"^diff --git a/(\S+) b/(\S+)$", re.M)


def per_file(diff: str) -> dict:
    out, idx = {}, [(m.start(), m.group(2)) for m in DIFF_FILE_RE.finditer(diff or "")]
    for k, (s, f) in enumerate(idx):
        e = idx[k + 1][0] if k + 1 < len(idx) else len(diff)
        out[f] = diff[s:e]
    return out


def status_map(st: str) -> dict:
    """git status --porcelain text -> {path: status code}."""
    out = {}
    for line in (st or "").splitlines():
        if len(line) > 3:
            out[line[3:].split(" -> ")[-1].strip()] = line[:2]
    return out


def diff_truth(tr: Path) -> dict:
    """output_dir -> sorted repo files whose diff changed during that tracer call's container command (git diff text
    is logged at the steps where the diff hash changed)."""
    p = tr / "hb_steps.jsonl"
    if not p.exists():
        return {}
    steps = [json.loads(x) for x in p.read_text().splitlines() if x.strip()]
    cur, cur_st, out = {}, {}, {}
    for s in steps:
        if s.get("kind") != "command":
            continue
        new = cur
        if "git_diff" in s:
            new = per_file(s.get("git_diff") or "")
        st = status_map(s.get("git_status") or "")   # untracked / deleted files are not in git diff
        changed = sorted({f for f in set(cur) | set(new) if cur.get(f) != new.get(f)} |
                         {f for f in set(cur_st) | set(st) if cur_st.get(f) != st.get(f)})
        cur_st = st
        m = re.search(r"/tmp/nexau_bash_tool_results/([0-9a-f]+)/stdout\.txt", s.get("command") or "")
        if m:
            out[f"/tmp/nexau_bash_tool_results/{m.group(1)}"] = changed
        cur = new
    return out


class SWEAdapter(Adapter):
    name = "swe"

    def __init__(self):
        self._spec = spec()

    def spec(self) -> dict:
        return self._spec

    def runtime_extra(self) -> list:
        return PS.CTX_PREDS + PS.EPISODE_PREDS + PS.SWE_PREDS

    def tasks(self, split: str) -> list:
        assert split in SPLITS, f"split {split!r} refused (test / reserve are never used)"
        return sorted(t for t, s in set_of().items() if s == SPLITS[split])

    def trials(self, job_dir) -> list:
        jd = Path(job_dir)
        return sorted(p for p in jd.glob("*/*__*") if p.is_dir() and (p / "result.json").exists()
                      and (p / "agent").is_dir()) + \
            sorted(p for p in jd.glob("*__*") if p.is_dir() and (p / "result.json").exists() and (p / "agent").is_dir())

    def load_run(self, trial_dir) -> dict:
        tr = Path(trial_dir)
        res = json.loads((tr / "result.json").read_text())
        task = res.get("task_name") or tr.name.rsplit("__", 1)[0]
        check_task(task)
        task_msg, calls = tracer_calls(tr)
        g = PS.SWERunGraph(self._spec)
        g.add_customer(task_msg)
        truth = diff_truth(tr)
        first = {}
        for c in calls:
            first.setdefault(c["turn"], len(g.events))
            ev = g.add_command(c["command"], c["output"], c["exit_code"], cut=first[c["turn"]])
            ev["output_dir"] = c["output_dir"]
            ev["true_files"] = truth.get(c["output_dir"]) if c["output_dir"] in truth else None
        grade = {}
        if (tr / "verifier/hb_grade.json").exists():   # V1 grading record
            grade = json.loads((tr / "verifier/hb_grade.json").read_text())
        if (tr / "agent/replay.json").exists():        # [12-10 review] V2 replay record (HB_V2_REGRADE=1)
            grade = {**grade, **{k: v for k, v in json.loads((tr / "agent/replay.json").read_text()).items()
                                 if k in ("capture_error", "capture_rc", "apply_rc", "patch_bytes")}}
        exc = (res.get("exception_info") or {}).get("exception_type")
        passed = None
        try:
            passed = 1 if float((tr / "verifier/reward.txt").read_text().strip() or 0) >= 1.0 else 0
        except Exception:  # noqa: BLE001
            pass
        if (grade.get("status") not in (None, "ok") or grade.get("capture_error") or grade.get("grade_infra")
                or exc in INFRA_EXC):
            passed = None
        tests = {}
        if (tr / "verifier/output.json").exists():
            tests = {x.get("name"): x.get("status") for x in
                     (json.loads((tr / "verifier/output.json").read_text()).get("tests") or [])}
        meta = {}
        try:
            row = json.loads((tr.parents[2] / "row.json").read_text())
            meta["ws"] = row.get("ws")
            wm = Path(row["ws"]) / "v6_meta.json"
            if wm.exists():
                meta.update(json.loads(wm.read_text()))
        except Exception:  # noqa: BLE001
            pass
        fired = []
        pl = tr / "agent/v6_plugin.jsonl"
        if pl.exists():
            for line in pl.read_text().splitlines():
                try:
                    e = json.loads(line)
                except Exception:  # noqa: BLE001
                    continue
                if e.get("event") == "veto":
                    fired.append({"rules": e.get("rules"), "wtype": e.get("wtype")})
        meta["fired"] = fired
        finished = bool(calls) and not (tr / "exception.txt").exists()
        if finished:   # the END step: the final turn without a tool call, a node at the end of the graph
            fe = g.pending_finish()
            g.events.append(fe)
        return {"task": task, "run_id": tr.name, "trial_dir": str(tr), "passed": passed, "graph": g,
                "basis": ["TESTS"] if passed is not None else [], "tests": tests, "grade": grade,
                "finished": finished, "termination": None if finished else "exception", "meta": meta}

    def attach(self, run: dict, g) -> tuple[list, list]:
        """Checks (offline; the gold file list and hunks never reach the proposer or the plugin):
          action  one slot per gold SOURCE file F (the τ³ expected-action analogue, write-local): attached to the FIRST
                  write that really changed F (diff truth); passed = the run's final patch touches F at a gold hunk
                  (old-line ranges overlap; a file the gold creates: the run created it); F never written -> failed slot
                  on a "missing write" node (object-level predicates None there);
          episode run-level, at the finish node only (relations.RUN_CTYPES), passed = run reward.
        Writes to other files get no slot (their run-level outcome is only usable at the END step); counted in
        `unattached`."""
        slots, unatt = [], []
        if run["passed"] is None:
            unatt.append({"kind": "ungraded_run", "detail": str(run.get("grade", {}).get("status"))})
            return slots, unatt
        calls = [e for e in g.events if e["type"] == "call"]
        writes = [e for e in calls if e.get("true_files")]
        ghunks = gold_hunks(run["task"])
        rhunks = patch_hunks(run_patch(Path(run["trial_dir"])))
        gold = [f for f in sorted(ghunks) if PS.file_role(f) == "edit_source"]   # docs / changelog names are arbitrary
        for k, f in enumerate(gold):
            hits = [e for e in writes if f in e["true_files"]]
            base = {"sid": f"a{k}", "ctype": "action", "wtype": PS.file_role(f), "obj": PS.file_role(f),
                    "actor": "agent", "unwanted": False, "literal": None}
            if hits:
                slots.append({**base, "node": hits[0]["i"], "missing": False, "passed": hunks_overlap(ghunks[f], rhunks.get(f)),
                              "detail": "written"})
            else:
                slots.append({**base, "node": None, "missing": True, "passed": False, "detail": "missing"})
        gold_set = set(ghunks)
        other = [e for e in writes if not set(e["true_files"]) & gold_set]
        if other:
            unatt.append({"kind": "other_writes", "n": len(other)})
        ep = {"sid": "ep", "ctype": "episode", "wtype": PS.END_STEP, "obj": "other", "actor": "agent",
              "unwanted": False, "passed": bool(run["passed"]), "literal": None, "detail": "episode"}
        fin = [e for e in calls if e["wtype"] == PS.END_STEP]
        slots.append({**ep, "node": fin[-1]["i"], "missing": False} if fin else {**ep, "node": None, "missing": True})
        return slots, unatt


INFRA_EXC = ("CancelledError", "ImagePullError", "HBInfraError")   # = bench_swe.RERUN_EXC (exact exception_type)


def run_patch(tr: Path) -> Path:
    """The run's final patch: V2 agent/model.patch (the diff that was graded); V1 final_patch.diff otherwise."""
    p = Path(tr) / "agent/model.patch"
    return p if p.exists() else Path(tr) / "final_patch.diff"


HUNK_RE = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+\d+(?:,\d+)? @@", re.M)


def _hunks(diff: str) -> dict:
    """file -> [(old_start, old_end)] ; a created file -> [("new", 0)]."""
    out = {}
    for f, body in per_file(diff).items():
        if re.search(r"^new file mode|^--- /dev/null", body, re.M):
            out[f] = [("new", 0)]
            continue
        out[f] = [(int(a), int(a) + max(int(b or 1), 1) - 1) for a, b in HUNK_RE.findall(body)]
    return out


def gold_hunks(task: str) -> dict:
    check_task(task)
    return _hunks((DATASET / task / "solution/gold_patch.diff").read_text(errors="replace"))


def patch_hunks(p: Path) -> dict:
    return _hunks(p.read_text(errors="replace")) if p.exists() else {}


def hunks_overlap(gold: list, run: list | None) -> bool:
    if not run:
        return False
    if gold and gold[0][0] == "new":
        return bool(run)
    if run and run[0][0] == "new":
        return False
    return any(a <= d and c <= b for a, b in gold for c, d in run)


# success-side wording at the END step (finish) for relations.END_HINTS (registered by benches.py); never names files
END_HINTS = {
    "last_tool_error": lambda v: f"{v['where']}, the last command before finishing had succeeded ({v['ok_last']:.0%}).",
    "write": lambda v: f"{v['where']}, the agent had changed source files before finishing ({v['wrote']:.0%}).",
    "*": lambda v: f"{v['where']}, the agent had changed source files before finishing ({v['wrote']:.0%}).",
}

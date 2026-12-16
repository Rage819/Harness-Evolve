"""AppWorld adapter of the v6 loop (adapters/base.py). Pure code, no LLM. README_appworld.md explains the choices.

Tasks: the evolution set = AppWorld train (90) + dev (57) = 147, from the official split files
data/datasets/{train,dev}.txt. Every other id is refused (tasks(), check_task(), load_run()); the test_normal /
test_challenge id lists are read only to name the refusal, never any test task data, ground truth or log.

Run graph source: AppWorld's own API call log of the run (logs/api_calls.jsonl: method, url, data; logs/
api_responses.jsonl: status + response text, "i" = index into api_calls; written by scripts/appworld/run_eval.py and
experiments/appworld-pilot/run_pilot.py), never the code text. The graph is built by
middleware/v6_plugin_aw.py:graph_from_log, the same function the test-time plugin runs (identical code, identical
input), so the predicates learned offline are those the plugin computes. Read / write per API from its HTTP method in
the API docs (data/api_docs/standard/*.json): GET = read, POST / PUT / PATCH / DELETE = write; auth (login / logout)
= "auth" (neither); supervisor and api_docs calls are never writes except supervisor.complete_task, the terminal
write (its `answer` is a value node). obj = app (the route's resource path is kept on the event as `res`).

Check attachment (draft §2, AppWorld): each requirement of the evaluator's report (evaluation/report.md, passes and
failures) is one check, attached deterministically (attach_checks):
  "assert answers match"       -> the first complete_task call (else a missing complete_task node), ctype action;
  "assert no model changes"    -> failed: one "db" slot per write type the run made (unwanted); passed: nothing to
                                  attach to (unattached "no_changes_passed");
  "model changes match ..." and content requirements -> target apps = apps named in the requirement head (app.Model or
     the app's name; the "ignoring ..." tail is not a target; a failed "model changes match" uses the models of the
     report's diff instead); the run's write types in those apps (all apps if none
     named) are scored by word overlap of the head (CamelCase split, crude stemming, stop words removed) with the API
     name + route resource; best score >= 1 -> the first call of the best type ("matched"); else the run wrote in a
     named app -> the first write of that app ("app_only"); else a failed check -> a "missing write" node whose type
     is the best-overlapping documented write API of the target apps (else "<app>.?"); a passed check without any
     write -> unattached "passed_no_write"; nothing to go on -> unattached "no_target".
  Write types of the run that no check attached to -> "unwanted" slots, ctype "db", outcome = every "model changes" /
  "no model changes" requirement passed (else the run's success).
A check is attached to the FIRST call of its write type: the place where the plugin would act before that write.
"""
from __future__ import annotations

import glob
import importlib.util
import json
import os
import re
import sys
from pathlib import Path

from adapters.base import Adapter

X = Path(__file__).resolve().parents[1]
HE = X.parents[1]
AW = Path(os.environ.get("APPWORLD_ROOT", "/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/appworld"))
DOCS = AW / "data/api_docs/standard"
MW = X / "middleware/v6_plugin_aw.py"
MW_TAU = X / "middleware/v6_plugin.py"
CORE_START = "# ------------------------------------------------------------------ core: values"
CORE_END_TAU = "# ------------------------------------------------------------------ the middleware"
CORE_END_AW = "# ------------------------------------------------------------------ appworld: run graph"

if "v6_plugin_aw_core" in sys.modules:
    PW = sys.modules["v6_plugin_aw_core"]
else:
    _spec = importlib.util.spec_from_file_location("v6_plugin_aw_core", MW)
    PW = importlib.util.module_from_spec(_spec)
    sys.modules["v6_plugin_aw_core"] = PW
    _spec.loader.exec_module(PW)


# ------------------------------------------------------------------ core copy (loop-time identity check)
def core_text(path: Path, end: str) -> str:
    t = Path(path).read_text()
    a = t.index(CORE_START)
    return t[a:t.index(end, a)]


def core_identical() -> bool:
    return core_text(MW_TAU, CORE_END_TAU) == core_text(MW, CORE_END_AW)


def sync_core() -> bool:
    """Re-copy v6_plugin.py's core section into v6_plugin_aw.py (byte copy). Returns True if the file changed."""
    t = MW.read_text()
    a, b = t.index(CORE_START), t.index(CORE_END_AW)
    new = t[:a] + core_text(MW_TAU, CORE_END_TAU) + t[b:]
    if new != t:
        MW.write_text(new)
        return True
    return False


# ------------------------------------------------------------------ splits
def _ids(name: str) -> list:
    p = AW / f"data/datasets/{name}.txt"
    return [x.strip() for x in p.read_text().splitlines() if x.strip()] if p.exists() else []


# [v8 2026-12-11] task protocol from experiments/appworld-common/aw_split.py (AW_SPLIT=std: official train + dev, the
# v7 values; AW_SPLIT=hf: split_hf.json train 90 + val 45 = evolve 135, every split_hf test id refused). "train" /
# "dev" below = aw_split's train / dev (hf: split_hf train / val).
import sys as _sys  # noqa: E402
_sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "experiments/appworld-common"))
import aw_split as _AWS  # noqa: E402

_SETS = _AWS.sets()
SPLITS = {"train": list(_SETS["train"]), "dev": list(_SETS["dev"])}
EVOLUTION = set(_SETS["evolve"])


def check_task(task: str) -> str:
    """Refuse every task outside the protocol's evolve set (its test ids named explicitly)."""
    return _AWS.check_evolve(str(task))


# ------------------------------------------------------------------ spec (from the API docs)
APP_ORDER = ["supervisor", "api_docs", "amazon", "file_system", "gmail", "phone", "simple_note", "splitwise",
             "spotify", "todoist", "venmo"]


def api_docs(docs_dir: Path = DOCS) -> dict:
    out = {}
    for f in sorted(glob.glob(str(Path(docs_dir) / "*.json"))):
        for _, d in json.loads(Path(f).read_text()).items():
            out[f"{d['app_name']}.{d['api_name']}"] = d
    if not out:
        raise FileNotFoundError(f"no API docs under {docs_dir}")
    return out


def op_of(d: dict) -> str:
    app, api, m = d["app_name"], d["api_name"], d["method"].upper()
    if re.fullmatch(r"/[^/]+/auth/(?:token|logout)", d["path"]):
        return "auth"
    if app == "api_docs":
        return "read"
    if app == "supervisor":
        return "write" if api == "complete_task" else ("read" if m == "GET" else "other")
    return "read" if m == "GET" else "write"


def build_spec(docs_dir: Path = DOCS) -> dict:
    docs = api_docs(docs_dir)
    apps = sorted({d["app_name"] for d in docs.values()}, key=lambda a: (APP_ORDER.index(a) if a in APP_ORDER else 99, a))
    routes = []
    for name, d in sorted(docs.items()):
        params = [p["name"] for p in d["parameters"]]
        pld = next((p.get("default") for p in d["parameters"] if p["name"] == "page_limit"), None)
        routes.append([d["method"].upper(), d["path"], name, params, pld])
    return {
        "bench": "appworld",
        "tool_ops": {name: op_of(d) for name, d in sorted(docs.items())},
        "default_op": "other",   # an API not in the docs: neither read nor write (never checked)
        "wrappers": {},
        "suffix_re": None,
        "obj_rules": [[f"^{re.escape(a)}\\.", a] for a in apps],
        "policy_read": None,     # no policy source in AppWorld: no_policy_since_turn = None
        "read_objs": apps,
        "error_re": r"^\s*execution failed",   # unused for API events (error = HTTP status), kept for completeness
        "listing_re": PW.LISTING_RE,
        "drop_args": {"*": ["access_token"], PW.COMPLETE: ["status"]},
        "aw_routes": routes,
    }


# ------------------------------------------------------------------ the evaluator's report
FAILS_HDR = re.compile(r"^─+ Fails ─+$", re.M)
PASSES_HDR = re.compile(r"^─+ Passes ─+$", re.M)


REDACT = HE / "experiments/appworld-common/redact.py"   # shared by all arms (12-10)
_RED = []


def redacted(text: str) -> str:
    """[aw 12-10] The loop reads evaluation reports only through redact_report (idempotent; run_eval already writes
    redacted reports, the AppWorld pilot used by dry runs / replay did not): every arm sees the same report text."""
    if not _RED:
        spec = importlib.util.spec_from_file_location("he_appworld_redact", str(REDACT))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        _RED.append(mod.redact_report)
    return _RED[0](text)


_STEP_HDR = re.compile(r"^#+ (?:Execution|Environment Interaction) (\d+(?:\.\d+)?)\s*$", re.M)


def parse_env_io(text: str) -> list:
    """environment_io.md -> [{code, output, error}] (format of AppWorld _save_environment_io_log)."""
    steps = []
    hdrs = list(_STEP_HDR.finditer(text))
    for k, h in enumerate(hdrs):
        block = text[h.end(): hdrs[k + 1].start() if k + 1 < len(hdrs) else len(text)]
        m = re.search(r"```python\n(.*?)\n```\n\n```\n(.*)\n```", block, re.S)
        code, out = (m.group(1), m.group(2)) if m else ("", "")
        steps.append({"code": code, "output": out, "error": PW.exec_failed(out)})
    return steps


def parse_report(text: str) -> dict:
    """evaluation/report.md -> {n_passed, n_failed, checks: [{passed, head, error}]}."""
    m = re.search(r"Num Passed Tests\s*:\s*(\d+)", text)
    f = re.search(r"Num Failed Tests\s*:\s*(\d+)", text)
    out = {"n_passed": int(m.group(1)) if m else None, "n_failed": int(f.group(1)) if f else None, "checks": []}
    fm = FAILS_HDR.search(text)
    pm = PASSES_HDR.search(text)
    passes = text[pm.end() if pm else 0: fm.start() if fm else len(text)]
    fails = text[fm.end():] if fm else ""
    for part, ok in ((passes, True), (fails, False)):
        for b in re.split(r"^>> (?:Passed|Failed) Requirement\s*$", part, flags=re.M)[1:]:
            head, err, in_head = [], [], True
            lines = b.strip("\n").splitlines()
            j = 0
            while j < len(lines):
                ln = lines[j]
                if in_head and (ln.startswith("```") or ln.startswith("----------")):
                    in_head = False
                if in_head:
                    head.append(ln.strip())
                elif ln.startswith("----------"):
                    err = lines[j + 1:]
                    break
                j += 1
            out["checks"].append({"passed": ok, "head": " ".join(x for x in head if x), "error": "\n".join(err)})
    return out


def check_kind(head: str) -> str:
    h = head.strip().lower()
    if h.startswith("assert answers match"):
        return "answer"
    if h.startswith("assert no model changes"):
        return "no_changes"
    if "model changes match" in h:
        return "changes"
    return "content"


STOP_RAW = ("assert assert match matches obtain added updated removed records record using model models changed changes "
            "have been all from are the and has with ignoring ignore order true false private public data that any "
            "each only not none least one for same their them were was who which this these those its into but than "
            "user users list count number value values field set get new old per also exact exactly should must equal "
            "ids id is in of to be using case cases test tests")


def stem(w: str) -> str:
    for suf in ("ies", "ing", "ed", "es", "s"):
        if w.endswith(suf) and len(w) - len(suf) >= 3:
            w = w[: -len(suf)] + ("y" if suf == "ies" else "")
            break
    return w[:-1] if w.endswith("e") and len(w) > 3 else w


STOP = {stem(w) for w in STOP_RAW.split()}


def words(text: str) -> set:
    t = re.sub(r"([a-z])([A-Z])", r"\1 \2", str(text or ""))
    return {s for s in (stem(x) for x in re.findall(r"[a-z]+", t.lower())) if len(s) >= 3 and s not in STOP}


def head_targets(head: str, apps: list) -> tuple[set, set]:
    """(apps named in the requirement head before "ignoring", content words of that part)."""
    h = re.split(r"\bignoring\b", head, maxsplit=1)[0]
    named = {m.group(1) for m in re.finditer(r"\b(" + "|".join(map(re.escape, apps)) + r")\.[A-Za-z_]", h)}
    low = h.lower()
    named |= {a for a in apps if re.search(rf"\b{re.escape(a)}\b", low) or ("_" in a and a.replace("_", " ") in low)}
    named -= {"supervisor", "api_docs"}
    h2 = re.sub(r"\b(" + "|".join(map(re.escape, apps)) + r")\.", " ", h)
    return named, words(h2)


def diff_models(error: str, apps: list) -> list:
    """Models in the failure diff of a "model changes match" requirement ("In right but not left" = expected changes
    the run did not make, "In left but not right" = changes it should not have made)."""
    out = []
    for m in re.finditer(r"In (?:right but not left|left but not right):\s*\[([^\]]*)\]", error or "", re.S):
        out += re.findall(r"'((?:" + "|".join(map(re.escape, apps)) + r")\.[A-Za-z_]+)'", m.group(1))
    return sorted(set(out))


def write_words(name: str, res: str | None) -> set:
    app, _, api = name.partition(".")
    return words(api.replace("_", " ")) | words(str(res or "").replace("_", " ").replace("/", " "))


# ------------------------------------------------------------------ the adapter
class AppWorldAdapter(Adapter):
    name = "appworld"

    def __init__(self, docs_dir: Path = DOCS):
        self._spec = build_spec(docs_dir)
        self.routes = PW.Routes(self._spec["aw_routes"])
        self.apps = list(self._spec["read_objs"])
        self.doc_writes = {}   # app -> [(name, words)] of documented write APIs (for missing-write node types)
        for row in self._spec["aw_routes"]:
            name = row[2]
            if self._spec["tool_ops"].get(name) == "write" and name != PW.COMPLETE:
                r = self.routes.by_name[name]
                self.doc_writes.setdefault(name.split(".")[0], []).append((name, write_words(name, r["res"])))

    def spec(self) -> dict:
        return self._spec

    def tasks(self, split: str) -> list:
        if split == "evolution":
            return list(_SETS["evolve"])
        if split in ("train", "dev"):
            return list(SPLITS[split])
        raise PermissionError(f"split {split!r} refused (AppWorld: evolution = the protocol's evolve set only; test never used)")

    def trials(self, job_dir) -> list:
        jd = Path(job_dir)
        return sorted(p for p in jd.glob("*/*__*") if p.is_dir() and (p / "result.json").exists()) + \
            sorted(p for p in jd.glob("*__*") if p.is_dir() and (p / "result.json").exists())

    # --- one run
    @staticmethod
    def task_dir_of(trial_dir: Path) -> tuple[Path, str, bool]:
        """(AppWorld task output dir, task id, harbor?) for a run_eval.py trial dir (<task>__<hex>/appworld/tasks/<task>)
        or an AppWorld task output dir itself (<experiment>/tasks/<task>, e.g. the pilot runs)."""
        tr = Path(trial_dir)
        if (tr / "logs").is_dir() and tr.parent.name == "tasks":
            return tr, tr.name, False
        m = re.match(r"^(.+)__[0-9a-f]{8}$", tr.name)
        task = m.group(1) if m else tr.name
        return tr / "appworld" / "tasks" / task, task, True

    @staticmethod
    def task_text(task: str, trial: Path | None = None) -> str:
        """The task message the agent got (run_eval.py: agent/episode.json run_message; else rebuilt from the
        agent-visible specs.json with the official prompt's wording). Ground truth is never read."""
        if trial is not None and (trial / "agent/episode.json").exists():
            try:
                return json.loads((trial / "agent/episode.json").read_text()).get("run_message") or ""
            except Exception:  # noqa: BLE001
                pass
        sp = json.loads((AW / "data/tasks" / check_task(task) / "specs.json").read_text())
        s = sp.get("supervisor") or {}
        return ("Using these APIs, now generate code to solve the actual task:\n\n"
                f"My name is: {s.get('first_name', '')} {s.get('last_name', '')}. My personal email is "
                f"{s.get('email', '')} and phone number is {s.get('phone_number', '')}.\nTask: {sp.get('instruction', '')}\n\n")

    def runtime_extra(self) -> list:
        """[aw 12-10] predicates checkable at call time on AppWorld beyond the core's runtime_preds (loop.runtime_of
        should add these for bench appworld): context + episode-level predicates."""
        return PW.CTX_PREDS + PW.EPISODE_PREDS

    def load_run(self, trial_dir) -> dict:
        tr = Path(trial_dir)
        td, task, harbor = self.task_dir_of(tr)
        check_task(task)
        logs = td / "logs"
        calls = PW.read_jsonl(logs / "api_calls.jsonl") if (logs / "api_calls.jsonl").exists() else []
        resps = PW.read_jsonl(logs / "api_responses.jsonl") if (logs / "api_responses.jsonl").exists() else []
        complete = len({r.get("i") for r in resps}) == len(calls) and (logs / "api_calls.jsonl").exists()
        g = PW.graph_from_log(self._spec, self.task_text(task, tr if harbor else None), calls, resps, self.routes)
        eio = logs / "environment_io.md"
        if eio.exists():   # [aw 12-10] last_exec_error of the complete_task node
            PW.mark_prev_exec(g, [s["output"] for s in parse_env_io(eio.read_text())])
        rp = td / "evaluation/report.md"
        report = parse_report(redacted(rp.read_text())) if rp.exists() else None
        passed = None
        if harbor:
            try:
                passed = 1 if float((tr / "verifier/reward.txt").read_text().strip() or 0) >= 1.0 else 0
            except Exception:  # noqa: BLE001
                passed = None   # infrastructure exception: no grading
        elif report is not None and report["n_failed"] is not None:
            passed = 1 if report["n_failed"] == 0 else 0
        if report is None or not report["checks"]:
            passed_basis = []
        else:
            passed_basis = ["report"]
        meta, fired = {}, []
        if harbor:
            try:
                row = json.loads((tr.parents[2] / "row.json").read_text())
                meta["ws"] = row.get("ws")
                wm = Path(row["ws"]) / "v6_meta.json"
                if wm.exists():
                    meta.update(json.loads(wm.read_text()))
            except Exception:  # noqa: BLE001
                pass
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
        ended = None
        try:
            ended = json.loads((tr / "result.json").read_text()).get("ended") if harbor else None
        except Exception:  # noqa: BLE001
            pass
        run_id = tr.name if harbor else f"{td.parents[1].name}/{task}"
        return {"task": task, "run_id": run_id, "trial_dir": str(tr), "passed": passed, "graph": g,
                "basis": passed_basis, "report": report, "resp_complete": complete, "termination": ended,
                "user_cost": None, "meta": meta}

    # --- check attachment
    def attach(self, run: dict, g) -> tuple[list, list]:
        slots, unatt = [], []
        rep = run.get("report")
        if run["passed"] is None or not run["basis"] or not rep:
            unatt.append({"kind": "ungraded_run", "detail": str(run.get("termination"))})
            return slots, unatt
        calls = [e for e in g.events if e["type"] == "call"]
        writes = [e for e in calls if e["op"] == "write" and e["name"] != PW.COMPLETE]
        first = {}
        for e in writes:
            first.setdefault(e["wtype"], e)
        completes = [e for e in calls if e["name"] == PW.COMPLETE]
        attached_types: set = set()
        changes_ok = []
        for k, ck in enumerate(rep["checks"]):
            kind = check_kind(ck["head"])
            base = {"sid": f"c{k}", "ctype": "action", "kind": kind, "actor": "agent", "unwanted": False,
                    "passed": bool(ck["passed"]), "literal": None, "head": ck["head"][:200]}
            if kind in ("changes", "no_changes"):
                changes_ok.append(bool(ck["passed"]))
            if kind == "answer":
                if completes:
                    slots.append({**base, "wtype": PW.COMPLETE, "obj": "supervisor", "node": completes[0]["i"],
                                  "missing": False, "detail": "answer"})
                else:
                    slots.append({**base, "wtype": PW.COMPLETE, "obj": "supervisor", "node": None, "missing": True,
                                  "detail": "missing"})
                continue
            if kind == "no_changes":   # [aw 12-10] passed or failed: one db slot per write type made (contrast)
                if not writes:
                    unatt.append({"kind": "no_changes_passed" if ck["passed"] else "no_changes_no_write",
                                  "head": ck["head"][:120]})
                    continue
                for w, e in first.items():
                    attached_types.add(w)
                    slots.append({**base, "sid": f"c{k}:{w}", "ctype": "db", "unwanted": True, "wtype": w,
                                  "obj": e["obj"], "node": e["i"], "missing": False, "detail": "no_changes"})
                continue
            named, hw = head_targets(ck["head"], self.apps)
            if kind == "changes" and not ck["passed"]:
                diff = diff_models(ck.get("error") or "", self.apps)
                if diff:   # the report names the models changed wrongly: they are the target
                    named = {m.split(".")[0] for m in diff} - {"supervisor", "api_docs"} or named
                    hw = set().union(*(words(m.split(".", 1)[1]) for m in diff)) or hw
            cand = {w: e for w, e in first.items() if not named or e["obj"] in named}
            score = {w: len(hw & write_words(w, e.get("res"))) for w, e in cand.items()}
            best = max(score.values()) if score else 0
            if best >= 1:
                top = [w for w, s in score.items() if s == best]
                w = min(top, key=lambda x: first[x]["i"])   # tie: the type written first
                attached_types.add(w)
                slots.append({**base, "wtype": w, "obj": first[w]["obj"], "node": first[w]["i"], "missing": False,
                              "detail": "matched"})
                continue
            in_app = [e for e in writes if named and e["obj"] in named]
            if in_app:
                e = in_app[0]
                attached_types.add(e["wtype"])
                slots.append({**base, "wtype": e["wtype"], "obj": e["obj"], "node": e["i"], "missing": False,
                              "detail": "app_only"})
                continue
            if not ck["passed"]:
                pool_apps = sorted(named) or sorted({e["obj"] for e in calls if e["obj"] not in
                                                     ("supervisor", "api_docs", "other")})
                docs = [(n, len(hw & ww)) for a in pool_apps for n, ww in self.doc_writes.get(a, [])]
                docs = [d for d in docs if d[1] >= 1]
                if docs:
                    bs = max(s for _, s in docs)
                    w = sorted(n for n, s in docs if s == bs)[0]
                elif named:
                    w = f"{sorted(named)[0]}.?"
                else:
                    unatt.append({"kind": "no_target", "head": ck["head"][:120], "passed": False})
                    continue
                slots.append({**base, "wtype": w, "obj": w.split(".")[0], "node": None, "missing": True,
                              "detail": "missing"})
                continue
            unatt.append({"kind": "passed_no_write" if not named or not writes else "no_target",
                          "head": ck["head"][:120], "passed": True})
        # [aw 12-10] the episode decision point "end the episode now": one slot per graded run at the complete_task
        # node (missing when the run never ended itself), outcome = the run's outcome (all checks, incl. the
        # missing-change checks that the redacted report no longer lets us attach to a write type)
        ep = {"sid": "ep", "ctype": "episode", "kind": "episode", "wtype": PW.COMPLETE, "obj": "supervisor",
              "actor": "agent", "unwanted": False, "passed": bool(run["passed"]), "literal": None,
              "detail": "episode", "head": ""}
        slots.append({**ep, "node": completes[0]["i"], "missing": False} if completes else
                     {**ep, "node": None, "missing": True})
        db_ok = all(changes_ok) if changes_ok else bool(run["passed"])
        for w, e in first.items():
            if w in attached_types:
                continue
            slots.append({"sid": f"u{e['i']}", "ctype": "db", "kind": "unwanted", "wtype": w, "obj": e["obj"],
                          "actor": "agent", "node": e["i"], "missing": False, "unwanted": True, "passed": bool(db_ok),
                          "detail": "unwanted", "literal": None})
        return slots, unatt

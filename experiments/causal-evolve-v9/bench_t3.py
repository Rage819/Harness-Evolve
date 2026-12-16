"""[causal-evolve-v7] = experiments/causal-evolve-v6/bench_t3.py with guard -> guard_t3.py (v7 τ³ plugin) and the
usage paths below. [causal-evolve-v6] COPY 2026-12-09 of experiments/causal-evolve-v33-t3/bench_t3.py (untouched there). v6 uses only:
row_seed, run-row (the τ³ command; guard = this directory's guard.py), usersim / ledger / check (customer-simulator
cost ledger; the loop's Haiku ledger is <out>/cost_ledger.json; config from this directory's loop.load_config).
Changed: this header; H0_SRC -> the τ³ h0 copy used by workspace.py (the original path no longer exists on orion).
The rest (graded-check text, kinds, prompts) is v3x code kept for reference and is NOT used by v6.

τ³-Banking adapter of the causal-evolve loop (experiments/causal-evolve-t3; PORT_NOTES.md). Everything that depends on
the benchmark is here; loop.py / digest.py / components.py / prompts*.py are the AutomationBench v2 files
(experiments/causal-evolve, frozen) copied with the smallest diffs that call into this module.

  task sets      TRAIN (the 30 tasks of the AHE τ³ loops) and unseen_tasks() (the other 67 banking tasks)
  workspace      H0_SRC (the AHE τ³ seed workspace as AHE runs it), its pinned hashes, the τ³ plugin middleware copy
  runs           outcome() / trial records / NexAU τ³ traces -> normalized messages (customer turns kept and labelled)
  graded checks  failed_checks(): what tau2's grader recorded for a run (reward_info), see PORT_NOTES "What the
                 diagnosis is shown"
  GPU rows       row seeds, the τ³ command (AHE's _build_tau3_cmd on configs/experiments/he-tau3-loop-s730.yaml),
                 `run-row` (one row: guard, run, completeness check, done marker)
  cost           user-simulator spend (tau2 litellm user_cost) per scope; launch / hard checks for run_rows.sh

CLI (HE root):
  .venv/bin/python experiments/causal-evolve-v9/bench_t3.py run-row ARM TASK WS DIR K SEED [--per N]
  .venv/bin/python experiments/causal-evolve-v9/bench_t3.py ledger --config CFG [--check launch|hard --tsv TSV --k K]
  .venv/bin/python experiments/causal-evolve-v33-t3/bench_t3.py hashes        # print h0's tree hashes (h0_hashes.json)
"""
from __future__ import annotations

import argparse
import contextlib
import hashlib
import io
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

X = Path(__file__).resolve().parent
HE = X.parents[1]
TAU = Path("/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau2-bench")
TAU_TASKS = TAU / "data/tau2/domains/banking_knowledge/tasks"      # per-task files = the grader's gold source (read only)

# ------------------------------------------------------------------ task sets
EXP_CFG = "he-tau3-loop-s730"   # AHE τ³ loop config (base he-tau3-shadow.yaml): tau3 section, executor endpoint
# The 30 train tasks of the AHE τ³ loops: = task_names of configs/experiments/he-tau3-loop-s730.yaml (and s310, shadow)
# = experiments/chain2-online-seedA/common.py TASKS30 (tests/test_bench_t3.py checks both).
TRAIN = ["task_001", "task_002", "task_004", "task_005", "task_006", "task_008", "task_017", "task_028",
         "task_029", "task_040", "task_041", "task_044", "task_048", "task_050", "task_053", "task_062",
         "task_066", "task_067", "task_068", "task_070", "task_076", "task_077", "task_081", "task_083",
         "task_088", "task_090", "task_093", "task_095", "task_101", "task_102"]
# The other 67 banking tasks: experiments/heldout-transfer/heldout_tasks.json (frozen 11-26 with its prereg, sha in
# experiments/heldout-transfer/FROZEN_PREREG.txt) = all 97 tasks/task_*.json minus TRAIN (checked in unseen_tasks()).
UNSEEN_SRC = HE / "experiments/heldout-transfer/heldout_tasks.json"   # read only
# Note: task_102 (the only task graded with an NL assertion) ended in an infrastructure error (Tau3TraceMissing) in
# both h0 runs of the AHE s310 loop; it stays in TRAIN (as in AHE), its runs count as infra (None) and are dropped.


def all_tasks() -> list[str]:
    return sorted(p.stem for p in TAU_TASKS.glob("task_*.json"))


def unseen_tasks() -> list[str]:
    u = json.loads(UNSEEN_SRC.read_text())
    assert len(u) == 67 == len(set(u)), "heldout_tasks.json must list 67 distinct tasks"
    assert not set(u) & set(TRAIN), "unseen tasks overlap the train tasks"
    assert sorted(u) == sorted(set(all_tasks()) - set(TRAIN)), "unseen != all banking tasks minus train"
    return list(u)


def task_num(t: str) -> int:
    return int(t.rsplit("_", 1)[1])


# ------------------------------------------------------------------ workspace
H0_SRC = HE / "experiments/tau3-ladder/run/ws/v47de9a54f791"   # [v6] read only: τ³ h0 (= v33-t3 h0_hashes.json)
H0_HASHES = X / "h0_hashes.json"                                                  # pinned tree hashes of H0_SRC
MW_NAME = "causal_plugin_t3"
MW_FILE = f"middleware/{MW_NAME}.py"
MW_IMPORT = f"middleware.{MW_NAME}:CausalPluginMiddleware"
MW_SHA = "c2b71871557323461f824450f411d7f18bde57e6cdb5ff006a9e74818853173f"   # [causal-evolve-v33] onset match + resident slot; sha256 of middleware/causal_plugin_t3.py (guard.py, loop.check_h0); [causal-evolve-v3] v3 edits (scope filter, injection text, matcher retry)
AB_MW = HE / "experiments/causal-evolve/middleware/causal_plugin.py"               # read only: the AB original
AB_MW_SHA = "b0201b667b2dff9874594a31f73eba6a7fc25399398f518b69c71ba39dc0fec9"

# ------------------------------------------------------------------ prompt texts (prompts.py / prompts_v2.py use them)
AGENT = ("a customer-service agent for a bank (it talks with a customer and handles the customer's requests by calling "
         "the bank's tools under the bank's policy)")
LEVEL_DESC = {   # = AB prompts.LEVEL_DESC; "general": the AB domain list -> the banking one
    # [causal-evolve-t3h] "class" = experiments/causal-evolve-h/prompts.py LEVEL_DESC["class"] (12-01:
    # mechanism only; a visible action) with the domain words changed (PORT_NOTES.md §15): "app, department or kind of
    # workflow" -> "bank product, department or kind of customer request"; examples 'in a compliance workflow' -> 'in a
    # dispute case', 'posting to Slack' -> 'calling the cash-back dispute tool', "any outgoing message or record" ->
    # "any record the agent files or changes"; "in any workflow" -> "in any conversation".
    "class": "Class level: remove every task-specific detail (names of people, companies, accounts, products, ids, amounts, "
             "dates, other values). Do not name the bank product, department or kind of customer request unless the "
             "mechanism depends on it (not 'in a dispute case'; not 'calling the cash-back dispute tool' when the "
             "mechanism holds for any record the agent files or changes). The situation names only the mechanism: what "
             "the agent has done or is about to do and where the values come from, so that it is recognised in any "
             "conversation where the same mechanism arises. Write it as a visible action, not as a condition that "
             "something has already happened.",
    "general": "General level: remove every domain concept as well (nothing specific to banking, bank products, customer "
               "service or any business function). The rule speaks only of things any tool-using agent task has: "
               "requests, instructions, records, steps, tool calls and results, confirmations, outputs.",
}
# = the facts of AHE's τ³ evolve_agent_runtime_note (configs/experiments/he-tau3-shadow.yaml) that the AHE proposer
# reads, restated for the diagnosis / implementer (parity: AHE's proposer gets them too)
BENCH_NOTE = ("About this benchmark: each run is a text conversation between the agent and a simulated bank customer. "
              "Every time the customer speaks, the agent works (tool calls) until it replies with plain text, which is "
              "sent to the customer; the conversation history carries over. The system prompt holds the benchmark's own "
              "instructions and the bank policy (not shown here). A run passes when the final bank database state (and, "
              "for some tasks, the required actions) match the expected outcome; what the agent says to the customer is "
              "not graded. Some required actions are done by the customer with a tool the agent gives them.")
# IMPLEMENT_NOTE: first sentence = AHE's τ³ runtime note (configs/experiments/he-tau3-bank-qwen38-haiku55.yaml). The
# discoverable-tool sentence restates tool_descriptions/*discoverable*.tool.yaml: without it the dry-run implementer
# refused 3 of 12 requests as "close_bank_account ... is not among the environment's 15 tools" (PORT_NOTES.md).
IMPLEMENT_NOTE = ("The environment only knows its own 15 tool names and arguments; renaming a forwarded tool breaks it. "
                  "Internal tools (not forwarded) and middleware are fine. The bank's specialised actions named in the "
                  "knowledge base (for example close_bank_account_7392) are not separate tools: the agent unlocks one "
                  "with unlock_discoverable_agent_tool and runs it with call_discoverable_agent_tool(agent_tool_name, "
                  "arguments as a JSON string), so a wrapper of call_discoverable_agent_tool sees which action is called "
                  "and with what arguments; an action the customer must run is handed over with "
                  "give_discoverable_user_tool and then run by the customer, outside the agent. One worker process runs "
                  "one whole conversation, so module-level state in tools/ or middleware/ lasts across all customer "
                  "turns of a run (never across runs); each customer message starts a new agent turn with the history "
                  "kept.")

READ = re.compile(r"^(get|list)_", re.I)
READ_TOOLS = {"KB_search"}


def is_read(name, args=None) -> bool:
    """τ³ read tools: KB_search, get_*, list_*. Everything else (log_verification, transfer, the discoverable-tool
    calls, change_user_email) can change the database or the environment state."""
    return name in READ_TOOLS or bool(READ.match(str(name or "")))


# ------------------------------------------------------------------ outcomes and trial records
def outcome(tr: Path):
    """= experiments/chain2-online-seedA/hold.py outcome(): reward >= 1 -> 1, else 0; no reward: a timeout -> 0 (as
    AHE), any other exception -> None (infrastructure, dropped from rates)."""
    rw = tr / "verifier/reward.txt"
    if rw.exists():
        try:
            return 1 if float(rw.read_text().strip() or 0) >= 1.0 else 0
        except ValueError:
            return None
    ex = (tr / "exception.txt").read_text() if (tr / "exception.txt").exists() else ""
    return 0 if "Timeout" in ex.split(":")[0] else None


def trial_seed(tr: Path):
    try:
        return json.loads((tr / "result.json").read_text()).get("seed")
    except Exception:
        return None


def trials_of(jd: Path) -> list[Path]:
    return sorted(p for p in jd.iterdir() if p.is_dir() and "__" in p.name and (p / "result.json").exists())


def runs_from_job(jd: Path, arm: str, tasks) -> list[dict]:
    """Run records (loop.collect_rows format) of an existing τ³ job dir (dry run: runs of an earlier loop)."""
    out = []
    for tr in trials_of(Path(jd)):
        t = tr.name.rsplit("__", 1)[0]
        if t not in tasks:
            continue
        y = outcome(tr)
        out.append({"arm": arm, "task": t, "run_id": f"{arm}/{tr.name}", "pass": y, "infra": y is None,
                    "src": {"kind": "trial", "dir": str(tr)}, "seed": trial_seed(tr), "fired": firings(tr)})
    return out


def firings(tr: Path) -> dict:
    """= loop.firings (v2, unchanged): the plugin log of one run is <trial>/agent/causal_plugin.jsonl (the middleware's
    log_dir = TAU3_GATE_LOG_DIR = the worker's trace dir, which run_eval.py moves into <trial>/agent/)."""
    p = tr / "agent/causal_plugin.jsonl"
    f = {"injected": [], "n_match": 0, "n_error": 0, "n_veto": 0, "n_block": 0, "logged": p.exists()}
    if not p.exists():
        return f
    inj = []
    for line in p.read_text().splitlines():
        try:
            e = json.loads(line)
        except Exception:
            continue
        ev = e.get("event")
        if ev == "init" and "task" in e:   # [causal-evolve-v3] the task the middleware scoped specific rules to
            f["scope_task"] = e["task"]    # (None: no filter); absent in logs of the older middleware
        if ev == "match":
            f["n_match"] += 1
            inj += e.get("injected") or []
        f["n_retry"] = f.get("n_retry", 0) + (ev == "matcher_retry")   # [causal-evolve-v3]
        f["n_error"] += ev in ("error", "plugin_error", "matcher_init_error")
        f["n_veto"] += ev == "veto"
        f["n_block"] += ev == "arg_check_block"
    f["injected"] = list(dict.fromkeys(inj))
    return f


# ------------------------------------------------------------------ τ³ NexAU traces -> normalized messages
def _parse(v):
    if isinstance(v, str) and v.strip()[:1] in "{[":
        try:
            return _parse(json.loads(v))
        except Exception:
            return v
    if isinstance(v, dict):
        return {k: _parse(x) for k, x in v.items()}
    if isinstance(v, list):
        return [_parse(x) for x in v]
    return v


def _customer_text(content) -> str:
    """A customer turn; several tau2 messages packed by nexau_worker into one JSON list are joined."""
    s = str(content or "")
    if s.strip().startswith("[{"):
        try:
            L = json.loads(s)
            if isinstance(L, list) and all(isinstance(x, dict) for x in L):
                return " | ".join(str(x.get("content") or "") for x in L)
        except Exception:
            pass
    return s


def norm(cleaned: dict) -> list[dict]:
    """NexAU τ³ cleaned trace (scripts/tau3/nexau_worker.py merge_turns) -> normalized messages {role, content,
    tool_calls: [{id, name, arguments}], tool_call_id, opening}. = v2 loop.norm_nexau, plus: the benchmark's opening
    greeting (an assistant message with a `note`, given to the agent as history) is flagged `opening`; user messages
    are customer turns."""
    out = []
    for m in cleaned.get("messages") or []:
        if m.get("role") != "assistant":
            c = _customer_text(m.get("content")) if m.get("role") == "user" else str(m.get("content") or "")
            out.append({"role": m.get("role"), "content": c, "tool_calls": []})
            continue
        if m.get("note"):
            out.append({"role": "assistant", "content": str(m.get("content") or ""), "tool_calls": [], "opening": True})
            continue
        calls, results = [], []
        for t in m.get("tool_calls") or []:
            inp = t.get("input") or {}
            cid = inp.get("tool_call_id") or t.get("id")
            name = str(t.get("name", "")).removeprefix("Tool: ")
            calls.append({"id": cid, "name": name, "arguments": _parse(inp.get("parameters") or {})})
            o = t.get("output")
            if isinstance(o, dict) and "result" in o:
                o = o["result"]
                if isinstance(o, dict) and "result" in o:
                    o = o["result"]
            results.append({"role": "tool", "tool_call_id": cid, "content": o if isinstance(o, str) else
                            json.dumps(o, ensure_ascii=False, default=str), "tool_calls": []})
        out.append({"role": "assistant", "content": str(m.get("content") or "").strip(), "tool_calls": calls})
        out += results
    return out


def run_msgs(run) -> list[dict]:
    s = run["src"]
    assert s["kind"] == "trial", s
    return norm(json.loads((Path(s["dir"]) / "agent/nexau_in_memory_tracer.cleaned.json").read_text()))


def request_of(msgs) -> str:
    """The customer's first message (what the τ³ middleware's state_text() takes as `request`)."""
    return next((m["content"] for m in msgs if m["role"] == "user"), "")


KB_DOC = re.compile(r"(?m)^(?=\d+\. [^\n]*\n\s+ID: )")   # = the seed's tools/native.py KB_search doc split


def kb_text(s: str, cap: int) -> str:
    """A KB_search result: every returned document as `title [id]: content`, each document's content cut to an equal
    share of cap (so all titles stay visible); repeated documents keep the wrapper's pointer text."""
    parts = [p for p in KB_DOC.split(str(s)) if p.strip()]
    if len(parts) <= 1:
        return re.sub(r"\s+", " ", str(s)).strip()
    each = max(60, cap // len(parts))
    out = []
    for p in parts:
        lines = p.strip().splitlines()
        title = lines[0].strip()
        m = re.search(r"ID: (\S+)", p)
        body = p.split("Content:", 1)[1] if "Content:" in p else "\n".join(lines[2:] if m else lines[1:])
        body = re.sub(r"\s+", " ", body).strip()
        body = body if len(body) <= each else body[:each] + " …"
        out.append(f"{title} [{m.group(1) if m else '?'}]: {body}")
    return "KB documents: " + " || ".join(out)


def transcript(msgs, cap=150_000) -> str:
    """= v2 loop.transcript (rule-firing-coverage ab_transcript) for τ³: customer turns are `customer:` lines (AB had
    one `user request:`), the opening greeting is skipped, KB_search results are cut to 300 chars (AB: api_search 150)."""
    out, n, kind = [], 0, {}
    for m in msgs:
        r = m["role"]
        if r == "system" or m.get("opening"):
            continue
        if r == "user":
            n += 1
            out.append(f"[{n}] customer: {m['content']}")
        elif r == "assistant":
            if m.get("content"):
                n += 1
                out.append(f"[{n}] agent: {str(m['content'])[:800]}")
            for x in m["tool_calls"]:
                kind[x["id"]] = x["name"]
                n += 1
                out.append(f"[{n}] agent tool call: {x['name']} {json.dumps(x['arguments'], ensure_ascii=False)[:1500]}")
        elif r == "tool":
            lim = 300 if kind.get(m.get("tool_call_id")) == "KB_search" else 1500
            n += 1
            c = str(m.get("content"))
            out.append(f"[{n}] tool result: {(kb_text(c, lim) if lim == 300 else c)[:lim]}")
    s = "\n".join(out)
    return s if len(s) <= cap else s[:cap // 2] + "\n…[middle of the transcript cut]…\n" + s[-cap // 2:]


# ------------------------------------------------------------------ graded checks
def reward_info(tr: Path) -> dict | None:
    """tau2's grading record of a run: verifier/test-stdout.txt (scripts/tau3/run_eval.py writes reward,
    termination_reason, reward_basis, db_check, action_checks, reward_breakdown, info there: the file AHE's τ³
    debugger and proposer read); the communicate / environment / NL checks, which test-stdout.txt leaves out, from
    agent/tau2_simulation.json reward_info (also in the trial dir AHE's proposer can open). None if neither exists."""
    ri = None
    try:
        ri = json.loads((Path(tr) / "verifier/test-stdout.txt").read_text())
    except Exception:
        pass
    try:
        s = json.loads((Path(tr) / "agent/tau2_simulation.json").read_text())
        si = dict(s.get("reward_info") or {})
        si["termination_reason"] = s.get("termination_reason")
        if ri is None:
            return si
        for k in ("communicate_checks", "env_assertions", "nl_assertions"):
            ri.setdefault(k, si.get(k))
    except Exception:
        pass
    return ri


def _cut(s, n):
    return s if len(s) <= n else s[:n] + " …"


def ahe_debugger_view(tr: Path) -> str:
    """Exactly the verifier text AHE's τ³ debugger gets for a failed rollout (evolve_ahe.py: test-stdout.txt, last
    4000 chars, then _build_verifier_context: last 60 lines)."""
    p = Path(tr) / "verifier/test-stdout.txt"
    try:
        text = p.read_text(errors="replace").strip()
    except OSError:
        return ""
    if len(text) > 4000:
        text = "... (truncated) ...\n" + text[-4000:]
    lines = text.strip().splitlines()
    return "\n".join(lines[-60:]) if len(lines) > 60 else text.strip()


# ------------------------------------------------------------------ [causal-evolve-t3h] DB-record differences
# dbdiff_t3.py (tau2 venv; deterministic, $0) compares a run's final DB with the expected one record by record; the loop
# computes it for each run F before its DEBUG prompt (ensure_dbdiff, cached in <out>/dbdiff.json) and failed_checks
# turns it into one line per differing record (table, record, direction, fields; no values). kinds.py maps the lines.
TAU_PY = TAU / ".venv/bin/python"
DBDIFF_PY = X / "dbdiff_t3.py"
DBDIFF: dict = {}   # trial dir (str) -> dbdiff_t3 result; filled by load_dbdiff / ensure_dbdiff
UNGRADED = "(not part of this task's reward)"
NOT_GRADED_RUN = "(not graded: the run ended before grading)"
DB_HEAD_NA = "(no record-level comparison available)"
PHRASE = {("required", True): "not created as required", ("required", False): "not changed as required",
          ("wrong", True): "created with wrong values", ("wrong", False): "changed with wrong values",
          ("unwanted", True): "created when it must not be", ("unwanted", False): "changed when it must not be"}


def load_dbdiff(path) -> dict:
    DBDIFF.clear()
    p = Path(path)
    if p.exists():
        DBDIFF.update(json.loads(p.read_text()))
    return DBDIFF


def ensure_dbdiff(path, trial_dirs, timeout=1800) -> dict:
    """DB-record differences of the given trial dirs: loaded from the cache file `path`; missing ones computed with
    dbdiff_t3.py in the tau2 venv (one process for all, stdout discarded), then cached. A run whose comparison fails is
    cached as {"error": ...} (failed_checks then shows the DB check line without records)."""
    load_dbdiff(path)
    miss = [d for d in dict.fromkeys(str(x) for x in trial_dirs) if d not in DBDIFF]
    if miss:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(f"{p.name}.part{os.getpid()}")
        env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "VIRTUAL_ENV", "PYTHONHOME")}
        err = "dbdiff_t3.py produced no result"
        new = {}
        ab = {str(Path(d).resolve()): d for d in miss}   # the subprocess runs in TAU: absolute paths, keyed back
        try:
            r = subprocess.run([str(TAU_PY), str(DBDIFF_PY), str(tmp.resolve()), *ab], cwd=str(TAU), env=env,
                               stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, timeout=timeout, check=False)
            new = {ab.get(k, k): v for k, v in json.loads(tmp.read_text()).items()} if tmp.exists() else {}
            if not new:
                err += f" (rc {r.returncode}: {r.stderr.decode(errors='replace')[-200:]})"
        except (subprocess.TimeoutExpired, OSError, ValueError) as ex:
            err = f"dbdiff_t3.py failed: {type(ex).__name__}"
        finally:
            tmp.unlink(missing_ok=True)
        for d in miss:
            DBDIFF[d] = new.get(d) or {"error": err}
        w = p.with_name(f"{p.name}.tmp{os.getpid()}")
        w.write_text(json.dumps(DBDIFF, indent=1))
        w.replace(p)
    return {str(d): DBDIFF.get(str(d)) for d in trial_dirs}


def db_lines(d: dict, cap: int, suffix: str) -> list[str]:
    """One line per differing record (kinds.py parses them); created records are numbered per table."""
    out, n = [], {}
    for r in d["records"][:cap]:
        created = bool(r.get("created"))
        if created:
            n[r["table"]] = n.get(r["table"], 0) + 1
        ident = f"(new record {n[r['table']]})" if created else str(r.get("id"))
        existence = created and r["direction"] in ("required", "unwanted")
        fs = list(r.get("fields") or [])
        fl = "" if existence or not fs else f" (fields: {', '.join(fs[:8])}{', …' if len(fs) > 8 else ''})"
        out.append(f"DB record {PHRASE[(r['direction'], created)]}: {r['table']} {ident}{fl}" + (f" {suffix}" if suffix else ""))
    if len(d["records"]) > cap:
        out.append(f"… {len(d['records']) - cap} more DB records differ")
    return out


def failed_checks(tr, cap=12, view="structured") -> list[str]:
    """What tau2's grader found wrong in one run, as lines. view "structured" (default): termination, reward basis,
    DB check, every expected action that was NOT matched (name, requestor, gold arguments, compared arguments), the
    count of matched ones (names only), failed communicate / environment / NL checks; <= cap action lines.
    view "ahe_debugger": the verbatim text AHE's τ³ debugger sees (ahe_debugger_view). See PORT_NOTES for parity.
    [causal-evolve-t3h] + the DB-record lines (DBDIFF, see ensure_dbdiff): after "DB check failed", one line per record
    that differs from the expected final state (<= cap); also for a run that ended before grading when its task is
    graded on the DB ("not graded" suffix); lines of checks that are not part of the task's reward carry the suffix
    "(not part of this task's reward)" (expected actions of a DB-graded task too), so kinds.py can tell them apart."""
    if view == "ahe_debugger":
        v = ahe_debugger_view(tr)
        return [v] if v else []
    ri = reward_info(Path(tr))
    if not ri:
        return []
    out = [f"run ended by: {ri.get('termination_reason')}; reward {ri.get('reward')}; reward basis "
           f"{ri.get('reward_basis') or 'none (no checks were run)'}"]
    basis = ri.get("reward_basis") or []
    db = ri.get("db_check")
    dd = DBDIFF.get(str(tr)) or {}
    recs = dd.get("records") if isinstance(dd.get("records"), list) else None
    if isinstance(db, dict) and db.get("db_match") is False:
        sfx = "" if "DB" in basis else UNGRADED
        if recs:
            out.append(f"DB check failed: the final bank database differs from the expected final state in "
                       f"{len(recs)} record{'s' if len(recs) != 1 else ''}" + (f" {sfx}" if sfx else ""))
            out += db_lines(dd, cap, sfx)
        else:
            out.append("DB check failed: the final bank database differs from the expected final state"
                       + (f" {sfx}" if sfx else f" {DB_HEAD_NA}"))
    elif not basis and recs and "DB" in (dd.get("task_basis") or []):
        out.append(f"DB comparison {NOT_GRADED_RUN}: the final bank database differs from the expected final state in "
                   f"{len(recs)} record{'s' if len(recs) != 1 else ''}")
        out += db_lines(dd, cap, NOT_GRADED_RUN)
    acts = [a for a in ri.get("action_checks") or [] if isinstance(a, dict)]
    miss = [a for a in acts if not a.get("action_match")]
    hit = [a for a in acts if a.get("action_match")]
    for a in miss[:cap]:
        x = a.get("action") or {}
        ca = x.get("compare_args")
        out.append(_cut(f"expected action not matched ({'by the customer' if x.get('requestor') == 'user' else 'by the agent'}"
                        f", {a.get('tool_type')}): {x.get('name')} {json.dumps(x.get('arguments') or {}, ensure_ascii=False)}"
                        + (f" (compared arguments: {', '.join(ca)})" if ca else ""), 600)
                   + ("" if "ACTION" in basis else f" {UNGRADED}"))
    if len(miss) > cap:
        out.append(f"… {len(miss) - cap} more expected actions not matched")
    if acts:
        out.append(f"expected actions matched: {len(hit)} of {len(acts)}"
                   + (f" ({', '.join(dict.fromkeys(str((a.get('action') or {}).get('name')) for a in hit))})" if hit else "")
                   + ("" if "ACTION" in basis else " (action checks are not part of this task's reward)"))
    for key, label in (("communicate_checks", "communicate check"), ("env_assertions", "environment assertion"),
                       ("nl_assertions", "NL assertion")):
        for c in ri.get(key) or []:
            if isinstance(c, dict) and c.get("met") is False or isinstance(c, dict) and c.get("passed") is False:
                out.append(_cut(f"{label} failed: {json.dumps(c, ensure_ascii=False)}", 400))
    return out


# ------------------------------------------------------------------ GPU rows: seeds, command, one row
PURPOSE = {"rows": 0, "gate": 1, "final": 2}


def row_seed(base: int, purpose: str, rnd: int, task: str, block: int = 0) -> int:
    """tau2 --seed of one row: a function of (purpose, round, task, block) only, never of the arm, so arms of the same
    task block run with the same per-trial seeds (tau2 derives the trial seeds from it)."""
    assert 0 <= block < 10 and 0 <= rnd < 100
    return int(base) + PURPOSE[purpose] * 1_000_000 + rnd * 10_000 + task_num(task) * 10 + block


_A = None


def A():
    """loops/ahe/evolve_ahe imported lazily (as chain2 hold.py): it loads HE/.env (override=True; nothing printed)."""
    global _A
    if _A is None:
        sys.path.insert(0, str(HE / "loops/ahe"))
        with contextlib.redirect_stdout(io.StringIO()):
            import evolve_ahe as mod
        _A = mod
    return _A


def exp_config() -> dict:
    with contextlib.redirect_stdout(io.StringIO()):
        return A().load_config(str(HE / "configs/experiments" / f"{EXP_CFG}.yaml"))


def sub_env(cfg) -> dict:
    """= chain2 hold.sub_env: os.environ with LLM_* from the config's agent llm (the job's vLLM)."""
    env = os.environ.copy()
    llm = A().get_llm_config(cfg, role="agent")
    for k_, v in (("api_key", "LLM_API_KEY"), ("base_url", "LLM_BASE_URL"), ("model", "LLM_MODEL")):
        if llm.get(k_):
            env[v] = llm[k_]
    return env


def tau3_cmd(cfg, ws, jobs_dir, tasks, k, n_conc, seed) -> list[str]:
    """= chain2 hold.tau3_cmd: AHE's _build_tau3_cmd with task_names / harbor k, n_concurrent / tau3 seed set."""
    c = json.loads(json.dumps(cfg))
    c["task_names"] = list(tasks)
    c["harbor"] = dict(c.get("harbor") or {}, k=k, n_concurrent=n_conc)
    c["tau3"] = dict(c["tau3"], seed=seed)
    return A()._build_tau3_cmd(c, Path(ws), c.get("agent_config_filename", "code_agent.yaml"), Path(jobs_dir))


def job_complete(jobs: Path, k: int) -> bool:
    """A row is complete when one of its job dirs has finished_at and k trials (as chain2 hold.job_done)."""
    for jd in sorted(Path(jobs).glob("20??-??-??__??-??-??")) if Path(jobs).exists() else []:
        try:
            r = json.loads((jd / "result.json").read_text())
        except Exception:
            continue
        if r.get("finished_at") and int(r.get("n_trials") or 0) >= k:
            return True
    return False


def run_row(arm, task, ws, d, k, seed, per) -> int:
    d, ws = Path(d), Path(ws)
    if (d / "done").exists():
        print(f"skip {arm} {task}")
        return 0
    import guard_t3 as guard   # [v7]
    hits = guard.check(ws)
    if hits:
        print(f"guard failed {ws}: {hits[:3]}")
        return 1
    if d.exists():
        d.rename(d.with_name(d.name + f".partial-{int(time.time())}"))
    d.mkdir(parents=True)
    cfg = exp_config()
    cmd = tau3_cmd(cfg, ws, d / "jobs", [task], int(k), int(per), int(seed))
    (d / "row.json").write_text(json.dumps({"arm": arm, "task": task, "ws": str(ws), "k": int(k), "seed": int(seed),
                                            "per": int(per), "exp_config": EXP_CFG, "cmd": cmd,
                                            "started": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=1))
    with open(d / "run_eval.log", "a") as fh:
        p = subprocess.Popen(cmd, cwd=str(HE), env=sub_env(cfg), stdout=fh, stderr=subprocess.STDOUT,
                             start_new_session=True)

        def stop(signum, frame):   # the run_rows watchdog (cost cap) or the job end: stop the whole tau2 group
            with contextlib.suppress(Exception):
                os.killpg(p.pid, signal.SIGTERM)
            sys.exit(3)
        signal.signal(signal.SIGTERM, stop)
        rc = p.wait()
    ok = job_complete(d / "jobs", int(k))
    print(f"eval {arm} {task} k={k} seed={seed} exit={rc} complete={ok} {time.strftime('%H:%M')}")
    if ok:
        (d / "done").write_text("")
        return 0
    return 1


# ------------------------------------------------------------------ cost: user simulator (+ the loop's Haiku ledger)
def _sims(p: Path) -> list:
    try:
        return json.loads(p.read_text()).get("simulations") or []
    except Exception:
        return []


def usersim(out: Path) -> dict:
    """tau2's litellm user_cost summed over every tau2/results.json under out (all rows, partial dirs of restarted rows
    included: those simulations were paid), split into scope "final" (out/final/...) and "loop" (rounds + gates)."""
    res = {"loop": {"usd": 0.0, "n": 0}, "final": {"usd": 0.0, "n": 0}}
    out = Path(out)
    if out.exists():
        for p in out.rglob("tau2/results.json"):
            sc = "final" if (out / "final") in p.parents else "loop"
            for s in _sims(p):
                res[sc]["usd"] += float(s.get("user_cost") or 0)
                res[sc]["n"] += 1
    return res


def _rows(tsv: Path) -> list:
    out = []
    for line in Path(tsv).read_text().splitlines() if Path(tsv).exists() else []:
        p = line.split("\t")
        if len(p) >= 5 and p[4]:
            out.append({"dir": Path(p[3]), "k": int(p[4])})
    return out


def ledger(c: dict) -> dict:
    """Spend of one seed (config c, loop.load_config): Haiku stages (cost_ledger.json) + user simulator per scope."""
    out = Path(c["out"])
    try:
        haiku = json.loads((out / "cost_ledger.json").read_text())["spent"]
    except Exception:
        haiku = 0.0
    us = usersim(out)
    n = us["loop"]["n"] + us["final"]["n"]
    est = max(float(c["usersim"]["est_per_run"]), (us["loop"]["usd"] + us["final"]["usd"]) / n if n else 0.0)
    return {"haiku_stages": round(haiku, 4), "usersim_loop": round(us["loop"]["usd"], 4), "usersim_loop_runs": us["loop"]["n"],
            "usersim_final": round(us["final"]["usd"], 4), "usersim_final_runs": us["final"]["n"],
            "loop_spent": round(haiku + us["loop"]["usd"], 4), "loop_cap": c["haiku"]["total_cap"],
            "final_spent": round(us["final"]["usd"], 4), "final_cap": c["usersim"]["final_cap"], "est_per_run": round(est, 5)}


def inflight(tsv: Path) -> int:
    """Runs of started, not done rows of tsv that have not saved a simulation yet."""
    n = 0
    for r in _rows(tsv):
        d = r["dir"]
        if (d / "done").exists() or not d.exists():
            continue
        have = max([len(_sims(p)) for p in d.glob("jobs/*/tau2/results.json")] or [0])
        n += max(0, r["k"] - have)
    return n


def check(c: dict, kind: str, tsv: Path | None = None, k: int = 0) -> tuple[bool, str]:
    """launch: spent + est * (in-flight runs of tsv + k) <= cap of the tsv's scope; hard: spent < cap."""
    L = ledger(c)
    final = tsv is not None and (Path(c["out"]).resolve() / "final") in Path(tsv).resolve().parents
    spent, cap = (L["final_spent"], L["final_cap"]) if final else (L["loop_spent"], L["loop_cap"])
    if kind == "hard":
        return spent < cap, f"{'final' if final else 'loop'} spent {spent:.4f} vs cap {cap}"
    need = spent + L["est_per_run"] * ((inflight(tsv) if tsv else 0) + k)
    return need <= cap, f"{'final' if final else 'loop'} spent {spent:.4f} + in flight/next {need - spent:.4f} vs cap {cap}"


# ------------------------------------------------------------------ hashes
def tree_hashes(d: Path) -> dict:
    return {str(p.relative_to(d)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(Path(d).rglob("*")) if p.is_file() and "__pycache__" not in p.parts}


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run-row")
    for a in ("arm", "task", "ws", "dir", "k", "seed"):
        r.add_argument(a)
    r.add_argument("--per", type=int, default=int(os.environ.get("PER", "1")))
    lg = sub.add_parser("ledger")
    lg.add_argument("--config", required=True)
    lg.add_argument("--check", choices=["launch", "hard"])
    lg.add_argument("--tsv")
    lg.add_argument("--k", type=int, default=0)
    sub.add_parser("hashes")
    a = ap.parse_args()
    if a.cmd == "run-row":
        sys.exit(run_row(a.arm, a.task, a.ws, a.dir, a.k, a.seed, a.per))
    if a.cmd == "hashes":
        print(json.dumps({"src": str(H0_SRC), "files": tree_hashes(H0_SRC)}, indent=1))
        return
    sys.path.insert(0, str(X))
    import loop
    c = loop.load_config(a.config)
    if a.check:
        ok, msg = check(c, a.check, Path(a.tsv) if a.tsv else None, a.k)
        print(("LEDGER OK " if ok else "LEDGER STOP ") + a.check + ": " + msg, flush=True)
        sys.exit(0 if ok else 3)
    L = ledger(c)
    print(json.dumps(L, indent=1))


if __name__ == "__main__":
    sys.path.insert(0, str(X))
    main()

#!/usr/bin/env python3
"""Verifier-output failure summary for the main experiment (user decision 12-02: ON for every arm's evolve loop;
docs/baseline_fidelity_audit_2026-12-02.md, AHE table row 4). Written 2026-12-02. No API, no GPU, stdlib only.

Why: AHE's debugger (loops/ahe/evolve_ahe.py, unchanged upstream code) reads verifier/test-stdout.txt, keeps the last
4000 characters and then only the last 60 lines. On TerminalBench the verifier is pytest, whose output ENDS with the
failure summary, so nothing decisive is lost. Our adapters write the decisive part at the TOP:
  - AutomationBench (scripts/automationbench/run_eval.py): {"passed", "score", "ended", "assertions": [...]}; a failing
    assertion near the top falls outside the last 60 lines;
  - τ³ (scripts/tau3/run_eval.py): {"reward", "termination_reason", "reward_basis", "db_check", "action_checks", ...};
    db_check (the reward on DB-basis tasks) is at the top of a 200-400 line file.
This module appends a short pytest-style summary at the END of that file, the same way for every arm (AHE,
Meta-Harness, our method), so every debugger / proposer that reads the file sees the decisive lines.

Format: the file stays VALID JSON. The summary is spliced in as the LAST key of the top-level object,
"failure_summary": [<one string per line>], directly before the closing brace; every byte before it is unchanged.
So every existing reader that json.loads the file (our method's digest.failed_checks, bench_t3.reward_info,
Meta-Harness's copy to test_output.txt) keeps working and ignores the extra key, while raw-text readers (AHE) see the
summary as the file's last lines. Lines are capped (MAX_FAILED listed checks, MAX_LINE chars each, MAX_CHARS in all)
so the whole summary always fits AHE's 4000-char / 60-line window.

Idempotent: a file whose object already has "failure_summary" is never touched again. A file that is not a JSON
object, or is neither the AutomationBench nor the τ³ format, is left untouched (reported). Writes are atomic
(tmp + os.replace). Final-evaluation runs do not need it (they are only scored, never read by a loop).

Use in a loop: after a round's evaluation has written its job dir and BEFORE any debugger / proposer reads it:
    sys.path.insert(0, "<HE>/experiments/main-split"); from verifier_summary import apply_tree; apply_tree(jobs_dir)
  or from the shell (any python >= 3.8, stdlib only):
    python experiments/main-split/verifier_summary.py apply <jobs_dir> [<jobs_dir> ...]
Read-only helpers:
    python experiments/main-split/verifier_summary.py show <test-stdout.txt>    # AHE debugger view before / after
    python experiments/main-split/verifier_summary.py check <dir> [...]          # visibility of failing checks, before / after
Readers that want the original object: load_json(path) (drops the summary key).
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

KEY = "failure_summary"
HEAD = "=== short test summary info (verifier) ==="
MAX_FAILED = 20      # listed failing checks; the rest are counted in one "... and N more" line
MAX_LINE = 200       # characters per line
MAX_CHARS = 3000     # whole summary (AHE keeps the last 4000 characters, then the last 60 lines)
AHE_CHARS, AHE_LINES = 4000, 60
STATUSES = ("added", "already", "not_json", "unknown_format")


# ------------------------------------------------------------------ formatting helpers
def _cut(s, n: int = MAX_LINE) -> str:
    s = " ".join(str(s).split())
    return s if len(s) <= n else s[: n - 3] + "..."


def _val(v) -> str:
    if isinstance(v, str):
        return repr(v)
    return json.dumps(v, ensure_ascii=False, sort_keys=True, separators=(",", ":"), default=str)


def _params(p) -> str:
    if not isinstance(p, dict):
        return "" if p in (None, "", {}) else _val(p)
    return ", ".join(f"{k}={_val(v)}" for k, v in p.items())


def _num(x) -> str:
    try:
        return f"{float(x):.2f}"
    except (TypeError, ValueError):
        return str(x)


def detect(obj) -> str | None:
    """'ab' (scripts/automationbench/run_eval.py), 'tau3' (scripts/tau3/run_eval.py) or None."""
    if not isinstance(obj, dict):
        return None
    if "assertions" in obj and "score" in obj:
        return "ab"
    if "db_check" in obj or "reward_basis" in obj or "action_checks" in obj:
        return "tau3"
    return None


def _capped(head: list, failed: list, tail: list) -> list:
    """head + up to MAX_FAILED failed lines + '... and N more' + tail; every line <= MAX_LINE and the whole summary
    <= MAX_CHARS (failed lines dropped from the end until it fits)."""
    head, failed, tail = [_cut(x) for x in head], [_cut(x) for x in failed], [_cut(x) for x in tail]
    keep = min(len(failed), MAX_FAILED)
    while True:
        more = len(failed) - keep
        out = head + failed[:keep] + ([f"... and {more} more (listed in full above)"] if more else []) + tail
        if sum(len(x) + 8 for x in out) <= MAX_CHARS or keep == 0:   # +8: JSON quotes, comma, indent, escapes
            return out
        keep -= 1


# ------------------------------------------------------------------ AutomationBench
def ab_line(a: dict) -> str:
    return _cut(f"FAILED {a.get('type')}: {_params(a.get('params'))}")


def ab_lines(obj: dict) -> list:
    A = obj.get("assertions")
    ended = obj.get("ended")
    if not isinstance(A, list):
        return [HEAD, f"NO GRADE: the run ended with an exception before grading (ended: {ended})",
                "=== no assertions graded ==="]
    graded = [a for a in A if isinstance(a, dict) and not a.get("excluded")]
    excl = sum(1 for a in A if isinstance(a, dict) and a.get("excluded"))
    failed = [a for a in graded if not a.get("passed")]
    tail = [f"=== {len(failed)} failed, {len(graded) - len(failed)} passed, {excl} excluded (not graded); "
            f"score {_num(obj.get('score'))}; run ended: {ended} ==="]
    return _capped([HEAD], [ab_line(a) for a in failed], tail)


# ------------------------------------------------------------------ τ³
def _action_text(act: dict) -> str:
    act = act or {}
    name = act.get("name")
    args = act.get("arguments") or {}
    if name == "call_discoverable_agent_tool" and isinstance(args, dict):
        inner = args.get("arguments")
        try:
            inner = json.loads(inner) if isinstance(inner, str) else inner
        except ValueError:
            pass
        return f"{args.get('agent_tool_name')}({_params(inner)})"
    return f"{name}({_params(args)})"


def tau3_lines(obj: dict) -> list:
    reward = obj.get("reward")
    basis = [str(b) for b in (obj.get("reward_basis") or [])]
    term = obj.get("termination_reason")
    dc = obj.get("db_check")
    acts = [a for a in (obj.get("action_checks") or []) if isinstance(a, dict)]
    if reward is None and dc is None:
        return [HEAD, f"NO GRADE: no reward (termination: {term})", "=== nothing graded ==="]
    head = [HEAD, f"reward {_num(reward)} (reward basis: {', '.join(basis) or 'none'}); termination: {term}"]
    if isinstance(dc, dict):
        ok = bool(dc.get("db_match"))
        head.append(f"{'PASSED' if ok else 'FAILED'} db_check ({'graded' if 'DB' in basis else 'not part of the reward'}):"
                    f" db_match={str(ok).lower()} -- the final database {'equals' if ok else 'differs from'} the gold"
                    f" database")
    word = "FAILED" if "ACTION" in basis else "NOT MATCHED (not part of the reward)"
    bad = [a for a in acts if not a.get("action_match")]
    fl = [f"{word} gold action {(a.get('action') or {}).get('action_id')}: {_action_text(a.get('action'))}" for a in bad]
    info = obj.get("info") if isinstance(obj.get("info"), dict) else {}
    fl += [f"{k} checks: {_val(info[k])}" for k in ("env", "nl", "communicate") if info.get(k) not in (None, [], {})]
    try:
        passed = reward is not None and float(reward) >= 1.0
    except (TypeError, ValueError):
        passed = False
    tail = [f"=== {'passed' if passed else 'failed'}: reward {_num(reward)}; db_match="
            f"{str(dc.get('db_match')).lower() if isinstance(dc, dict) else 'n/a'}; "
            f"{len(bad)} of {len(acts)} gold actions not matched ==="]
    return _capped(head, fl, tail)


def summary_lines(obj) -> list | None:
    kind = detect(obj)
    return ab_lines(obj) if kind == "ab" else tau3_lines(obj) if kind == "tau3" else None


# ------------------------------------------------------------------ splice / apply
def render(text: str) -> tuple[str, str]:
    """(new text, status in STATUSES). Pure function: 'added' only when the summary was spliced in."""
    try:
        obj = json.loads(text)
    except ValueError:
        return text, "not_json"
    if not isinstance(obj, dict):
        return text, "not_json"
    if KEY in obj:
        return text, "already"
    lines = summary_lines(obj)
    if lines is None:
        return text, "unknown_format"
    s = text.rstrip()
    trail = text[len(s):]
    body = s[:-1].rstrip()        # a JSON object ends with "}"
    inner = json.dumps({KEY: lines}, ensure_ascii=False, indent=1)[1:-1].strip("\n")   # ' "failure_summary": [...]'
    new = body + ("\n" if body == "{" else ",\n") + inner + "\n}" + trail
    chk = json.loads(new)
    assert chk == {**obj, KEY: lines} and list(chk)[-1] == KEY, "splice changed the object"
    assert new.startswith(body), "splice changed a byte before the summary"
    return new, "added"


def apply_file(path) -> str:
    p = Path(path)
    new, st = render(p.read_text(errors="replace"))
    if st == "added":
        tmp = p.with_name(p.name + ".vs_tmp")
        tmp.write_text(new)
        os.replace(tmp, p)
    return st


def verifier_files(root) -> list:
    """Every <trial>/verifier/test-stdout.txt under root (a jobs dir, a job dir or a trial dir)."""
    root = Path(root)
    if (root / "verifier/test-stdout.txt").exists():
        return [root / "verifier/test-stdout.txt"]
    return sorted(root.rglob("verifier/test-stdout.txt"))


def apply_tree(*roots) -> dict:
    """Apply to every verifier file under the roots; returns counts per status (idempotent)."""
    out = dict.fromkeys(STATUSES, 0)
    for r in roots:
        for f in verifier_files(r):
            out[apply_file(f)] += 1
    return out


def load_json(path_or_text) -> dict:
    """The verifier object without the summary key (a path, or the file's text)."""
    t = path_or_text
    if isinstance(t, Path) or not str(t).lstrip().startswith(("{", "[")):
        t = Path(t).read_text(errors="replace")
    obj = json.loads(t)
    if isinstance(obj, dict):
        obj.pop(KEY, None)
    return obj


# ------------------------------------------------------------------ what AHE's debugger sees (read only)
def ahe_view(text: str) -> str:
    """= evolve_ahe.py: strip, keep the last 4000 chars (with its marker), then _build_verifier_context's last 60 lines."""
    text = text.strip()
    if len(text) > AHE_CHARS:
        text = "... (truncated) ...\n" + text[-AHE_CHARS:]
    lines = text.strip().splitlines()
    return "\n".join(lines[-AHE_LINES:]) if len(lines) > AHE_LINES else text.strip()


def _flat(s: str) -> str:
    return "\n".join(x.strip() for x in s.splitlines())


def visible(obj, view: str) -> tuple[int, int]:
    """(failing items visible in the view, failing items).
    AB: items = failing graded assertions; visible = its whole raw JSON block, or its summary line, is in the view.
    τ³: item = the DB check of a DB-basis run; visible = 'db_match' is in the view."""
    kind = detect(obj)
    if kind == "tau3":
        n = int(isinstance(obj.get("db_check"), dict) and "DB" in (obj.get("reward_basis") or []))
        return (int(n and "db_match" in view), n)
    if kind != "ab":
        return 0, 0
    items = [a for a in obj.get("assertions") or [] if isinstance(a, dict) and not a.get("excluded") and not a.get("passed")]
    fv = _flat(view)
    seen = 0
    for a in items:
        raw = _flat(json.dumps(a, ensure_ascii=False, indent=1, default=str))
        seen += raw in fv or json.dumps(ab_line(a), ensure_ascii=False) in view
    return seen, len(items)


def check(*roots) -> dict:
    """Read-only: over failing runs (reward.txt 0) under the roots, failing items visible to AHE's debugger before
    (the file without a summary) and after (the same text rendered with the summary). Nothing is written."""
    tot = {"failing_runs_with_items": 0, "items": 0, "visible_before": 0, "visible_after": 0,
           "runs_all_visible_before": 0, "runs_all_visible_after": 0}
    for r in roots:
        for f in verifier_files(r):
            rw = f.parent / "reward.txt"
            if not rw.exists() or rw.read_text().strip() != "0":
                continue
            text = f.read_text(errors="replace")
            try:
                raw = json.loads(text)
            except ValueError:
                continue
            if isinstance(raw, dict) and KEY in raw:   # already summarised: rebuild the text without it
                obj = load_json(text)
                text = text[: text.rfind(f'"{KEY}"')].rstrip().rstrip(",") + "\n}"
            else:
                obj = raw
            b, n = visible(obj, ahe_view(text))
            a, _ = visible(obj, ahe_view(render(text)[0]))
            if n:
                tot["failing_runs_with_items"] += 1
                tot["items"] += n
                tot["visible_before"] += b
                tot["visible_after"] += a
                tot["runs_all_visible_before"] += b == n
                tot["runs_all_visible_after"] += a == n
    return tot


def main(argv) -> int:
    if len(argv) < 2 or argv[0] not in ("apply", "show", "check"):
        print(__doc__)
        return 2
    cmd, args = argv[0], argv[1:]
    if cmd == "apply":
        print(json.dumps(apply_tree(*args)))
    elif cmd == "show":
        text = Path(args[0]).read_text(errors="replace")
        new, st = render(text)
        print(f"===== AHE debugger view BEFORE ({len(text.splitlines())} lines in the file) =====")
        print(ahe_view(text))
        print(f"===== AHE debugger view AFTER (status {st}; nothing written) =====")
        print(ahe_view(new))
    else:
        print(json.dumps(check(*args), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))

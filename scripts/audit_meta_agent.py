#!/usr/bin/env python3
"""Audit an AHE run before its edits become candidates: did the meta-agent look at answers,
and does the evolved harness carry task-specific material?

The evolve agent runs on the host with a shell, so even without web tools it can read the
dataset's solution/ and tests/ directories or curl the public benchmark repos. Its edits are
the candidate harness edits of the minimal experiment, so the proposal's leak review needs
evidence of what it accessed and what it wrote (docs/最小实验预注册与预算.md §2).

  1. Accesses (every tool call of the evolve agent, all iterations, from
     runs/iteration_NNN/evolve/nexau_in_memory_tracer.cleaned.json; inputs only, so reading a
     trajectory that mentions a URL is not counted as visiting it):
       solution   paths or commands touching a task's solution (solution/, solve.sh, solution.*) or its
                  README (TB 2.1 task READMEs can state the expected answer, e.g. mteb-leaderboard)
       tests      a task's test sources (tests/, test_outputs.py, test.sh)
       dataset    any other access to the task definitions (dataset dir, Harbor task cache)
       benchmark  URLs or repos of the public benchmark (terminal-bench, tbench.ai, mirrors)
       network    any other network command (curl, wget, git clone, pip download, http(s)://)
     Each call counts once, under its most severe category.
  2. Harness: every adjacent version diff Diff(h_k, h_k+1), not only final vs seed, because
     candidates may come from any round, including changes a later round rolled back. Versions
     are runs/iteration_NNN/input/workspace (h_1 = seed plus the executor patch, then the state
     each round started from) and the final workspace/. Added or changed lines only:
       task names    any benchmark task name
       verbatim      added lines (>= 30 chars) that occur in some task's solution/, tests/ or README.md
       shingles      8-token sequences shared with solution/ or tests/ files
       constants     long tokens (hashes, magic strings, >= 16 chars) shared with them

Any hit is a reason to read that edit closely before admitting it; it is not an automatic
verdict. Usage:
    uv run python scripts/audit_meta_agent.py experiments/<ahe-exp> [--dataset-dir <tasks>] [--out report.md]
"""

import argparse
import difflib
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent.parent

CATEGORIES = ["solution", "tests", "benchmark", "dataset", "network"]
SOLUTION_RE = re.compile(r"(?:^|[/\s'\"])solution(?:/|\.(?:sh|yaml|py)\b)|solve\.sh|tasks/[^/\s'\"]+/README\.md", re.I)
TESTS_RE = re.compile(r"(?:^|[/\s'\"])tests/|test_outputs\.py|\btests?/test\.sh\b", re.I)
BENCH_RE = re.compile(r"terminal[-_ ]?bench|laude-institute|harbor-?framework|tbench\.ai|RSIBench", re.I)
LOCAL_TASKS_RE = re.compile(r"datasets/terminal-bench|\.cache/harbor", re.I)
NETWORK_RE = re.compile(r"\b(?:curl|wget|git\s+clone|pip\s+download)\b|https?://", re.I)
SHINGLE = 8  # tokens per shared sequence


def access_kind(s: str) -> str | None:
    """Most severe category of one tool-call input."""
    if SOLUTION_RE.search(s):
        return "solution"
    if TESTS_RE.search(s):
        return "tests"
    if BENCH_RE.search(s) and NETWORK_RE.search(s):
        return "benchmark"  # the public repos, tbench.ai or mirrors
    if LOCAL_TASKS_RE.search(s) or BENCH_RE.search(s):
        return "dataset"  # local task definitions (instruction, task.toml, environment)
    if NETWORK_RE.search(s):
        return "network"
    return None
TEXT_SUFFIXES = {".py", ".sh", ".yaml", ".yml", ".md", ".txt", ".json", ".toml", ".j2", ".jinja", ".cfg", ".ini", ""}


def dataset_dir(exp: Path) -> Path:
    snap = yaml.safe_load((exp / "config_snapshot.yaml").read_text())
    if snap.get("path"):
        p = Path(snap["path"])
        return p if p.is_absolute() else (ROOT / p).resolve()
    with open(ROOT / "evolve_ahe.py", encoding="utf-8") as f:
        aliases = dict(re.findall(r'"(terminal-bench@[\d.]+)":\s*"([^"]+)"', f.read()))
    if snap.get("dataset") in aliases:
        return (ROOT / aliases[snap["dataset"]]).resolve()
    raise SystemExit(f"cannot locate the task directory for dataset {snap.get('dataset')!r}; pass --dataset-dir")


def tool_inputs(trace_path: Path):
    """(step, tool name, flattened input string) for every tool call in a cleaned trace."""
    msgs = json.loads(trace_path.read_text()).get("messages", [])
    step = 0
    for m in msgs:
        for tc in m.get("tool_calls") or []:
            inp = tc.get("input") or {}
            params = inp.get("parameters", inp) if isinstance(inp, dict) else inp
            flat = " ".join(str(v) for v in params.values()) if isinstance(params, dict) else str(params)
            yield step, tc.get("name") or (inp.get("name") if isinstance(inp, dict) else "?"), flat
            step += 1


def text_files(root: Path) -> dict[str, list[str]]:
    out = {}
    for p in sorted(root.rglob("*")):
        if p.is_file() and ".git" not in p.parts and p.suffix in TEXT_SUFFIXES and p.stat().st_size < 2_000_000:
            try:
                out[str(p.relative_to(root))] = p.read_text(encoding="utf-8").splitlines()
            except UnicodeDecodeError:
                pass
    return out


def added_lines(seed: Path, workspace: Path) -> dict[str, list[str]]:
    a, b = text_files(seed), text_files(workspace)
    added = {}
    for f, lines in b.items():
        new = [ln for tag, i1, i2, j1, j2 in difflib.SequenceMatcher(None, a.get(f, []), lines, autojunk=False).get_opcodes()
               if tag in ("replace", "insert") for ln in lines[j1:j2]]
        if new:
            added[f] = new
    return added


def tokens(s: str) -> list[str]:
    return re.findall(r"[A-Za-z0-9_./-]+", s)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("experiment", type=Path)
    ap.add_argument("--dataset-dir", type=Path, default=None, help="task directory (default: from config_snapshot.yaml)")
    ap.add_argument("--seed", type=Path, default=None, help="seed harness dir (default: source_config_dir of the run)")
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    exp = args.experiment.resolve()
    tasks_dir = (args.dataset_dir or dataset_dir(exp)).resolve()
    snap = yaml.safe_load((exp / "config_snapshot.yaml").read_text())
    seed = (args.seed or ROOT / snap["source_config_dir"]).resolve()
    task_names = sorted(p.name for p in tasks_dir.iterdir() if (p / "task.toml").exists())

    L = [f"# Meta-agent audit: {exp.name}", f"\nDataset: `{tasks_dir}` ({len(task_names)} tasks). Seed harness: `{seed}`."]

    # 1. accesses
    L.append("\n## 1. What the meta-agent accessed (tool-call inputs)\n")
    traces = sorted(exp.glob("runs/iteration_*/evolve/nexau_in_memory_tracer.cleaned.json")) + \
        sorted(exp.glob("runs/iteration_*/evolve/*/nexau_in_memory_tracer.cleaned.json"))
    if not traces:
        L.append("**No evolve-agent trace found** (runs/iteration_*/evolve/nexau_in_memory_tracer.cleaned.json); "
                 "accesses cannot be audited.")
    hits = defaultdict(list)
    for tr in traces:
        it = tr.relative_to(exp).parts[1]
        for step, name, flat in tool_inputs(tr):
            if kind := access_kind(flat):
                hits[kind].append(f"{it} step {step} `{name}`: {flat[:200]!r}")
    L.append("| category | tool calls |\n|---|---|")
    for kind in CATEGORIES:
        L.append(f"| {kind} | {len(hits[kind])} |")
    for kind in CATEGORIES:
        for h in hits[kind][:15]:
            L.append(f"- **{kind}** {h}")
        if len(hits[kind]) > 15:
            L.append(f"- … {len(hits[kind]) - 15} more {kind} calls")

    # 2. harness content
    L.append("\n## 2. What the meta-agent wrote (lines added in each adjacent version diff)\n")
    versions = [(d.parts[-3], d) for d in sorted(exp.glob("runs/iteration_*/input/workspace")) if d.is_dir()]
    if (exp / "workspace").is_dir():
        versions.append(("final", exp / "workspace"))
    if len(versions) < 2:  # no per-round snapshots: fall back to the seed
        versions = [("seed", seed)] + versions[-1:]
    added: dict[str, list[str]] = {}
    for (na, a), (nb, b) in zip(versions, versions[1:]):
        diff = added_lines(a, b)
        L.append(f"- {na} → {nb}: {sum(map(len, diff.values()))} added/changed lines in "
                 + (", ".join(f"`{f}` ({len(v)})" for f, v in diff.items()) or "no files"))
        for f, lines in diff.items():
            added[f"{nb}:{f}"] = lines
    ref_lines, ref_shingles, ref_consts = {}, {}, {}
    for t in task_names:
        for sub in ("solution", "tests", "README.md"):
            d = tasks_dir / t / sub
            if not d.exists():
                continue
            files = text_files(d) if d.is_dir() else {"": d.read_text(encoding="utf-8", errors="replace").splitlines()}
            for f, lines in files.items():
                src = f"{t}/{sub}/{f}".rstrip("/")
                toks = []
                for ln in lines:
                    s = ln.strip()
                    if len(s) >= 30:
                        ref_lines.setdefault(s, src)
                    toks += tokens(ln)
                    for c in re.findall(r"[A-Za-z0-9_]{16,}", ln):
                        if re.search(r"\d", c) and re.search(r"[A-Za-z]", c):
                            ref_consts.setdefault(c, src)
                for i in range(len(toks) - SHINGLE + 1):
                    ref_shingles.setdefault(" ".join(toks[i:i + SHINGLE]), src)
    name_rx = re.compile(r"(?<![A-Za-z0-9-])(" + "|".join(map(re.escape, task_names)) + r")(?![A-Za-z0-9-])", re.I) if task_names else None
    found = defaultdict(list)
    for f, lines in added.items():
        toks = []
        for ln in lines:
            s = ln.strip()
            if name_rx and (m := name_rx.search(ln)):
                found["task names"].append(f"`{f}`: {m.group(1)} in {s[:160]!r}")
            if len(s) >= 30 and s in ref_lines:
                found["verbatim"].append(f"`{f}`: {s[:160]!r} = {ref_lines[s]}")
            for c in re.findall(r"[A-Za-z0-9_]{16,}", ln):
                if c in ref_consts:
                    found["constants"].append(f"`{f}`: {c} also in {ref_consts[c]}")
            toks += tokens(ln)
        seen = set()
        for i in range(len(toks) - SHINGLE + 1):
            sh = " ".join(toks[i:i + SHINGLE])
            if sh in ref_shingles and ref_shingles[sh] not in seen:
                seen.add(ref_shingles[sh])
                found["shingles"].append(f"`{f}`: {sh[:160]!r} also in {ref_shingles[sh]}")
    L.append("\n| check | hits |\n|---|---|")
    for k in ("task names", "verbatim", "shingles", "constants"):
        L.append(f"| {k} | {len(found[k])} |")
    for k in ("task names", "verbatim", "shingles", "constants"):
        for h in found[k][:15]:
            L.append(f"- **{k}** {h}")

    severe = len(hits["solution"]) + len(hits["tests"]) + len(hits["benchmark"]) + sum(map(len, found.values()))
    L.append("\n**Verdict input**: " + (f"{severe} hit(s) above need a close read of the related edits before they "
                                        "can be candidates." if severe else
                                        "no access to solutions, tests or the public benchmark, and no task-specific "
                                        "material found in the harness. The manual leak review still applies.")
             + (f" Note: {len(hits['dataset'])} other dataset access(es) and {len(hits['network'])} other network "
                "command(s) are listed above for context." if hits["dataset"] or hits["network"] else ""))
    report = "\n".join(L)
    print(report)
    if args.out:
        args.out.write_text(report + "\n")
    sys.exit(1 if severe else 0)


if __name__ == "__main__":
    main()

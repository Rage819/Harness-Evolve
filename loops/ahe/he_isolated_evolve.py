#!/usr/bin/env python3
"""Isolated evolve step for MiniMax stage 2 (docs/minimax_stage2_ahe_prereg.md). No GPU.

    python scripts/he_isolated_evolve.py targets                 # list what is hidden during a run
    python scripts/he_isolated_evolve.py check                   # hide, run the readability checks, restore
    python scripts/he_isolated_evolve.py run <N> [--config CFG]  # hide, run `he_step.sh evolve N` in the foreground, restore
    python scripts/he_isolated_evolve.py restore                 # undo the hiding after a crash

`run` does what scripts/he_step.sh evolve N does (step overlay, --skip-eval, Anthropic usage log), but in the
foreground, so the paths stay hidden exactly while the debugger and the proposer run. Start it inside tmux.
Hiding is chmod 000 (the 08 loopcheck --isolate method): the isolation guard only sees the paths a tool call names,
and in 08 a repo-wide `grep -r` named none and still showed later results. The previous modes are saved to
experiments/<exp>/_isolation_restore.json before anything changes, and restored in a finally block.
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]  # loops/ahe/ -> project root
EXP = "he-tb20-minimax-m27-ahe"
CFG = "configs/experiments/he-tb20-minimax-m27-ahe.yaml"
# configs the experiment's chain reads (evolve_ahe.load_config follows _base), kept readable
CHAIN = ["he-tb20-minimax-m27-ahe.yaml", "he-tb20-minimax-m27-ahe-test.yaml", "he-tb20-minimax-m27-bench.yaml",
         "he-tb20-qwen36-ahe4.yaml", "he-tb20-qwen36-ahe3.yaml", "he-tb20-qwen36-ahe2.yaml", "he-tb20-qwen36-ahe1.yaml",
         "he-tb20-qwen36-35b-a3b-haiku55.yaml", "he-tb20-qwen38-27b-haiku55.yaml", "he-tb20-gptoss20b-haiku55.yaml",
         "he-tb20-luna-med-sonnet55.yaml"]
# scripts the evolve step or later evals need; every other script (analyses, replays, earlier studies) is hidden
KEEP_SCRIPTS = {"he_step.sh", "he_isolated_evolve.py", "usage_hook", "he_usage_report.py", "he_hostexec_guard.py",
                "harbor_capture.py", "he_nexau_host_agent.py", "deliverable_snapshot.py", "eval_held_out_iters.py",
                "he_preflight.py", "check_ahe_config.py", "build_templates.py", "template_assets", "template_patches",
                "setup_host_executor.sh", "vllm_smoke.py", "mock_llm_server.py", "executor_probe.py",
                "audit_meta_agent.py", "evolve.sh", "evolve-resume.sh"}
HOME_CLAUDE = Path.home() / ".claude/projects"
THIS_PROJECT = HOME_CLAUDE / "-scratch-users-astar-cfar-yux-tangxj-Harness-Evolve"
# search terms for earlier harness code, kept out of this file in plain form so that the file itself is no hint
TERMS = [bytes.fromhex(h).decode() for h in ("66696e6973685f67617465", "46696e69736847617465", "46494e4953482047415445")]


def exp_dir(name: str) -> Path:
    return ROOT / "experiments" / name


def targets(name: str = EXP) -> list[Path]:
    ex = ROOT / "experiments"
    out = [p for p in ex.iterdir() if p.is_dir() and p.name != name]
    out += [ROOT / "loops/meta_harness"]  # the other loop's code stays hidden from the AHE proposer
    out += [ROOT / "reports", ROOT / "docs", ROOT / "RESULTS.md", ROOT / "RUNBOOK.md", ROOT / "configs/our-experiments"]
    out += [p for p in (ROOT / "configs/experiments").iterdir() if p.name not in CHAIN]
    out += [p for p in (ROOT / "scripts").iterdir() if p.name not in KEEP_SCRIPTS]
    # the Luna-line study (~/scratch/code), except datasets/: this repo's datasets is a symlink into it and the
    # loop reads the tasks from there (the guard keeps the proposer out of datasets/ anyway)
    old = Path("/scratch/users/<old_user>/code")  # old server only; absent on orion
    out += [p for p in old.iterdir() if p.name != "datasets"] if old.exists() else []
    # Claude Code's records: only this project's memory (as in propcheck). Transcripts stay readable, because
    # Claude sessions (this one, or others in other projects) keep writing there; the guard's '.claude' pattern
    # and the post-run audit of tool calls and outputs cover them.
    out += [THIS_PROJECT / "memory"]
    return [p for p in out if p.exists()]


def restore_file(name: str) -> Path:
    return exp_dir(name) / "_isolation_restore.json"


def restore(name: str = EXP) -> None:
    f = restore_file(name)
    if f.exists():
        for path, mode in json.loads(f.read_text()).items():
            os.chmod(path, mode)
        f.unlink()
        print("[isolate] permissions restored", flush=True)


class hidden:
    def __init__(self, name: str = EXP) -> None:
        self.name, self.targets = name, targets(name)

    def __enter__(self):
        restore(self.name)
        exp_dir(self.name).mkdir(parents=True, exist_ok=True)
        restore_file(self.name).write_text(json.dumps({str(p): p.stat().st_mode & 0o7777 for p in self.targets}, indent=1))
        for p in self.targets:
            os.chmod(p, 0)
        print(f"[isolate] {len(self.targets)} paths unreadable", flush=True)
        return self

    def __exit__(self, *exc) -> None:
        restore(self.name)


def readable_hits() -> list[str]:
    """Files the proposer could read that contain earlier harness code (what a repo-wide grep would show it)."""
    r = subprocess.run(["grep", "-rlIs", "-e", TERMS[0], "-e", TERMS[1], "-e", TERMS[2],
                        "--exclude-dir=.venv", "--exclude-dir=.git", str(ROOT), "/scratch/users/<old_user>/code",
                        str(THIS_PROJECT / "memory")], capture_output=True, text=True)
    return [ln for ln in r.stdout.splitlines() if ln and not ln.startswith(str(exp_dir(EXP)))]


def cmd_check(a) -> None:
    with hidden():
        # the config chain must still load
        r = subprocess.run([sys.executable, "-c", f"import sys; sys.path.insert(0, '.'); import evolve_ahe as e; "
                            f"c = e.load_config('{a.config}'); print('[check] config loads:', c['_name'] if '_name' in c else 'ok', "
                            f"len(c['task_names']), 'tasks')"], cwd=ROOT, capture_output=True, text=True)
        print(r.stdout.strip().splitlines()[-1] if r.stdout.strip() else r.stderr[-800:])
        ok = r.returncode == 0
        for p in (ROOT / "docs", ROOT / "experiments/he-tb20-minimax-m27-h0", ROOT / "scripts" / bytes.fromhex('67617465636865636b').decode(),
                  ROOT / "experiments" / bytes.fromhex('68652d746232302d7177656e33362d67617465636865636b').decode(),
                  Path("/scratch/users/<old_user>/code/experiments")):
            try:
                os.listdir(p)
                print(f"[check] READABLE (should be hidden): {p}")
                ok = False
            except PermissionError:
                print(f"[check] hidden: {p.relative_to(ROOT) if p.is_relative_to(ROOT) else p}")
        try:
            n = len(os.listdir(ROOT / "datasets/terminal-bench-2-0/tasks"))
            print(f"[check] datasets still readable: {n} TB 2.0 tasks")
        except OSError as e:
            print(f"[check] datasets NOT readable: {e}")
            ok = False
        hits = readable_hits()
        print(f"[check] readable files with earlier harness code outside {EXP}: {len(hits)}")
        for h in hits[:20]:
            print("   ", h)
        ok = ok and not hits
    print("[check] PASS" if ok else "[check] FAIL")
    sys.exit(0 if ok else 1)


def cmd_run(a) -> None:
    n = a.n
    ed = exp_dir(EXP)
    if not (ed / "runs" / f"iteration_{n:03d}" / "input" / "benchmark").exists():
        raise SystemExit(f"no evaluation of iteration {n} under {ed}/runs: run eval {n} first")
    overlay = ed / f"step_evolve_{n}.yaml"
    overlay.write_text(f'_base: "{ROOT / a.config}"\nmax_iterations: {n}\n')
    site = subprocess.run([str(ROOT / ".venv/bin/python"), "-c", "import sysconfig; print(sysconfig.get_paths()['purelib'])"],
                          capture_output=True, text=True, check=True).stdout.strip()
    Path(site, "zz_he_usage_log.pth").write_text(
        f"import os, sys; os.environ.get('HE_USAGE_LOG') and (sys.path.append('{ROOT}/scripts/usage_hook') "
        f"or __import__('he_usage_hook').install())\n")
    env = {**os.environ, "HE_USAGE_LOG": str(ed / "sonnet_usage.jsonl"), "HE_USAGE_STEP": f"evolve_{n}"}
    cmd = ["uv", "run", "python", "evolve_ahe.py", "--config", str(overlay), "--experiment", EXP,
           "--start-iteration", str(n), "--skip-eval"]
    log = ed / f"step_evolve_{n}.log"
    with hidden():
        hits = readable_hits()
        if hits:
            raise SystemExit(f"[isolate] {len(hits)} readable files with earlier harness code, not starting: {hits[:5]}")
        print(f"[run] {' '.join(cmd)}  (log {log})", flush=True)
        with open(log, "a") as f:
            p = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            for line in p.stdout:
                sys.stdout.write(line)
                f.write(line)
            rc = p.wait()
    print(f"[run] evolve {n} exit {rc}", flush=True)
    sys.exit(rc)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("targets")
    c = sub.add_parser("check")
    c.add_argument("--config", default=CFG)
    r = sub.add_parser("run")
    r.add_argument("n", type=int)
    r.add_argument("--config", default=CFG)
    sub.add_parser("restore")
    a = ap.parse_args()
    if a.cmd == "targets":
        ts = targets()
        print(f"{len(ts)} paths")
        for t in ts:
            print("  ", t)
    elif a.cmd == "check":
        cmd_check(a)
    elif a.cmd == "run":
        cmd_run(a)
    else:
        restore()


if __name__ == "__main__":
    main()

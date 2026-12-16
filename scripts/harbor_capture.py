#!/usr/bin/env python3
"""Harbor CLI with a frozen deliverable snapshot between the agent and the verifier.

Drop-in replacement for the `harbor` command (same arguments). evolve.py launches it instead
of `harbor` when the config sets harbor.capture_deliverables: true. It patches the in-process
Trial so that each trial:

  1. touches a marker in the sandbox right before the agent starts (after agent install);
  2. after the agent finishes or times out, and before the verifier uploads /tests, runs
     scripts/deliverable_snapshot.py in the sandbox, downloads the snapshot as one tarball and
     unpacks it to <trial_dir>/deliverable/ (manifest.json, files/, capture.log), then removes
     every trace of the capture from the sandbox;
  3. runs Harbor's normal verification on the same, untouched state.

This implements the delivery protocol in docs/最小实验预注册与预算.md §2: the snapshot is
frozen before scoring, carries no verifier output, and the verifier's score of it stays
sealed from the judge. A failed capture never fails the trial; it leaves
<trial_dir>/deliverable/capture_error.txt instead.

Environment (set by evolve.py from the config's harbor section):
  HARBOR_CAPTURE_DELIVERABLES   "0" turns the snapshot off (default on)
  HARBOR_AGENT_TIMEOUT_CAP_SEC  cap on each task's agent timeout (harbor.agent_timeout_cap_sec)
  HARBOR_VERIFIER_TIMEOUT_CAP_SEC  cap on each task's verifier timeout (harbor.verifier_timeout_cap_sec)
The caps keep a whole trial inside the E2B sandbox lifetime (1 h on the Hobby plan): without
them a long agent run kills the sandbox before verification (SandboxNotRunningException), and
the rollout is lost as infra. A capped agent ends in AgentTimeoutError, scored as a failure.
The effective timeouts of each trial are written to <trial_dir>/timeouts.json.
"""

import json
import os
import re
import shlex
import sys
import tarfile
import traceback
from pathlib import Path

SNAPSHOT_SCRIPT = Path(__file__).resolve().parent / "deliverable_snapshot.py"
MARKER = "/logs/.deliverable_marker"
BASE_TCP, BASE_PROCS = "/logs/.deliverable_base_tcp", "/logs/.deliverable_base_procs"
# the marker plus a baseline of listening sockets and processes, in plain sh (any image)
MARK_CMD = (f"mkdir -p /logs && touch {MARKER} && cat /proc/net/tcp /proc/net/tcp6 > {BASE_TCP} 2>/dev/null; "
            f"for p in /proc/[0-9]*; do {{ tr '\\000' ' ' < $p/cmdline; }} 2>/dev/null; echo; done > {BASE_PROCS}; true")
REMOTE_SCRIPT = "/logs/.deliverable_snapshot.py"
REMOTE_OUT = "/logs/deliverable"
PATH_RE = re.compile(r"(?<![\w.:/~-])/(?:[\w.+-]+/)*[\w.+-]+")


def referenced_paths(instruction: str) -> list[str]:
    """Absolute paths named in the task instruction (URLs excluded)."""
    seen = []
    for m in PATH_RE.findall(instruction or ""):
        p = m.rstrip(".,;:")
        if len(p) > 2 and p not in seen:
            seen.append(p)
    return seen[:50]


def install() -> None:
    from harbor.trial import trial as T

    run_agent, run_verification, init = T.Trial._execute_agent, T.Trial._run_verification, T.Trial.__init__
    capture = os.environ.get("HARBOR_CAPTURE_DELIVERABLES", "1") != "0"
    agent_cap = float(os.environ.get("HARBOR_AGENT_TIMEOUT_CAP_SEC") or 0) or None
    verifier_cap = float(os.environ.get("HARBOR_VERIFIER_TIMEOUT_CAP_SEC") or 0) or None

    def __init__(self, config):
        init(self, config)
        task_agent, task_verifier = self._agent_timeout_sec, self._verifier_timeout_sec
        if agent_cap:
            self._agent_timeout_sec = min(self._agent_timeout_sec, agent_cap)
        if verifier_cap:
            self._verifier_timeout_sec = min(self._verifier_timeout_sec, verifier_cap)
        self._timeouts_record = {"task_agent_timeout_sec": task_agent, "task_verifier_timeout_sec": task_verifier,
                                 "agent_timeout_sec": self._agent_timeout_sec,
                                 "verifier_timeout_sec": self._verifier_timeout_sec,
                                 "agent_capped": self._agent_timeout_sec < task_agent,
                                 "verifier_capped": self._verifier_timeout_sec < task_verifier}

    async def _execute_agent(self):
        try:
            d = Path(self._trial_paths.trial_dir)
            d.mkdir(parents=True, exist_ok=True)
            (d / "timeouts.json").write_text(json.dumps(self._timeouts_record, indent=1))
        except Exception:  # noqa: BLE001
            pass
        if not capture:
            return await run_agent(self)
        try:
            await self._environment.exec(MARK_CMD, timeout_sec=60)
        except Exception:  # noqa: BLE001  the snapshot then reports marker_found: false
            pass
        return await run_agent(self)

    async def _run_verification(self):
        if not capture:
            return await run_verification(self)
        local = Path(self._trial_paths.trial_dir) / "deliverable"
        local.mkdir(parents=True, exist_ok=True)
        try:
            env = self._environment
            await env.upload_file(SNAPSHOT_SCRIPT, REMOTE_SCRIPT)
            paths = json.dumps(referenced_paths(self._task.instruction))
            # -B: no bytecode, so the capture writes nothing outside /logs
            cmd = (f"PY=/opt/nexau-venv/bin/python; [ -x $PY ] || PY=python3; "
                   f"PYTHONDONTWRITEBYTECODE=1 $PY -B {REMOTE_SCRIPT} --marker {MARKER} --out {REMOTE_OUT} "
                   f"--baseline-tcp {BASE_TCP} --baseline-procs {BASE_PROCS} --paths {shlex.quote(paths)}")
            res = await env.exec(cmd, timeout_sec=240)
            (local / "capture.log").write_text(f"exit {res.return_code}\n{res.stdout or ''}\n{res.stderr or ''}")
            tarball = local / "snapshot.tar.gz"
            await env.download_file(f"{REMOTE_OUT}.tar.gz", tarball)
            with tarfile.open(tarball) as tar:  # sandbox output is untrusted: the data filter blocks path tricks
                tar.extractall(local, filter="data")
            tarball.unlink()
            # leave the sandbox exactly as the agent left it for the verifier
            await env.exec(f"rm -rf {REMOTE_OUT} {REMOTE_OUT}.tar.gz {REMOTE_SCRIPT} {MARKER} {BASE_TCP} {BASE_PROCS}",
                           timeout_sec=60)
        except Exception:  # noqa: BLE001  never fail the trial because of the snapshot
            (local / "capture_error.txt").write_text(traceback.format_exc())
        return await run_verification(self)

    T.Trial.__init__, T.Trial._execute_agent, T.Trial._run_verification = __init__, _execute_agent, _run_verification


if __name__ == "__main__":
    install()
    from harbor.cli.main import app

    sys.argv[0] = "harbor"
    app()

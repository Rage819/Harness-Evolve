#!/usr/bin/env python3
"""Attach mode helper: find the vLLM server of the Slurm job we are running inside (SLURM_JOB_ID of this srun step =
the host job) among this user's processes on this node, and print shell `export` lines for its port, served model
name and API key. Used only as  eval "$(python3 find_vllm.py)"  so the key is never printed to a log.
Source of the values: the vllm serve process's own command line (--port, --api-key, --served-model-name), else its
environment (VLLM_PORT, VLLM_API_KEY). Exit 1 (and a message on stderr) if none is found."""
import os
import shlex
import sys

job = os.environ.get("SLURM_JOB_ID")
me = os.getuid()
found = []
for pid in os.listdir("/proc"):
    if not pid.isdigit():
        continue
    try:
        if os.stat(f"/proc/{pid}").st_uid != me:
            continue
        cmd = open(f"/proc/{pid}/cmdline", "rb").read().split(b"\0")
        cmd = [c.decode(errors="replace") for c in cmd if c]
        if not any(c.endswith("vllm") for c in cmd[:2]) or "serve" not in cmd[:3]:
            continue
        env = dict(x.split("=", 1) for x in open(f"/proc/{pid}/environ", "rb").read().decode(errors="replace").split("\0") if "=" in x)
    except (OSError, ValueError):
        continue
    if job and env.get("SLURM_JOB_ID") != job:
        continue

    def arg(name):
        return cmd[cmd.index(name) + 1] if name in cmd and cmd.index(name) + 1 < len(cmd) else None
    port = arg("--port") or env.get("VLLM_PORT")
    key = arg("--api-key") or env.get("VLLM_API_KEY")
    served = arg("--served-model-name")
    if port and key and served:
        found.append((int(pid), port, key, served))
if not found:
    sys.exit(f"find_vllm: no vllm serve process of job {job} on {os.uname().nodename}")
pid, port, key, served = sorted(found)[0]
print(f"export VLLM_PORT={shlex.quote(port)} VLLM_API_KEY={shlex.quote(key)} SERVED={shlex.quote(served)} HOST_VLLM_PID={pid}")

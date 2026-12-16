#!/usr/bin/env python3
"""Freeze a rollout's final deliverables inside the sandbox, after the agent and before the verifier.

Uploaded and run by scripts/harbor_capture.py with the template's /opt/nexau-venv python
(stdlib only). It reads the task's files and writes only under --out, which lies outside
every task path, so the verifier then scores exactly the state that was captured.

The snapshot is the judge's evidence (docs/最小实验预注册与预算.md §2, delivery protocol):
the task plus the anonymous final deliverables, never the trajectory, the edit identity or
the hidden tests (those are uploaded only when verification starts).

Writes --out/manifest.json and --out/files/<absolute path>, then packs them into --out.tar.gz
for a single download:
  changed     regular files created or modified after --marker (touched just before the agent
              started), outside system, scratch and agent-install dirs: path, size, sha256
              (files <= 32 MB), and the content of text files <= 64 KB until 4 MB in total.
              Directories holding package installs or build caches are summarized by count.
  referenced  absolute paths named in the task instruction, changed or not: file content
              (same caps) or a directory listing.
  services    listening TCP ports and running processes, for tasks whose deliverable is a
              running service; each marked new or not against the baseline taken with the marker
              (E2B's own sshd, envd, rpcbind are there before the agent starts).
"""

import argparse
import hashlib
import json
import os
import stat
import tarfile
import time
from pathlib import Path

# /solution and /tests never reach the judge (the oracle agent uploads /solution; tests come later)
PRUNE = ("/proc", "/sys", "/dev", "/run", "/tmp", "/var/tmp", "/var/cache", "/var/log", "/var/lib/apt",
         "/var/lib/dpkg", "/logs", "/opt/nexau-venv", "/snap", "/boot", "/lost+found", "/solution", "/tests")
AGGREGATE = {"site-packages", "dist-packages", "node_modules", "__pycache__", ".cache", ".git", ".npm",
             ".cargo", ".rustup", ".m2", ".gradle", "target", "build", ".venv", "venv"}
TEXT_MAX, TOTAL_MAX, HASH_MAX, LIST_MAX, DIR_LIST_MAX = 64 * 1024, 4 * 1024 * 1024, 32 * 1024 * 1024, 3000, 200


def sha256(path: str, size: int) -> str | None:
    if size > HASH_MAX:
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def read_text(path: str, size: int) -> str | None:
    if size > TEXT_MAX:
        return None
    with open(path, "rb") as f:
        data = f.read(TEXT_MAX + 1)
    if b"\x00" in data:
        return None
    try:
        return data.decode("utf-8")
    except UnicodeDecodeError:
        return None


class Snapshot:
    def __init__(self, out: Path):
        self.out, self.budget = out, TOTAL_MAX
        (out / "files").mkdir(parents=True, exist_ok=True)

    def keep(self, path: str, size: int) -> dict:
        """sha256 and, if it is small text and the budget allows, a copy of the content."""
        rec = {"path": path, "size": size}
        try:
            rec["sha256"] = sha256(path, size)
            text = read_text(path, size) if size <= self.budget else None
        except OSError as e:
            return {**rec, "error": str(e)}
        if text is not None:
            dst = self.out / "files" / path.lstrip("/")
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_text(text, encoding="utf-8")
            self.budget -= size
        rec["content_saved"] = text is not None
        return rec


def changed_files(marker: float, deadline: float, top: str = "/"):
    """(files, aggregated dirs, truncated) for regular files with mtime or ctime after marker."""
    files, agg, truncated = [], {}, False
    prune = {os.path.join(top, p.lstrip("/")) for p in PRUNE}
    for root, dirs, names in os.walk(top, topdown=True, followlinks=False):
        if time.time() > deadline:
            truncated = True
            break
        dirs[:] = [d for d in dirs if os.path.join(root, d) not in prune]
        parts = root.split("/")
        hit = next((i for i, p in enumerate(parts) if p in AGGREGATE), None)
        for n in names:
            p = os.path.join(root, n)
            try:
                st = os.lstat(p)
            except OSError:
                continue
            if not stat.S_ISREG(st.st_mode) or max(st.st_mtime, st.st_ctime) <= marker:
                continue
            if hit is not None:
                key = "/".join(parts[:hit + 1]) or "/"
                a = agg.setdefault(key, {"dir": key, "files": 0, "bytes": 0})
                a["files"] += 1
                a["bytes"] += st.st_size
            else:
                files.append((p, st.st_size))
    return files, sorted(agg.values(), key=lambda a: -a["files"]), truncated


def listening_ports(text: str) -> set[int]:
    ports = set()
    for line in text.splitlines():
        cols = line.split()
        if len(cols) > 3 and cols[3] == "0A" and ":" in cols[1]:  # LISTEN
            try:
                ports.add(int(cols[1].rsplit(":", 1)[1], 16))
            except ValueError:
                pass
    return ports


def services(baseline_tcp: str | None, baseline_procs: str | None) -> dict:
    text = ""
    for f in ("/proc/net/tcp", "/proc/net/tcp6"):
        try:
            text += Path(f).read_text()
        except OSError:
            pass
    ports = listening_ports(text)
    before_ports = listening_ports(Path(baseline_tcp).read_text()) if baseline_tcp and os.path.exists(baseline_tcp) else None
    before_cmds = (set(ln.strip() for ln in Path(baseline_procs).read_text(errors="replace").splitlines())
                   if baseline_procs and os.path.exists(baseline_procs) else None)
    procs, me = [], os.getpid()
    for d in Path("/proc").iterdir():
        if not d.name.isdigit() or int(d.name) == me:
            continue
        try:
            cmd = (d / "cmdline").read_bytes().replace(b"\x00", b" ").decode(errors="replace").strip()
        except OSError:
            continue
        # the agent runtime's own processes would reveal the harness (edit identity) to the judge
        if cmd and "deliverable_snapshot" not in cmd and "nexau" not in cmd.lower():
            procs.append({"pid": int(d.name), "cmd": cmd[:300],
                          **({"new": cmd not in before_cmds} if before_cmds is not None else {})})
    return {"listening_ports": [{"port": p, **({"new": p not in before_ports} if before_ports is not None else {})}
                                for p in sorted(ports)],
            "processes": sorted(procs, key=lambda p: p["pid"])[:200]}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--marker", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--paths", default="[]", help="JSON list of absolute paths named in the instruction")
    ap.add_argument("--walk-seconds", type=float, default=90)
    ap.add_argument("--root", default="/", help="walk root (tests only)")
    ap.add_argument("--baseline-tcp", default=None, help="/proc/net/tcp{,6} copied when the marker was set")
    ap.add_argument("--baseline-procs", default=None, help="process command lines listed when the marker was set")
    args = ap.parse_args()
    t0 = time.time()
    out = Path(args.out)
    snap = Snapshot(out)
    try:
        marker = os.stat(args.marker).st_mtime
    except OSError:
        marker = None
    manifest: dict = {"captured_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "marker_found": marker is not None}

    if marker is not None:
        files, agg, truncated = changed_files(marker, t0 + args.walk_seconds, args.root)
        files.sort(key=lambda f: (f[1] > TEXT_MAX, f[1], f[0]))  # small (text-sized) files first get the content budget
        manifest["changed"] = [snap.keep(p, s) for p, s in files[:LIST_MAX]]
        manifest["changed_not_listed"] = max(0, len(files) - LIST_MAX)
        manifest["aggregated_dirs"] = agg[:100]
        manifest["walk_truncated"] = truncated

    referenced = []
    for p in json.loads(args.paths)[:50]:
        try:
            st = os.stat(p)
        except OSError:
            referenced.append({"path": p, "exists": False})
            continue
        if stat.S_ISDIR(st.st_mode):
            try:
                entries = sorted(os.listdir(p))
            except OSError as e:
                referenced.append({"path": p, "kind": "dir", "error": str(e)})
                continue
            referenced.append({"path": p, "kind": "dir", "entries": entries[:DIR_LIST_MAX],
                               "n_entries": len(entries)})
        elif stat.S_ISREG(st.st_mode):
            referenced.append({"kind": "file", **snap.keep(p, st.st_size)})
    manifest["referenced"] = referenced
    manifest.update(services(args.baseline_tcp, args.baseline_procs))
    manifest["seconds"] = round(time.time() - t0, 1)
    (out / "manifest.json").write_text(json.dumps(manifest, indent=1))
    with tarfile.open(f"{out}.tar.gz", "w:gz") as tar:
        tar.add(out, arcname=".")
    print(f"snapshot: {len(manifest.get('changed', []))} changed files, {len(referenced)} referenced paths, "
          f"{sum(1 for p in manifest['listening_ports'] if p.get('new'))} new listening ports, {manifest['seconds']}s")


if __name__ == "__main__":
    main()

"""Patch NexAU's E2BSandbox.upload_directory to create and write files as the default command user.

Run by scripts/setup_host_executor.sh with the host executor venv's python, after
nexau_e2b_default_user.py. upload_directory (used to copy a harness's skill folders to
<work_dir>/.skills/ in the sandbox) runs its mkdir as E2B's unprivileged ``user`` and writes the files as
the SDK default, while every other sandbox call uses ``default_user``. With the host-side executor
default_user is root (NEXAU_E2B_DEFAULT_USER=root) and the work dir is the task's root-owned /app, so the
mkdir failed ("mkdir: cannot create directory '/app/.skills': Permission denied") and no skill reached
the agent (seen in he-tb20-qwen36-bon2, 2026-10-23). With this patch both steps use default_user; unset,
that is still ``user``.

Fails if an anchor is missing, so a NexAU change cannot silently drop the patch.
"""

import py_compile

import nexau.archs.sandbox.e2b_sandbox as mod

MARKER = "# [ahe-upload-user-patch]"
EDITS = [
    ('            self._sandbox.commands.run(cmd=f"mkdir -p {dirs_cmd}", user="user")\n',
     '            self._sandbox.commands.run(cmd=f"mkdir -p {dirs_cmd}", user=self.default_user or "user")'
     f'  {MARKER}\n'),
    ('            self._sandbox._filesystem.write_files(files_to_write, request_timeout=300.0)\n',
     '            self._sandbox._filesystem.write_files(files_to_write, user=self.default_user or "user",'
     f' request_timeout=300.0)  {MARKER}\n'),
]

path = mod.__file__
src = open(path, encoding="utf-8").read()
if MARKER in src:
    print(f"upload-user patch already applied: {path}")
else:
    if "[ahe-default-user-patch]" not in src:
        raise SystemExit(f"apply nexau_e2b_default_user.py first: {path}")
    for anchor, _ in EDITS:
        if src.count(anchor) != 1:
            raise SystemExit(f"upload-user patch anchor not found exactly once in {path}: {anchor.strip()}")
    for anchor, block in EDITS:
        src = src.replace(anchor, block)
    open(path, "w", encoding="utf-8").write(src)
    py_compile.compile(path, doraise=True)
    print(f"upload-user patch applied: {path}")

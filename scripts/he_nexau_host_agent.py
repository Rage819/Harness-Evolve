"""Harbor agent: the NexAU executor runs on the host, next to a local model server; only the task
environment lives in the E2B sandbox.

    harbor run --agent-import-path he_nexau_host_agent:NexAUHost --ak config_path=<ws>/code_agent.yaml ...

For model servers the E2B cloud cannot reach (vLLM on an NSCC GPU node). Set `harbor.agent_import_path`
in an experiment config and evolve_ahe.py passes this instead of `--agent`. Same NexAU and nexau-harbor
revision as the E2B template (scripts/setup_host_executor.sh builds the venv, NEXAU_HOST_VENV points at
it), the same harness files and the same agent log layout as harbor's NexAU agent, so the analysis
scripts read both. Differences from the in-sandbox agent:
  - tool calls reach the sandbox through NexAU's E2BSandbox, connected by harbor's sandbox id, as root
    (patched default user) and in the task's WORKDIR; output truncation is the same smart_truncate_output;
  - the executor's environment (model key, base URL) stays on the host, so the agent's shell commands
    in the sandbox cannot see it;
  - harness Python code (tools, middleware) runs on the host: anything that touches the task
    environment must go through the sandbox API, not the local filesystem.
"""

import asyncio
import os
import shutil
import signal
import tempfile
from pathlib import Path

import yaml
from harbor.agents.installed.nexau import NexAU
from harbor.environments.base import BaseEnvironment
from harbor.models.agent.context import AgentContext

NEXAU_HOST_VENV = Path(os.environ.get("NEXAU_HOST_VENV", "/scratch/users/astar/cfar/yux/tangxj/envs/nexau-host"))
# host variables the executor process needs; everything else (other API keys) stays out of it
PASS_ENV = ("PATH", "HOME", "LANG", "LC_ALL", "TZ", "E2B_API_KEY", "E2B_DOMAIN", "E2B_API_URL", "E2B_FORCE_HTTP",
            "HTTPS_PROXY", "HTTP_PROXY", "NO_PROXY")


class NexAUHost(NexAU):
    """NexAU on the host; harbor's E2B sandbox is only the task environment."""

    @staticmethod
    def name() -> str:
        return "nexau-host"

    async def setup(self, environment: BaseEnvironment) -> None:
        # nothing is installed in the sandbox; the skill folders are uploaded by NexAU itself
        if getattr(environment, "_sandbox", None) is None:
            raise RuntimeError("NexAUHost needs harbor's E2B environment (env e2b)")

    async def run(self, instruction: str, environment: BaseEnvironment, context: AgentContext) -> None:
        sandbox_id = environment._sandbox.sandbox_id  # type: ignore[attr-defined]
        workdir = getattr(environment, "_workdir", None)
        if not workdir:
            workdir = (await environment.exec(command="pwd")).stdout.strip() or "/"
        exec_input = self.create_run_agent_commands(instruction)[0]  # reuse harbor's LLM env assembly
        env = {k: os.environ[k] for k in PASS_ENV if k in os.environ}
        env.update(exec_input.env)
        env.pop("SERPER_API_KEY", None)
        env["NEXAU_E2B_DEFAULT_USER"] = "root"
        self.logs_dir.mkdir(parents=True, exist_ok=True)
        command_dir = self.logs_dir / "command-0"
        command_dir.mkdir(parents=True, exist_ok=True)

        with tempfile.TemporaryDirectory(prefix="nexau-host-") as tmp:
            ws = Path(tmp) / "workspace"
            shutil.copytree(self._config_dir, ws, ignore=shutil.ignore_patterns(".git", "__pycache__"))
            cfg_path = ws / Path(self._sandbox_config_path).name
            cfg = yaml.safe_load(cfg_path.read_text())
            cfg["sandbox_config"] = {"type": "e2b", "sandbox_id": sandbox_id, "work_dir": workdir,
                                     # harbor owns the sandbox's lifetime: no keepalive, no pause or kill
                                     "status_after_run": "none", "keepalive_interval": 0}
            cfg_path.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True))
            # nexau-harbor lists its local working dir into a context string the prompt does not use;
            # an empty dir keeps that fast and keeps host paths out of the run
            cwd = Path(tmp) / "cwd"
            cwd.mkdir()
            argv = [str(NEXAU_HOST_VENV / "bin/nexau-harbor"), "run", "--config_path", str(cfg_path),
                    "--log_dir_path", str(self.logs_dir), "--query", instruction]
            (command_dir / "command.txt").write_text(" ".join(argv[:-1]) + " --query <instruction>")
            out_path = self.logs_dir / "nexau.txt"
            with open(out_path, "wb") as out:
                proc = await asyncio.create_subprocess_exec(*argv, cwd=cwd, env=env, stdin=asyncio.subprocess.DEVNULL,
                                                            stdout=out, stderr=asyncio.subprocess.STDOUT,
                                                            start_new_session=True)
                try:
                    rc = await proc.wait()
                except asyncio.CancelledError:  # harbor's agent timeout: let nexau-harbor flush its trace
                    try:
                        os.killpg(proc.pid, signal.SIGTERM)
                        await asyncio.wait_for(proc.wait(), timeout=20)
                    except (ProcessLookupError, asyncio.TimeoutError):
                        try:
                            os.killpg(proc.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
                    raise
            (command_dir / "return-code.txt").write_text(str(rc))
            shutil.copyfile(out_path, command_dir / "stdout.txt")
        self.populate_context_post_run(context)

"""tau2 half-duplex agent that runs an AHE harness (a NexAU workspace) in a worker process.

Controller side, imported inside the tau2 venv (Python 3.12) by scripts/tau3/run_eval.py, which registers the
factory as tau2 agent "nexau_bridge". One worker per episode: the harness workspace is copied to a temp dir and
scripts/tau3/nexau_worker.py runs it in the nexau-host venv (Python 3.13, NexAU 0.3.9 with the project patches).

tau2 stays native: environment, user simulator, orchestrator and grader are unchanged. The worker's tool
wrappers RPC each tool call back here; we turn it into a tau2 AssistantMessage with one ToolCall, and the tool
result tau2 hands back goes to the worker as "feedback". A NexAU text reply becomes the message to the customer.

Configuration comes from environment variables (set by run_eval.py):
  TAU3_WORKSPACE      harness workspace to run (copied per episode)
  TAU3_AGENT_CONFIG   agent yaml inside it (default code_agent.yaml)
  TAU3_TRACE_ROOT     where per-episode trace dirs go (<task_id>__<8 hex>/)
  TAU3_NEXAU_PYTHON   worker interpreter (default the nexau-host venv)
  TAU3_ACTION_TIMEOUT seconds to wait for one agent action (default 1800)
  LLM_MODEL / LLM_BASE_URL / LLM_API_KEY  the executor endpoint; the ONLY credentials the worker gets
Adapted from Life-Harness integrations/ahe-native/ahe_native/{tau_bridge,session}.py.
"""
import copy
import json
import os
import selectors
import shutil
import subprocess
import tempfile
import threading
import time
import uuid
from pathlib import Path

HERE = Path(__file__).resolve().parent
DEFAULT_NEXAU_PY = "/scratch/users/astar/cfar/yux/tangxj/envs/nexau-host/bin/python"
WORKER_ENV_KEEP = ("LLM_MODEL", "LLM_BASE_URL", "LLM_API_KEY", "NO_PROXY", "no_proxy", "PATH", "LANG", "LC_ALL")
_LIVE = set()          # running sessions, killed at interpreter exit
_LIVE_LOCK = threading.Lock()


def public_message(m):
    out = {"role": m.role, "content": m.content or ""}
    if getattr(m, "tool_calls", None):
        out["tool_calls"] = [{"id": c.id, "type": "function", "function": {
            "name": c.name, "arguments": json.dumps(c.arguments, ensure_ascii=False)}} for c in m.tool_calls]
    if m.role == "tool":
        out["tool_call_id"] = m.id
    return out


class WorkerSession:
    """Pipe protocol with one nexau_worker.py process (see tau3_rpc.py)."""

    def __init__(self, workspace, trace_dir, agent_config, timeout):
        self.src_workspace = Path(workspace)
        self.trace_dir = Path(trace_dir)
        self.agent_config = agent_config
        self.timeout = timeout
        self.history, self.cursor, self.pending = [], 0, None
        self.process, self.tmp = None, None
        self.actions = []  # what we emitted, for matching the trace to tau2's simulation record
        self.error = None

    def inject(self, item):
        self.history.append(copy.deepcopy(item))

    def start(self):
        self.trace_dir.mkdir(parents=True, exist_ok=True)
        self.tmp = Path(tempfile.mkdtemp(prefix="tau3ws_"))
        ws = self.tmp / "workspace"
        shutil.copytree(self.src_workspace, ws, ignore=shutil.ignore_patterns(".git", "__pycache__"))
        n_read, w_write = os.pipe()
        w_read, n_write = os.pipe()
        env = {k: v for k, v in os.environ.items() if k in WORKER_ENV_KEEP}
        env.update(TAU3_RPC_READ_FD=str(w_read), TAU3_RPC_WRITE_FD=str(w_write), HOME=str(self.tmp),
                   TMPDIR=str(self.tmp), PYTHONUNBUFFERED="1")
        self.log = (self.trace_dir / "nexau.txt").open("w")
        py = os.environ.get("TAU3_NEXAU_PYTHON", DEFAULT_NEXAU_PY)
        self.process = subprocess.Popen(
            [py, "-u", str(HERE / "nexau_worker.py"), "--workspace", str(ws),
             "--trace-dir", str(self.trace_dir), "--agent-config", self.agent_config],
            env=env, pass_fds=(w_read, w_write), stdin=subprocess.DEVNULL,
            stdout=self.log, stderr=subprocess.STDOUT, cwd=str(ws))
        os.close(w_read)
        os.close(w_write)
        self.read_fd, self.writer, self.buffer = n_read, os.fdopen(n_write, "w", buffering=1), b""
        with _LIVE_LOCK:
            _LIVE.add(self)
        self.send({"kind": "init", "messages": self.history})
        self.cursor = len(self.history)

    def send(self, value):
        self.writer.write(json.dumps(value, ensure_ascii=False) + "\n")
        self.writer.flush()

    def receive(self, timeout):
        with selectors.DefaultSelector() as sel:
            sel.register(self.read_fd, selectors.EVENT_READ)
            while b"\n" not in self.buffer:
                if not sel.select(timeout):
                    raise TimeoutError(f"no agent action within {timeout}s")
                data = os.read(self.read_fd, 65536)
                if not data:
                    raise RuntimeError("NexAU worker exited before delivering an action; see agent/nexau.txt")
                self.buffer += data
        line, self.buffer = self.buffer.split(b"\n", 1)
        return json.loads(line)

    def next_action(self):
        if self.process is None:
            self.start()
        elif self.pending:
            self.send({"kind": "feedback" if self.pending == "invoke" else "continue",
                       "messages": self.history[self.cursor:]})
            self.cursor = len(self.history)
        return self._accept(self.receive(self.timeout))

    def rewrite(self, items):
        """t3-present: hold back the last text reply (never sent to tau2), let the worker continue from items."""
        draft = self.history.pop()
        self.actions.pop()
        self.cursor = len(self.history)
        self.send({"kind": "rewrite", "items": items})
        ack = self.receive(self.timeout)
        if ack.get("kind") != "rewrite_ack":
            raise RuntimeError(f"expected rewrite_ack, got {ack.get('kind')}")
        return draft, ack, self._accept(self.receive(self.timeout))

    def _accept(self, v):
        if v["kind"] == "invoke":
            msg = {"role": "assistant", "content": "", "tool_calls": [{"id": v["id"], "type": "function",
                   "function": {"name": v["name"], "arguments": json.dumps(v["arguments"], ensure_ascii=False)}}]}
        elif v["kind"] == "final":
            msg = {"role": "assistant", "content": v["content"]}
        else:
            self.error = v.get("error", f"unexpected worker event {v.get('kind')}")
            raise RuntimeError(self.error)
        self.history.append(msg)
        self.cursor = len(self.history)
        self.pending = v["kind"]
        self.actions.append(v)
        return v

    def close(self, meta):
        if self.process is not None:
            try:
                self.send({"kind": "stop"})
                try:  # let the worker flush its traces
                    while True:
                        v = self.receive(60)
                        if v.get("kind") == "closed":
                            break
                except Exception:
                    pass
                self.process.wait(timeout=60)
            except Exception:
                self.process.kill()
                self.process.wait(timeout=10)
            finally:
                for fn in (lambda: os.close(self.read_fd), self.writer.close, self.log.close):
                    try:
                        fn()
                    except Exception:
                        pass
                with _LIVE_LOCK:
                    _LIVE.discard(self)
                meta["worker_returncode"] = self.process.returncode
                self.process = None
        if self.tmp is not None:
            shutil.rmtree(self.tmp, ignore_errors=True)
            self.tmp = None
        meta["actions"] = self.actions
        meta["error"] = self.error
        (self.trace_dir / "bridge_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))


def _kill_all():
    with _LIVE_LOCK:
        for s in list(_LIVE):
            try:
                s.process.kill()
            except Exception:
                pass


import atexit  # noqa: E402

atexit.register(_kill_all)


_SEEDS = None


def _native_seeds():
    """TAU3_NATIVE_SEEDS: json {task_id: {"native": [...], "ends_with_tool": bool}} (scripts/tau3/native_seed.py)."""
    global _SEEDS
    if _SEEDS is None:
        p = os.environ.get("TAU3_NATIVE_SEEDS")
        _SEEDS = json.load(open(p)) if p else {}
    return _SEEDS


def agent_class():
    from pydantic import BaseModel
    from tau2.agent.base_agent import HalfDuplexAgent
    from tau2.agent.llm_agent import AGENT_INSTRUCTION, SYSTEM_PROMPT
    from tau2.data_model.message import AssistantMessage, MultiToolMessage, ToolCall

    class State(BaseModel):
        initialized: bool = True

    class NexAUBridgeAgent(HalfDuplexAgent):
        def __init__(self, tools, domain_policy, task_id=None, task=None):
            super().__init__(tools, domain_policy)
            self.task_id = task_id or "unknown"
            # DQ v2 E+ only: the task (gold) and the live toolkit (database) behind the agent's tools
            self.task_dict = task.model_dump() if (task is not None and _arg_replace_cfg()) else None
            self.toolkit = next((getattr(getattr(t, "_func", None), "__self__", None) for t in tools
                                 if getattr(getattr(t, "_func", None), "__self__", None) is not None), None)
            self.n_writes = 0
            self._seed = None  # set by tau2 via set_seed(); E+m full-run coin key
            self.hinted = False  # E+w / E0: fire once
            self.episode_id = uuid.uuid4().hex[:8]
            root = Path(os.environ["TAU3_TRACE_ROOT"])
            self.session = WorkerSession(
                os.environ["TAU3_WORKSPACE"], root / f"{self.task_id}__{self.episode_id}",
                os.environ.get("TAU3_AGENT_CONFIG", "code_agent.yaml"),
                float(os.environ.get("TAU3_ACTION_TIMEOUT", "1800")))
            self.session.inject({"role": "system", "content": SYSTEM_PROMPT.format(
                domain_policy=domain_policy, agent_instruction=AGENT_INSTRUCTION)})
            self.t0 = time.time()
            self.closed = False
            self._policy = domain_policy  # stage 2 arm 3 (clean-context review)
            self._seed_native = None
            self.s2 = None
            self.present_rec = None  # t3-present

        def set_seed(self, seed):
            self._seed = seed

        def get_init_state(self, message_history=None):
            seed = _native_seeds().get(self.task_id)
            if seed is None and "__s2a" in (self.task_id or ""):  # stage 2: one seed per state, shared by arms/samples
                seed = _native_seeds().get(self.task_id.split("__s2a")[0])
            self.skip_first_tool = False
            if seed is not None and message_history:
                # faithful branch (native_seed.py): the executor's own messages from the original trace, which cover
                # the whole tau2 prefix INCLUDING a trailing tool result that tau2 hands over separately next
                self._seed_native = seed["native"]
                for m in seed["native"]:
                    self.session.inject(m)
                self.skip_first_tool = bool(seed["ends_with_tool"])
                return State()
            for m in message_history or []:
                self.session.inject(public_message(m))
            return State()

        def generate_next_message(self, message, state):
            if self.skip_first_tool and (isinstance(message, MultiToolMessage) or getattr(message, "role", None) == "tool"):
                self.skip_first_tool = False  # already in the native seed
                message = None
            if isinstance(message, MultiToolMessage):
                for item in message.tool_messages:
                    self.session.inject(public_message(item))
            elif message is not None:
                self.session.inject(public_message(message))
            cfg0 = _arg_replace_cfg()
            if cfg0 and cfg0.get("mode") == "stage2":
                return self._stage2_step(cfg0, state)
            v = self.session.next_action()
            v = self._present(v)
            if v["kind"] == "invoke":
                args = v["arguments"] or {}
                cfg = _arg_replace_cfg()
                if cfg and self.task_dict is not None and self.toolkit is not None:
                    # DQ v2 E+ (scripts/tau3/arg_replace.py): replace a triggering write's arguments by gold; eval only
                    import arg_replace as AR
                    key = self.task_id if "__" in self.task_id else f"{self.task_id}|{self._seed}"
                    if cfg.get("mode") in ("hint", "placebo"):
                        # DQ v2 E+w / E0: block the first triggering call once and show KB passages instead (eval only)
                        while (v["kind"] == "invoke" and not self.hinted and AR.triggers(cfg, v["name"], v["arguments"] or {}, self.n_writes)):
                            try:
                                from tau2.registry import registry
                                env_c = registry.get_env_constructor(os.environ.get("TAU3_DOMAIN", "banking_knowledge"))
                                txt, rec = AR.hint(cfg, v["name"], v["arguments"] or {}, AR.dump_db(self.toolkit.db), self.task_dict, env_c)
                            except Exception as e:
                                txt, rec = None, {"error": repr(e)}
                            rec.update(task_id=self.task_id, episode_id=self.episode_id, call_id=v["id"])
                            AR.log(rec)
                            self.hinted = True
                            if txt is None:
                                break
                            self.session.inject({"role": "tool", "content": txt, "tool_call_id": v["id"]})
                            v = self.session.next_action()
                        if v["kind"] != "invoke":
                            return AssistantMessage(role="assistant", content=v["content"] or ""), state
                        args = v["arguments"] or {}
                    elif AR.triggers(cfg, v["name"], args, self.n_writes) and not AR.coin(cfg, key):
                        AR.log({"task_id": self.task_id, "episode_id": self.episode_id, "call_id": v["id"],
                                "coin_key": key, "replaced": False, "coin": False})
                    elif AR.triggers(cfg, v["name"], args, self.n_writes):
                        try:
                            from tau2.registry import registry
                            env_c = registry.get_env_constructor(os.environ.get("TAU3_DOMAIN", "banking_knowledge"))
                            new, rec = AR.decide(v["name"], args, AR.dump_db(self.toolkit.db), self.task_dict, env_c)
                        except Exception as e:  # never break the episode; log and run unchanged
                            new, rec = None, {"error": repr(e)}
                        rec.update(task_id=self.task_id, episode_id=self.episode_id, call_id=v["id"])
                        AR.log(rec)
                        if new is not None:
                            args = new
                if _is_write(v["name"], args):
                    self.n_writes += 1
                call = ToolCall(id=v["id"], name=v["name"], arguments=args, requestor="assistant")
                return AssistantMessage(role="assistant", content=None, tool_calls=[call]), state
            return AssistantMessage(role="assistant", content=v["content"] or ""), state

        def _present(self, v):
            """t3-present (experiments/t3-present-1214/PREREG.md §2): first text reply that mentions delivery options is
            held back for arms B/D/F and rewritten after an internal tool result; A0 sends it unchanged."""
            import present as P
            pc = P.cfg()
            if pc is None or self.present_rec is not None or v["kind"] != "final" or not P.TRIG.search(v.get("content") or ""):
                return v
            key = f"{self.task_id}|{self._seed}"
            arm = pc["assign"].get(key)
            rec = {"key": key, "arm": arm, "n_actions_before": len(self.session.actions) - 1, "draft": v.get("content") or "",
                   "module": P.__file__, "bridge": __file__}
            self.present_rec = rec
            if arm is None:
                rec["unassigned"] = True
                return v
            if arm == "A0":
                return v
            txt, nrec = P.note(arm, self.toolkit.db, self.session.actions[:-1])
            rec.update(nrec)
            draft, ack, v2 = self.session.rewrite(P.items(txt, f"ipc_{self.episode_id}"))
            rec["draft_is_last"] = ack.get("draft_is_last")
            rec["after_kind"] = v2["kind"]
            return v2

        def _stage2_step(self, cfg, state):
            """Stage 2 single-step arms (scripts/tau3/stage2_runtime.py); evaluation only."""
            import stage2_runtime as S2
            import arg_replace as AR
            if self.s2 is None:
                self.s2 = S2.Stage2(cfg, self.task_id, self._policy, AR.log)
            s = self.s2
            stop_msg = AssistantMessage(role="assistant", content="###STOP###")
            if s.done:
                return stop_msg, state
            if not s.started:
                s.started = True
                cid, txt = s.first_text(self._seed_native)
                self.session.inject(S2.native_result(cid, txt))
            while True:
                if s.n_actions >= S2.MAX_ACTIONS:
                    s.finish("step_cap")
                    return stop_msg, state
                v = self.session.next_action()
                s.n_actions += 1
                if v["kind"] != "invoke":
                    s.finish("no_call_text", {"text": (v.get("content") or "")[:3000]})
                    return stop_msg, state
                name, args = v["name"], v["arguments"] or {}
                if S2.is_ob(name, args):
                    s.finish("call", {"call": S2.inner_args(args)})
                    return stop_msg, state
                if name == "call_discoverable_agent_tool" and isinstance(args, dict) and args.get("agent_tool_name") == S2.TOOL:
                    out = S2.run_tool(cfg, args) if s.arm == 4 else json.dumps({"error": "unknown tool"})
                    s.events.append({"stage": "tool", "args": S2.inner_args(args), "result": out[:3000]})
                    self.session.inject(S2.native_result(v["id"], out))
                    continue
                if _is_write(name, args) or name.startswith("transfer_to_human"):
                    s.finish("other_write", {"name": name, "args": args})
                    return stop_msg, state
                s.events.append({"stage": "read", "name": name, "args": str(args)[:300]})
                call = ToolCall(id=v["id"], name=name, arguments=args, requestor="assistant")
                return AssistantMessage(role="assistant", content=None, tool_calls=[call]), state

        def is_stop(self, message):
            return bool(self.s2 is not None and self.s2.done)

        def stop(self, message=None, state=None):
            if self.closed:
                return
            self.closed = True
            self.session.close({"task_id": self.task_id, "episode_id": self.episode_id, "seed": self._seed,
                                "present": self.present_rec, "started": self.t0, "ended": time.time()})

    return NexAUBridgeAgent


def _arg_replace_cfg():
    c = os.environ.get("TAU3_ARG_REPLACE")
    if c and c.startswith("@"):   # @<path>: config in a file (qsub -v cannot carry commas)
        return json.load(open(c[1:]))
    return json.loads(c) if c else None


def _is_write(name, args):
    try:
        import v2_runtime as R
        return R.is_write(name, args)
    except Exception:
        return False


def create_nexau_bridge_agent(tools, domain_policy, **kwargs):
    task = kwargs.get("task")
    return agent_class()(tools, domain_policy, task_id=getattr(task, "id", None), task=task)

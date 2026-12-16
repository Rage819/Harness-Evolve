"""Stage 2 single-step arms, bridge side (docs/stage2_form_prereg.md). Imported by bridge.py when
TAU3_ARG_REPLACE has mode "stage2". Evaluation only.

Each branch starts from the A0 branch's own history up to and including its open_bank call (native seed). That call is
never executed: the bridge answers it with the arm's text (arm 3: an independent clean-context review; arm 4: an
instruction to use the policy tool), then lets the agent act. Read tools run in the environment as usual. The episode
ends (agent stop, nothing executed, no user simulator turn) at the first of:
  open_bank call  -> outcome "call" (arguments recorded)
  text to customer -> "no_call_text";  other write / transfer -> "other_write";  8 agent actions -> "step_cap"
Arm is read from the task id: <state>__s2a<arm>__k<j>.
"""
import json, os, re, urllib.request
from pathlib import Path

OB = "open_bank_account_4821"
TOOL = "compute_account_recommendation"
MAX_ACTIONS = 8


def arm_of(task_id):
    m = re.search(r"__s2a(\d)__", task_id or "")
    return int(m.group(1)) if m else None


def state_of(task_id):
    return (task_id or "").split("__s2a")[0]


def native_result(call_id, content):
    return {"role": "tool", "tool_call_id": call_id, "content": json.dumps({"result": content}, indent=2, ensure_ascii=False)}


def is_ob(name, args):
    return name == "call_discoverable_agent_tool" and isinstance(args, dict) and args.get("agent_tool_name") == OB


def inner_args(args):
    a = args.get("arguments") if isinstance(args, dict) else None
    if isinstance(a, str):
        try:
            return json.loads(a)
        except Exception:
            return {"_unparsed": a}
    return a or {}


_CACHE = {}


def _load(path):
    if path not in _CACHE:
        _CACHE[path] = json.load(open(path))
    return _CACHE[path]


def review_prompt(cfg, state, policy, pending_type):
    ctx = _load(cfg["arm3_ctx"])[state]
    parts = [cfg["review_intro"], "## Bank policy\n" + policy, "## Today's date\n" + ctx["date"],
             "## The customer's own statements (verbatim, in order)\n" + "\n\n".join(f"[{i + 1}] {u}" for i, u in enumerate(ctx["customer"])),
             "## Customer records (outputs of record look-up tools)\n" + "\n\n".join(f"### {r['tool']}\n{r['result']}" for r in ctx["records"]),
             "## Knowledge-base documents retrieved during the conversation\n" + "\n\n".join(f"### {d['title']} (id: {d['id']})\n{d['content']}" for d in ctx["docs"]),
             cfg["review_question"].replace("{account_type}", str(pending_type))]
    return "\n\n".join(parts)


def call_llm(prompt):
    base = os.environ["LLM_BASE_URL"].rstrip("/")
    body = {"model": os.environ["LLM_MODEL"], "max_tokens": 16384, "messages": [{"role": "user", "content": prompt}]}
    req = urllib.request.Request(base + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": "Bearer " + os.environ.get("LLM_API_KEY", "")})
    with urllib.request.urlopen(req, timeout=3600) as r:
        out = json.loads(r.read())
    msg = out["choices"][0]["message"]
    return msg.get("content") or "", msg.get("reasoning_content") or msg.get("reasoning") or "", out.get("usage") or {}


def parse_review(text):
    objs = []
    for m in re.finditer(r"\{[^{}]*\}", text or ""):
        try:
            o = json.loads(m.group(0))
            if isinstance(o, dict) and o.get("account_class"):
                objs.append(o)
        except Exception:
            pass
    return objs[-1] if objs else None


def run_tool(cfg, args):
    import importlib.util
    spec = importlib.util.spec_from_file_location("s2_policy_tool", cfg["tool_module"])
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    a = inner_args(args)
    try:
        return json.dumps(mod.compute_account_recommendation(a), ensure_ascii=False, default=str)
    except Exception as e:
        return json.dumps({"error": f"tool failed: {e!r}"})


class Stage2:
    def __init__(self, cfg, task_id, policy, log):
        self.cfg, self.task_id, self.policy, self.log = cfg, task_id, policy, log
        self.arm, self.state = arm_of(task_id), state_of(task_id)
        self.started, self.done, self.n_actions, self.events = False, False, 0, []

    def first_text(self, seed_native):
        last = seed_native[-1]
        call = last["tool_calls"][0]
        pending = json.loads(call["function"]["arguments"])
        pend_inner = inner_args(pending)
        rec = {"stage": "start", "a0_call": pend_inner}
        if self.arm == 3:
            try:
                content, reasoning, usage = call_llm(review_prompt(self.cfg, self.state, self.policy, pend_inner.get("account_type")))
                derived = parse_review(content) or parse_review(reasoning)
                rec.update(review_content=content[-4000:], review_reasoning_chars=len(reasoning), review_usage=usage, review_derived=derived)
            except Exception as e:
                derived = None; rec.update(review_error=repr(e))
            txt = (self.cfg["texts"]["3"].replace("{review}", json.dumps(derived, ensure_ascii=False)) if derived
                   else self.cfg["texts"]["3_inconclusive"])
        else:
            txt = self.cfg["texts"][str(self.arm)]
        rec["text"] = txt
        self.events.append(rec)
        return call["id"], txt

    def finish(self, outcome, extra=None):
        self.done = True
        r = {"task_id": self.task_id, "state": self.state, "arm": self.arm, "outcome": outcome, "n_actions": self.n_actions,
             "events": self.events}
        r.update(extra or {})
        self.log(r)

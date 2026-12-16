"""t3-replay: restore the tau2 banking_knowledge environment to the state just before a recorded agent decision and
execute read-only tool calls there (continuation after an intervention). Runs in the tau2 venv (Python 3.12).
TRAIN|DIAG only: tasks loaded from per-task files of whitelisted ids."""
import json, re, sys, copy
from pathlib import Path
TAU2 = Path('/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau2-bench')
sys.path.insert(0, str(TAU2 / 'src'))
from tau2.domains.banking_knowledge.environment import get_environment
from tau2.data_model.tasks import Task
from tau2.data_model.message import ToolCall, AssistantMessage, UserMessage, ToolMessage
HE = '/scratch/users/astar/cfar/yux/tangxj/Harness-Evolve'
_src = open(HE + '/experiments/causal-evolve-v9/bench_t3.py').read()
OK = set(re.findall(r'"(task_\d+)"', _src[_src.index('TRAIN = ['):_src.index(']', _src.index('TRAIN = ['))])) | \
     set(re.findall(r'task_\d+', open(HE + '/experiments/tau3-split/diagnostic_tasks.txt').read()))
TASKDIR = TAU2 / 'data/tau2/domains/banking_knowledge/tasks'
READ_PREFIX = ('KB_search', 'get_', 'list_discoverable', 'unlock_discoverable', 'log_verification')

def load_task(tid):
    assert tid in OK, f'{tid} not in TRAIN|DIAG'
    return Task.model_validate(json.load(open(TASKDIR / f'{tid}.json')))

def _msg(m):
    r = m['role']
    tcs = [ToolCall(id=t['id'], name=t['name'], arguments=t.get('arguments') or {}, requestor=t.get('requestor', 'assistant' if r == 'assistant' else 'user'))
           for t in (m.get('tool_calls') or [])] or None
    if r == 'assistant': return AssistantMessage(role='assistant', content=m.get('content'), tool_calls=tcs)
    if r == 'user': return UserMessage(role='user', content=m.get('content'), tool_calls=tcs)
    if r == 'tool': return ToolMessage(id=m['id'], role='tool', content=m.get('content'), requestor=m.get('requestor', 'assistant'))
    return None

def sim_prefix(sim, n_agent_tool_results, n_user_texts):
    """Prefix of tau2 messages that contains exactly n agent tool results and n user text turns (state at decision)."""
    out, nt, nu = [], 0, 0
    for m in sim['messages']:
        if m['role'] == 'assistant' and (nt >= n_agent_tool_results and nu >= n_user_texts): break
        if m['role'] == 'user' and m.get('content') and not m.get('tool_calls'):
            if nu >= n_user_texts: break
            nu += 1
        out.append(m)
        if m['role'] == 'tool' and m.get('requestor', 'assistant') == 'assistant': nt += 1
    while out and out[-1]['role'] in ('assistant', 'user') and out[-1].get('tool_calls'): out.pop()  # no dangling calls
    return out

class Env:
    def __init__(self, tid, sim, n_agent_tool_results, n_user_texts):
        self.task = load_task(tid)
        self.env = get_environment(retrieval_variant='bm25', task=self.task)
        pre = [x for x in (_msg(m) for m in sim_prefix(sim, n_agent_tool_results, n_user_texts)) if x is not None]
        init = self.task.initial_state
        self.env.set_state(init.initialization_data if init else None, init.initialization_actions if init else None, pre, strict=False)
        self.n_prefix = len(pre)
    def call(self, name, arguments, call_id='replay'):
        inner = str((arguments or {}).get('agent_tool_name') or '') if name == 'call_discoverable_agent_tool' else ''
        if not (name.startswith(READ_PREFIX) or inner.startswith(('get_', 'list_'))): raise ValueError(f'not read-only: {name} {inner}')
        return self.env.get_response(ToolCall(id=call_id, name=name, arguments=arguments, requestor='assistant')).content

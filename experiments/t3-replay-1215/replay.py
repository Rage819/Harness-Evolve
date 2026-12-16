"""t3-replay engine (12-14 night, Claude). Next-decision replay of a recorded agent decision under an injected note.

Context = the exact LLM request (system prompt, history, tool schemas, params) recorded by the NexAU tracer for the call
whose output was the decision of interest. An arm appends the same two messages the live t3-present bridge used
(assistant tool call `internal_policy_check` + tool result = HEADER + body); arm 'none' appends nothing (pure resample).
The model is then sampled; read-only tool calls are executed for real in the tau2 environment restored to the state at
that point (envtool.Env, BM25 retrieval) and wrapped like the harness does (KB dedup + {"result": ...}); the episode
stops at the first terminal decision:
  write   : any non-read tool call (incl. call_discoverable_agent_tool) -> returned with name + args
  message : assistant text to the customer
  transfer: transfer_to_human_agents
  cap     : more than MAX_READS read calls
Runs in the tau2 venv. TRAIN|DIAG tasks only."""
import json, re, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import envtool
from openai import OpenAI
MAX_READS = 12
HEADER = ("[Internal bank system note - not visible to the customer.] Your previous reply was held back and not sent. "
          "Write the reply you will send to the customer now.")
HEADER_WRITE = ("[Internal bank system note - not visible to the customer.] Your pending action was held back and not executed. "
                "Decide your next step now.")

def llm_calls(trial_dir):
    t = json.load(open(os.path.join(trial_dir, 'agent', 'nexau_in_memory_tracer.json'))); L = []
    def f(n):
        if n['type'] == 'LLM': L.append(n)
        for c in n.get('children') or []: f(c)
    for n in t: f(n)
    return sorted(L, key=lambda n: n['start_time'])

def counts(msgs):
    """agent tool results and customer text turns in a tracer context (aligns with tau2 prefix)."""
    nt = sum(1 for m in msgs if m['role'] == 'tool' and not str(m.get('tool_call_id', '')).startswith('ipc_'))
    nu = sum(1 for m in msgs if m['role'] == 'user')
    return nt, nu

def trial_dedup(calls):
    """Did this trial's harness dedup KB_search results? (any dedup notice anywhere in the trial)"""
    return any('already returned by KB_search call' in json.dumps(c['inputs']['messages'][-6:]) or
               'already returned by KB_search call' in json.dumps(c['outputs']) for c in calls) or \
           any('already returned by KB_search call' in json.dumps(calls[-1]['inputs']['messages']) for _ in [0])

def kb_state(msgs):
    """Rebuild the harness KB dedup state (_KB_SEEN, call counter) from the context."""
    ids = {tc['id'] for m in msgs if m['role'] == 'assistant' for tc in (m.get('tool_calls') or []) if tc['function']['name'] == 'KB_search'}
    seen, k, dedup = {}, 0, False
    for m in msgs:
        if m['role'] == 'tool' and m.get('tool_call_id') in ids:
            k += 1; c = str(m.get('content') or '')
            dedup |= 'already returned by KB_search call' in c
            try: c = json.loads(c).get('result', c)
            except Exception: pass
            for ch in re.split(r"(?m)^(?=\d+\. [^\n]*\n\s+ID: )", str(c)):
                mm = re.search(r"^\s*ID: (\S+)", ch, re.M)
                if mm and 'already returned by KB_search call' not in ch: seen.setdefault(mm.group(1), k)
    return seen, k, dedup

def kb_dedup(out, st):
    seen, kcalls = st['seen'], st['k'] + 1; st['k'] = kcalls; kept = []
    for ch in re.split(r"(?m)^(?=\d+\. [^\n]*\n\s+ID: )", out):
        m = re.search(r"^\s*ID: (\S+)", ch, re.M)
        if not m: kept.append(ch); continue
        doc = m.group(1)
        if doc in seen:
            title = ch.splitlines()[0] if ch.strip() else ""
            kept.append(f"{title}\n   ID: {doc}\n   (full text already returned by KB_search call #{seen[doc]} earlier in this conversation)\n\n")
        else: seen[doc] = kcalls; kept.append(ch)
    return "".join(kept)

def wrap(name, content, st):
    val = content
    if name != 'call_discoverable_agent_tool':   # harness passes discoverable-tool output through as a string
        try: val = json.loads(content)
        except Exception: val = content
    if name == 'KB_search' and isinstance(val, str) and st.get('dedup'): val = kb_dedup(val, st)
    return json.dumps({"result": val}, indent=2, ensure_ascii=False)

def is_read(name, args):
    if name == 'call_discoverable_agent_tool':
        inner = str((args or {}).get('agent_tool_name') or '')
        return inner.startswith(('get_', 'list_'))
    return name.startswith(envtool.READ_PREFIX)

class Replayer:
    def __init__(self, base, key, model='qwen3.8-27b'):
        self.cli = OpenAI(base_url=base, api_key=key, timeout=1800, max_retries=2); self.model = model
    def run(self, call, sim, tid, dedup, note=None, seed=None, ipc_id='ipc_replay', header=HEADER):
        inp = call['inputs']; msgs = list(inp['messages'])
        if note is not None:
            msgs += [{"role": "assistant", "content": "", "tool_calls": [{"id": ipc_id, "type": "function", "function": {"name": "internal_policy_check", "arguments": "{}"}}]},
                     {"role": "tool", "tool_call_id": ipc_id, "content": header + "\n\n" + note}]
        nt, nu = counts(inp['messages']); env = None
        seen, k, _ = kb_state(inp['messages']); st = {'seen': seen, 'k': k, 'dedup': dedup}
        reads = []
        for step in range(MAX_READS + 1):
            kw = dict(model=self.model, messages=msgs, tools=inp['tools'], tool_choice=inp.get('tool_choice', 'auto'), max_tokens=inp.get('max_tokens', 16384))
            if seed is not None: kw['seed'] = seed + step
            r = self.cli.chat.completions.create(**kw); m = r.choices[0].message
            tcs = m.tool_calls or []
            if not tcs:
                return dict(kind='message', content=m.content or '', reads=reads)
            out_msg = {"role": "assistant", "content": m.content or "", "tool_calls": [{"id": tc.id, "type": "function", "function": {"name": tc.function.name, "arguments": tc.function.arguments}} for tc in tcs]}
            msgs.append(out_msg); tool_msgs = []
            for tc in tcs:
                name = tc.function.name
                try: args = json.loads(tc.function.arguments or '{}')
                except Exception: args = {}
                if name == 'transfer_to_human_agents': return dict(kind='transfer', reads=reads)
                if not is_read(name, args):
                    return dict(kind='write', name=name, args=args, reads=reads, content=m.content or '')
                if len(reads) >= MAX_READS: return dict(kind='cap', reads=reads)
                if env is None: env = envtool.Env(tid, sim, nt, nu)
                try: res = env.call(name, args, tc.id)
                except Exception as e: res = f"Error: {e}"
                reads.append(dict(name=name, args=args))
                tool_msgs.append({"role": "tool", "tool_call_id": tc.id, "content": wrap(name, res, st)})
            msgs += tool_msgs
        return dict(kind='cap', reads=reads)

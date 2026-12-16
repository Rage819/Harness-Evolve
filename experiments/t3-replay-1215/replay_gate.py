"""t3-replay v3 (12-15, Claude): same next-decision replay as replay.py (unchanged, frozen for v2b), plus an optional ACTION GATE.
gate = dict(names=[base tool names], msg=str). On the FIRST write whose base name (inner agent_tool_name for
call_discoverable_agent_tool) is in names, the write is NOT a terminal decision: it gets a tool result {"result": msg}, every other
tool call in the same assistant message gets {"result": "Not executed: an earlier call in this step was blocked."}, and the
episode continues. The gate fires at most once; a second gated write is returned as the terminal decision (scored Wrong).
Output adds gated=True/False. Everything else (reads executed in restored env, KB dedup, MAX_READS cap) is identical to replay.py."""
import json, re, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import replay as R, envtool
base = lambda n: re.sub(r'_\d+$', '', str(n or ''))

class GateReplayer(R.Replayer):
    def run(self, call, sim, tid, dedup, note=None, seed=None, ipc_id='ipc_replay', header=R.HEADER, gate=None):
        inp = call['inputs']; msgs = list(inp['messages'])
        if note is not None:
            msgs += [{"role": "assistant", "content": "", "tool_calls": [{"id": ipc_id, "type": "function", "function": {"name": "internal_policy_check", "arguments": "{}"}}]},
                     {"role": "tool", "tool_call_id": ipc_id, "content": header + "\n\n" + note}]
        nt, nu = R.counts(inp['messages']); env = None
        seen, k, _ = R.kb_state(inp['messages']); st = {'seen': seen, 'k': k, 'dedup': dedup}
        reads = []; gated = False; blocked = None
        for step in range(R.MAX_READS + 3):
            kw = dict(model=self.model, messages=msgs, tools=inp['tools'], tool_choice=inp.get('tool_choice', 'auto'), max_tokens=inp.get('max_tokens', 16384))
            if seed is not None: kw['seed'] = seed + step
            r = self.cli.chat.completions.create(**kw); m = r.choices[0].message
            tcs = m.tool_calls or []
            if not tcs:
                return dict(kind='message', content=m.content or '', reads=reads, gated=gated, blocked=blocked)
            msgs.append({"role": "assistant", "content": m.content or "", "tool_calls": [{"id": tc.id, "type": "function", "function": {"name": tc.function.name, "arguments": tc.function.arguments}} for tc in tcs]})
            tool_msgs = []; stop = False
            for tc in tcs:
                if stop:
                    tool_msgs.append({"role": "tool", "tool_call_id": tc.id, "content": json.dumps({"result": "Not executed: an earlier call in this step was blocked."})}); continue
                name = tc.function.name
                try: args = json.loads(tc.function.arguments or '{}')
                except Exception: args = {}
                if name == 'transfer_to_human_agents': return dict(kind='transfer', reads=reads, gated=gated, blocked=blocked)
                if not R.is_read(name, args):
                    bn = base(args.get('agent_tool_name')) if name == 'call_discoverable_agent_tool' else name
                    if gate and not gated and bn in gate['names']:
                        gated = True; blocked = bn; stop = True
                        tool_msgs.append({"role": "tool", "tool_call_id": tc.id, "content": json.dumps({"result": gate['msg']}, ensure_ascii=False)}); continue
                    return dict(kind='write', name=name, args=args, reads=reads, content=m.content or '', gated=gated, blocked=blocked)
                if len(reads) >= R.MAX_READS: return dict(kind='cap', reads=reads, gated=gated, blocked=blocked)
                if env is None: env = envtool.Env(tid, sim, nt, nu)
                try: res = env.call(name, args, tc.id)
                except Exception as e: res = f"Error: {e}"
                reads.append(dict(name=name, args=args))
                tool_msgs.append({"role": "tool", "tool_call_id": tc.id, "content": R.wrap(name, res, st)})
            msgs += tool_msgs
        return dict(kind='cap', reads=reads, gated=gated, blocked=blocked)

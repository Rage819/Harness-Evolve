"""Selection test: given what the customer said and the tool-naming passages in docs the agent ITSELF retrieved
(state at first transfer, else whole run), can Haiku pick the write operations the request needs? Compare with
gold, with 'all candidates', and with what the Qwen agent actually executed. Train+diag, 2 runs/task
(prefer runs with a transfer). Spend cap $0.5 at a conservative $1/M in, $5/M out."""
import json, re, random, collections, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import required_ops as R
import mech_open as M
M.CAP = 0.5
_ask0 = M.ask
def ask(prompt, mt=600):
    import anthropic, hashlib
    k = hashlib.sha256((M.MODEL + prompt).encode()).hexdigest()
    if k in M.CACHE: return M.CACHE[k]
    if M.SPEND['usd'] > M.CAP: return None
    r = anthropic.Anthropic().messages.create(model=M.MODEL, max_tokens=mt, thinking={'type': 'disabled'}, messages=[{'role': 'user', 'content': prompt}])
    txt = ''.join(b.text for b in r.content if getattr(b, 'type', '') == 'text')
    M.SPEND['usd'] += r.usage.input_tokens * 1e-6 + r.usage.output_tokens * 5e-6; M.SPEND['calls'] += 1
    M.SPEND['tok_in'] = M.SPEND.get('tok_in', 0) + r.usage.input_tokens
    if r.stop_reason != 'max_tokens': M.CACHE[k] = txt
    json.dump(M.CACHE, open(M.X + '/cache.json', 'w')); json.dump(M.SPEND, open(M.X + '/spend.json', 'w'))
    return txt
def passage(tool):
    out = []
    for dk, txt in R.tooldocs.items():
        i = txt.find(tool)
        if i >= 0: out.append(R.docs[dk].get('title', '')[:90] + ': ...' + txt[max(0, i - 450):i + 150].replace('\n', ' ') + '...')
    return ' | '.join(out)[:900]
PROMPT = """You are auditing a bank customer-service conversation. Below is everything the customer has said so far, and the
operations (tools) that appear in the knowledge-base documents the agent retrieved, each with the passage that mentions it.
Decide which of these operations must be performed (by the agent, or by the customer with a tool the agent gives them)
to fully and correctly resolve the customer's requests under the bank's procedures. Only include write operations that
are actually required for THIS customer's situation; exclude ones that do not apply.

Customer said:
{user}

Candidate operations:
{cands}

Return JSON only: {{"required": ["<tool name>", ...]}}"""
rows = []
by = collections.defaultdict(list)
import glob, gzip
for p in R.paths:
    try: d = json.load(open(p))
    except Exception: continue
    tid = d.get('task_id')
    if tid in R.T and d.get('reward_info') and R.gold(tid): by[tid].append(d)
rng = random.Random(7)
for tid, ds in sorted(by.items()):
    tr = [d for d in ds if any(tc['name'] == 'transfer_to_human_agents' for m in d['messages'] if m['role'] == 'assistant' for tc in m.get('tool_calls') or [])]
    pool = tr if len(tr) >= 2 else tr + rng.sample([d for d in ds if d not in tr], min(2 - len(tr), len(ds) - len(tr)))
    for d in pool[:2]:
        user = ''; seen = set(); pend = {}; stop = False; did = set()
        for m in d['messages']:
            if m['role'] == 'user' and not stop: user += '\n- ' + (m.get('content') or '')[:600]
            if m['role'] == 'tool' and pend.get(m.get('id')) and not stop: seen |= {t for t in R.PAT.findall(m.get('content') or '') if R.isw(t)}
            if m['role'] == 'assistant':
                for tc in m.get('tool_calls') or []:
                    pend[tc['id']] = tc['name'] == 'KB_search'
                    a = tc.get('arguments') or {}
                    if tc['name'] in ('call_discoverable_agent_tool', 'give_discoverable_user_tool'):
                        n = a.get('agent_tool_name') or a.get('discoverable_tool_name') or a.get('tool_name')
                        if n: did.add(n)
                    if tc['name'] == 'transfer_to_human_agents': stop = True
        if not seen: continue
        cands = '\n'.join(f'- {t}: {passage(t)}' for t in sorted(seen))
        out = ask(PROMPT.format(user=user[-6000:], cands=cands))
        if out is None: continue
        try: sel = set(json.loads(re.search(r'\{.*\}', out, re.S).group(0))['required'])
        except Exception: sel = set()
        rows.append(dict(tid=tid, G=sorted(R.gold(tid)), seen=sorted(seen), sel=sorted(sel & seen), did=sorted(did), transfer=d in tr))
def sc(E, G): return (len(E & G) / len(G), len(E & G) / len(E) if E else 0.0, E == G, G <= E)
mean = lambda x: sum(x) / len(x)
print(f"{len(rows)} states, {len({r['tid'] for r in rows})} tasks; spend(conservative) ${M.SPEND['usd']:.3f}, in-tokens {M.SPEND.get('tok_in', 0)}")
for name, key in (('all candidates', 'seen'), ('Haiku selection', 'sel'), ('Qwen agent executed (whole run)', 'did')):
    s = [sc(set(r[key]), set(r['G'])) for r in rows]
    print(f"  {name:32s} recall {mean([x[0] for x in s]):.2f} precision {mean([x[1] for x in s]):.2f} exact {mean([x[2] for x in s]):.2f} covers-all {mean([x[3] for x in s]):.2f}")
json.dump(rows, open(M.X + '/select_ops.json', 'w'), indent=1)

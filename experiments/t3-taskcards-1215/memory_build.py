"""Part B: explicit causal-memory entries m = (E_m, D_m, trigger gamma_m, scope S_m) for the 65 TRAIN|DIAG tasks.
  code entries  : deterministic, one per distinct sandbox NEG pair (X done first breaks Y) found in any task (run/order_deps.json)
  policy entries: Haiku writes 1 entry per task with a census decision (t3-causal-1214 mech_*.json), from census text + the task's
                  required KB documents; the entry must cite a doc id and a VERBATIM quote (checked deterministically in check step).
usage: python memory_build.py code | policy   -> run/mem_code.json, run/mem_policy.json  (policy: Haiku, cap $1.5)"""
import json, re, os, sys, threading, collections
from concurrent.futures import ThreadPoolExecutor
X = os.path.dirname(os.path.abspath(__file__)); C = '/scratch/users/astar/cfar/yux/tangxj/Harness-Evolve/experiments/t3-causal-1214'
KB = '/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau2-bench/data/tau2/domains/banking_knowledge/documents'
CARDS = json.load(open(X + '/run/cards.json'))
def doc_text(i):
    try: d = json.load(open(f'{KB}/{i}.json'))
    except Exception: return None
    return (d.get('title', '') + '\n' + d.get('content', '')) if isinstance(d, dict) else str(d)
def code_entries():
    D = json.load(open(X + '/run/order_deps.json')); seen = {}
    for tid, r in sorted(D.items()):
        for n in r.get('neg', []):
            k = (n['X'], n['Y'])
            if k in seen: seen[k]['source_tasks'].append(tid); continue
            err = re.sub(r"'[^']*'", "'<id>'", n['err'])[:160]
            seen[k] = dict(id=f'C{len(seen) + 1:02d}', kind='code', source_tasks=[tid],
                E=dict(statement=f"If {n['X']} is executed before {n['Y']} for the same customer, {n['Y']} then fails ({err}).", evidence=dict(sandbox=True, tool_error=err)),
                D=dict(statement=f"When both are needed, call {n['Y']} before {n['X']}."),
                trigger=dict(tool=n['X'], also_needs=n['Y'], docs=[], cue=f"about to call {n['X']} while {n['Y']} is also part of the request"),
                scope=dict(applies_when=f"the request needs both {n['X']} and {n['Y']}", not_when=f"{n['Y']} is not needed"),
                mechanism='order', evidence_level='code-verified (sandbox)')
    return list(seen.values())
PP = """You are writing ONE entry of a causal memory for a bank customer-service agent. The entry must be reusable for OTHER customers.
Below: what went wrong in past runs of one task (an analyst's notes), the tools the correct solution uses, and the policy documents of
this task (with their doc ids).

ANALYST NOTES
decision point: {decision}
governing rule (analyst's paraphrase, may be imprecise): {governing}
failure label counts: {labels}
per-run notes:
{whys}

CORRECT SOLUTION WRITES (tool names, in order): {writes}

POLICY DOCUMENTS
{docs}

Write a JSON object with exactly these fields:
{{"E": {{"statement": "<the environment/policy fact that makes the wrong action wrong; general, about the bank's rules>",
        "doc_id": "<one doc id from the list above that states this fact>",
        "quote": "<an EXACT substring copied character-for-character from that document, 5-40 words, that states the fact>"}},
 "D": {{"statement": "<what the agent should do at this decision point instead; one or two sentences>"}},
 "trigger": {{"tool": "<the tool name whose call is the decision point (copy from the writes list, or the tool the agent wrongly called)>",
             "cue": "<the situation, in words a new conversation would show, in which this entry should be recalled>"}},
 "scope": {{"applies_when": "<conditions>", "not_when": "<conditions where the entry must NOT be applied>"}}}}
Rules: no customer names, account/transaction/user ids, dates or this customer's amounts (policy thresholds and fees are fine).
Output only the JSON."""
def policy_entries():
    import anthropic
    cl = anthropic.Anthropic(); spent = [0.0]; lock = threading.Lock(); out = {}
    M = {}
    for f in ('mech_0.json', 'mech_1.json', 'mech_2.json', 'mech_3.json', 'mech_known.json'): M.update(json.load(open(f'{C}/{f}')))
    todo = [t for t in sorted(M) if t in CARDS and M[t].get('decision')]
    def one(tid):
        m = M[tid]; c = CARDS[tid]
        req = c['query']['required_documents'] or []
        g = str(m.get('governing') or '')
        gn = g.replace('(', '').replace(')', '')
        def cited_in(i):
            t = i.replace('(', '').replace(')', '').split('_')
            return any('_'.join(t[k:]) in gn for k in range(1, len(t) - 1))   # a suffix of >= 2 tokens, e.g. 'general_002'
        cited = [i for i in req if cited_in(i)]
        order = cited + [i for i in req if i not in cited]   # REVIEW: census-cited docs first
        docs = '\n\n'.join(f'[{i}]\n{(doc_text(i) or "")[:2000]}' for i in order[:24])
        whys = '\n'.join(f"- [{r['label']}] {r['why']}" for r in m['runs'][:6])
        p = PP.format(decision=m['decision'], governing=m['governing'], labels=dict(collections.Counter(r['label'] for r in m['runs'])), whys=whys,
                      writes=c['gold']['writes'], docs=docs)
        e = {'_unparsed': ''}
        for _ in range(2):
            with lock:
                if spent[0] > 1.5: return
            try: r = cl.messages.create(model='claude-haiku-5-5', max_tokens=1500, thinking={'type': 'disabled'}, messages=[{'role': 'user', 'content': p}])
            except Exception as ex: e = {'_error': str(ex)[:200]}; continue
            with lock: spent[0] += (r.usage.input_tokens * 1 + r.usage.output_tokens * 5) / 1e6
            t = ''.join(b.text for b in r.content if getattr(b, 'type', '') == 'text')
            mm = re.search(r'\{.*\}', t, re.S)
            try: e = json.loads(mm.group(0)); break
            except Exception: e = {'_unparsed': t}
        e.update(id=f'P_{tid}', kind='policy', source_tasks=[tid], mechanism=collections.Counter(r['label'] for r in m['runs']).most_common(1)[0][0],
                 evidence_level='L1 (observational census)')
        with lock:
            out[tid] = e; json.dump([out[t] for t in sorted(out)], open(X + '/run/mem_policy.json', 'w'), indent=1)   # REVIEW: incremental save
    with ThreadPoolExecutor(8) as ex: list(ex.map(one, todo))
    print(f'policy entries {len(out)} / {len(todo)}, spent <= ${spent[0]:.3f}')
    return [out[t] for t in sorted(out)]
if __name__ == '__main__':
    if sys.argv[1] == 'code':
        e = code_entries(); json.dump(e, open(X + '/run/mem_code.json', 'w'), indent=1); print('code entries', len(e))
    else:
        e = policy_entries(); json.dump(e, open(X + '/run/mem_policy.json', 'w'), indent=1)

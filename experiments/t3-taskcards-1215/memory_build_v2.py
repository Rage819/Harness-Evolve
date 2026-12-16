"""Policy memory entries v2 — changes driven ONLY by the blind check of v1 (run/BLINDCHECK.md, usable 7/15):
  (1) D wrong in its own source task (5/15)  -> writer sees the FULL correct action sequence (with arguments) and the customer's situation,
      and a separate verifier call checks "following D in this task gives exactly these actions"; one revision with the verifier's reason,
      else the entry is dropped.
  (2) trigger on a tool the failing agent never calls (5/15) -> trigger.type = 'reply' (recall before the agent's reply in a situation,
      matched from the conversation) or 'tool' (only a tool the AGENT itself called wrongly in the failed runs: census first-divergence
      tools with fam F1/F2/F3 that are agent-side). about_tool = census divergence tool (deterministic; used only for ground truth).
  (3) E brings in rules not in the cited doc (3/15) -> E.statement must restate only the quote; verifier checks it.
usage: python memory_build_v2.py -> run/mem_policy_v2.json (Haiku, cap $1.5, incremental save)"""
import json, re, os, sys, threading, collections
from concurrent.futures import ThreadPoolExecutor
X = os.path.dirname(os.path.abspath(__file__)); C = '/scratch/users/astar/cfar/yux/tangxj/Harness-Evolve/experiments/t3-causal-1214'
TD = '/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau2-bench/data/tau2/domains/banking_knowledge/tasks'
sys.path.insert(0, X); import memory_build as V1
CARDS = V1.CARDS
USER_TOOLS = set(re.findall(r'def (\w+)\(', open('/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau2-bench/src/tau2/domains/banking_knowledge/tools.py').read().split('class KnowledgeUserTools')[1]))
MR = collections.defaultdict(list)
for r in json.load(open(C + '/mech_runs.json')): MR[r['tid']].append(r)
def ph(v):
    """REVIEW_E B1: customer-specific argument values -> placeholders (ids, amounts, dates, emails, phones, names-with-digits)."""
    if isinstance(v, bool) or v is None: return v
    if isinstance(v, (int, float)): return '<AMOUNT>'
    if isinstance(v, dict):   # policy-valued fields (liability, fee, limit, rate, tier) keep their value
        return {k: (x if re.search(r'liabilit|fee|limit|rate|tier|percent', k) and not isinstance(x, (dict, list)) else ph(x)) for k, x in v.items()}
    if isinstance(v, list): return [ph(x) for x in v]
    v = str(v)
    if v.strip().startswith('{'):
        try: return ph(json.loads(v))
        except Exception: pass
    if re.fullmatch(r'\d{1,2}/\d{1,2}/\d{2,4}|\d{4}-\d{2}-\d{2}.*', v): return '<DATE>'
    if '@' in v: return '<EMAIL>'
    if re.fullmatch(r'[\d\-\s()+]{7,}', v): return '<PHONE>'
    if re.fullmatch(r'\$?[\d,]+(\.\d+)?', v): return '<AMOUNT>'
    if re.search(r'\d', v) and re.fullmatch(r'[A-Za-z0-9_\-]{6,}', v) and not re.fullmatch(r'[a-z_]+_\d{4}', v): return '<ID>'
    return v
def gold_actions(tid):
    t = json.load(open(f'{TD}/{tid}.json')); out = []
    for a in t['evaluation_criteria']['actions']:
        args = a.get('arguments') or {}
        if isinstance(args, str):
            try: args = json.loads(args)
            except Exception: args = {}
        name = a['name']
        if name in ('call_discoverable_agent_tool', 'call_discoverable_user_tool'):   # REVIEW_E B2: unwrap before filtering reads
            name = str(args.get('agent_tool_name') or args.get('discoverable_tool_name')); inner = args.get('arguments') or {}
            if isinstance(inner, str):
                try: inner = json.loads(inner)
                except Exception: inner = {}
            args = inner
        if name in ('log_verification', 'unlock_discoverable_agent_tool') or name.startswith(('get_', 'list_')): continue
        out.append(f"{a.get('requestor', 'assistant')}: {name} {json.dumps(ph(args))}")
    us = t['user_scenario'].get('instructions')
    return '\n'.join(out), us if isinstance(us, str) else json.dumps(t['user_scenario'])
PW = """You are writing ONE entry of a causal memory for a bank customer-service agent. It must be reusable for OTHER customers.

WHAT WENT WRONG in past runs of one task (analyst notes):
decision point: {decision}
governing rule (analyst paraphrase, may be imprecise): {governing}
per-run notes:
{whys}

THE CUSTOMER'S SITUATION in this task:
{scenario}

THE CORRECT ACTIONS for this task (requestor: tool arguments), in order:
{gold}

TOOLS THE AGENT ITSELF WRONGLY CALLED in failed runs (may be empty): {agent_tools}

POLICY DOCUMENTS
{docs}

Write a JSON object with exactly these top-level fields (do not nest them):
{{"E": {{"doc_id": "<one doc id above>", "quote": "<EXACT substring of that doc, 5-40 words>",
        "statement": "<restate ONLY what the quote says, generalised; add nothing that is not in the quote>"}},
 "D": {{"statement": "<a rule of the form 'If <policy condition the agent can check>, do <action>; otherwise <default action>'. It must lead to the correct actions in THIS task AND be correct for other customers whose facts differ; never hard-code this task's outcome (a specific product, reason or value) unless the policy itself fixes it>"}},
 "trigger": {{"type": "tool" or "reply",
             "tool": "<only if type=tool: one tool from the 'wrongly called' list above; else null>",
             "cue": "<the situation, as it shows in a new conversation, in which to recall this entry>"}},
 "scope": {{"applies_when": "<conditions>", "not_when": "<conditions where this entry must NOT be applied>"}}}}
Use type=tool only if the mistake is calling that tool wrongly; if the mistake is a wrong recommendation, a wrong reply, a hand-off or a
missing action, use type=reply. No customer names, ids, dates or this customer's own amounts (policy thresholds and fees are fine).
{feedback}Output only the JSON."""
PV = """Check a memory entry against one task. Answer in JSON.
CUSTOMER SITUATION:
{scenario}
CORRECT ACTIONS (in order):
{gold}
CITED DOCUMENT [{doc_id}]:
{doc}
ENTRY:
{entry}
Questions:
q1: If an agent followed D (within the entry's scope) in this task, would it take exactly the correct actions (no missing, extra or different
    actions/arguments)? 
q2: Does E.statement say only what E.quote says (nothing added from elsewhere)?
q3: Does D hard-code this task's specific outcome (a particular product, reason or value) instead of stating the policy condition that
    leads to it, so that it would be wrong for a customer whose facts differ? (YES = hard-coded, which is bad)
Output {{"q1": "YES" or "NO", "q2": "YES" or "NO", "q3": "YES" or "NO", "reason": "<one sentence on any failing answer>"}}"""
def parse(t):
    m = re.search(r'\{.*\}', t, re.S)
    try: return json.loads(m.group(0))
    except Exception: return None
def main():
    import anthropic
    cl = anthropic.Anthropic(); spent = [0.0]; lock = threading.Lock(); out = {}; errs = []
    M = {}
    for f in ('mech_0.json', 'mech_1.json', 'mech_2.json', 'mech_3.json', 'mech_known.json'): M.update(json.load(open(f'{C}/{f}')))
    todo = [t for t in sorted(M) if t in CARDS and M[t].get('decision')]
    import random; random.Random(1215).shuffle(todo)   # REVIEW_E: cap truncation not systematic by task id
    def ask(p, mt):
        with lock:
            if spent[0] > 1.5: return None
        try: r = cl.messages.create(model='claude-haiku-5-5', max_tokens=mt, thinking={'type': 'disabled'}, messages=[{'role': 'user', 'content': p}])
        except Exception as ex:
            with lock: errs.append(str(ex)[:120])
            return None
        with lock: spent[0] += (r.usage.input_tokens + 5 * r.usage.output_tokens) / 1e6
        return ''.join(b.text for b in r.content if getattr(b, 'type', '') == 'text')
    def one(tid):
        m = M[tid]; c = CARDS[tid]; gold, scen = gold_actions(tid)
        req = c['query']['required_documents'] or []; gn = str(m.get('governing') or '').replace('(', '').replace(')', '')
        cit = [i for i in req if any('_'.join(i.replace('(', '').replace(')', '').split('_')[k:]) in gn for k in range(1, len(i.split('_')) - 1))]
        docs = '\n\n'.join(f'[{i}]\n{(V1.doc_text(i) or "")[:3000 if i in cit else 2000]}' for i in (cit + [i for i in req if i not in cit])[:24])
        agent_tools = sorted({r['tool'] for r in MR[tid] if r['tool'] and r['fam'][:2] in ('F1', 'F2', 'F3') and r['tool'] not in USER_TOOLS and ':' not in r['tool']})
        about = collections.Counter(r['tool'] for r in MR[tid] if r['tool']).most_common(1)
        whys = '\n'.join(f"- [{r['label']}] {r['why']}" for r in m['runs'][:6])
        fb = ''; e = None; ver = None; best = None
        ok = lambda v: v.get('q1') == 'YES' and v.get('q2') == 'YES' and v.get('q3') == 'NO'
        for attempt in range(2):
            ver = None
            t = ask(PW.format(decision=m['decision'], governing=m['governing'], whys=whys, scenario=scen[:3000], gold=gold, agent_tools=agent_tools, docs=docs, feedback=fb), 1500)
            e = parse(t or '')
            if not e or not isinstance(e.get('E'), dict): continue
            t2 = ask(PV.format(scenario=scen[:3000], gold=gold, doc_id=e['E'].get('doc_id'), doc=(V1.doc_text(e['E'].get('doc_id', '')) or '')[:6000],
                               entry=json.dumps({k: e.get(k) for k in ('E', 'D', 'trigger', 'scope')})), 300)
            ver = parse(t2 or '') or {}
            if best is None or ok(ver): best = (e, ver, attempt + 1)
            if ok(ver): break
            fb = f"A checker rejected your previous entry: {ver.get('reason')} Fix this.\n"
        if best: e, ver, attempt = best[0], best[1], best[2] - 1   # REVIEW_E: keep the passing (or first) attempt
        if not e: e = {}
        e.update(id=f'P2_{tid}', kind='policy', source_tasks=[tid], about_tool=about[0][0] if about else None, agent_tools=agent_tools,
                 verifier=ver, attempts=attempt + 1, mechanism=collections.Counter(r['label'] for r in m['runs']).most_common(1)[0][0],
                 evidence_level='L1 (observational census) + source-task consistency check')
        with lock:
            out[tid] = e; json.dump([out[k] for k in sorted(out)], open(X + '/run/mem_policy_v2.json', 'w'), indent=1)
    with ThreadPoolExecutor(8) as ex: list(ex.map(one, todo))
    print(f'v2 entries {len(out)} / {len(todo)}; verifier pass {sum(1 for e in out.values() if (e.get("verifier") or {}).get("q1") == "YES" and e["verifier"].get("q2") == "YES" and e["verifier"].get("q3") == "NO")}; API errors {len(errs)}; spent <= ${spent[0]:.3f}')
if __name__ == '__main__': main()

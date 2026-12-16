"""Environment mechanism for open_bank_account.account_class (τ³ banking), train+diag only.
 product docs --Haiku--> fact sheet per product; customer instructions --Haiku--> criteria per decision;
 criteria x fact sheets --Haiku--> selected product; compare with gold. Cached; spend capped."""
import json, re, glob, os, sys, hashlib, threading, collections
from concurrent.futures import ThreadPoolExecutor
B = '/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau2-bench/data/tau2/domains/banking_knowledge'
HE = '/scratch/users/astar/cfar/yux/tangxj/Harness-Evolve'
X = os.path.dirname(os.path.abspath(__file__))
MODEL, CAP = 'claude-haiku-5-5', 1.0
CACHE = json.load(open(X + '/cache.json')) if os.path.exists(X + '/cache.json') else {}
SPEND = json.load(open(X + '/spend.json')) if os.path.exists(X + '/spend.json') else {'usd': 0, 'calls': 0}
LOCK = threading.Lock()
def ask(prompt, max_tokens=3000):
    k = hashlib.sha256((MODEL + prompt).encode()).hexdigest()
    if k in CACHE: return CACHE[k]
    if SPEND['usd'] > CAP: raise SystemExit('spend cap')
    import anthropic
    r = anthropic.Anthropic().messages.create(model=MODEL, max_tokens=max_tokens, thinking={'type': 'disabled'},
                                              messages=[{'role': 'user', 'content': prompt}])
    txt = ''.join(b.text for b in r.content if getattr(b, 'type', '') == 'text')
    usd = r.usage.input_tokens * 0.10e-6 + r.usage.output_tokens * 0.50e-6
    with LOCK:
        SPEND['usd'] += usd; SPEND['calls'] += 1
        if r.stop_reason != 'max_tokens': CACHE[k] = txt
        json.dump(CACHE, open(X + '/cache.json', 'w')); json.dump(SPEND, open(X + '/spend.json', 'w'))
    return txt
def jparse(t):
    t = t[t.find('{'):t.rfind('}') + 1]; return json.loads(t)
FAM = {'checking': 'checking_accounts', 'savings': 'savings_accounts', 'business_checking': 'business_checking_accounts',
       'business_savings': 'business_savings_accounts'}
def products(fam):
    by = collections.defaultdict(list)
    for f in sorted(glob.glob(f'{B}/documents/doc_{fam}_*.json')):
        m = re.match(rf'doc_{fam}_(.+?)_\d+$', os.path.basename(f)[:-5])
        if m and 'general' not in m.group(1) and 'program' not in m.group(1) and 'holders' not in m.group(1):
            d = json.load(open(f)); by[m.group(1)].append(d.get('title', '') + '\n' + d.get('content', ''))
    return {k: '\n\n'.join(v)[:14000] for k, v in by.items()}
FACT = """Below are the bank's internal documents for ONE account product. Write a compact fact sheet (at most 14 lines,
"attribute: value"), covering exactly what a customer would use to choose: exact product name (as used when opening),
monthly fee and waiver conditions, minimum balance / opening deposit, APY and compounding, withdrawal limits,
ATM fee rebates, overdraft fees, eligibility restrictions (age, business age, relationship, etc.), promotional or
time-limited terms, any other distinctive perk. Use only the documents.

{doc}"""
CRIT = """A customer will open a {atype} account at a bank. From the customer's script below, list what the customer
requires or wants for THIS {atype} account (ignore other accounts/tasks). Return JSON only:
{{"hard": ["<testable condition>", ...], "objective": "<what to maximise/minimise among acceptable products, or none>"}}

Customer script:
{ins}"""
SEL = """Choose the {atype} account product for this customer, applying the bank's product facts exactly.
Customer hard requirements: {hard}
Objective among acceptable products: {obj}

Product fact sheets:
{sheets}

Return JSON only: {{"acceptable": ["<product name>", ...], "chosen": "<product name>", "why": "<one sentence>"}}"""
def norm(s): return re.sub(r'[^a-z]', '', s.lower().replace('account', '').replace('savings', '').replace('checking', ''))
def main():
    src = open(HE + '/experiments/causal-evolve-v9/bench_t3.py').read()
    TRAIN = set(re.findall(r'"(task_\d+)"', src[src.index('TRAIN = ['):src.index(']', src.index('TRAIN = ['))]))
    DIAG = set(re.findall(r'task_\d+', open(HE + '/experiments/tau3-split/diagnostic_tasks.txt').read()))
    T = {i: json.load(open(f'{B}/tasks/{i}.json')) for i in sorted(TRAIN | DIAG)}  # per-task files, TRAIN|DIAG only
    dec = []
    for tid in sorted(TRAIN | DIAG):
        for a in T[tid]['evaluation_criteria'].get('actions') or []:
            if a['name'] == 'call_discoverable_agent_tool' and a['arguments'].get('agent_tool_name', '').startswith('open_bank_account'):
                g = json.loads(a['arguments']['arguments']); dec.append((tid, g['account_type'], g['account_class']))
    sheets = {}
    jobs = [(fam, p, txt) for fam in set(FAM[d[1]] for d in dec) for p, txt in products(fam).items()]
    with ThreadPoolExecutor(8) as ex:
        for (fam, p, _), s in zip(jobs, ex.map(lambda j: ask(FACT.format(doc=j[2]), 1200), jobs)): sheets.setdefault(fam, {})[p] = s
    out = []
    def one(d):
        tid, atype, gold = d
        ins = json.load(open(f'{B}/tasks/{tid}.json'))['user_scenario']['instructions']
        ins = ins if isinstance(ins, str) else json.dumps(ins)
        c = jparse(ask(CRIT.format(atype=atype, ins=ins[:12000]), 1500))
        sh = '\n\n'.join(f'### {v}' for v in sheets[FAM[atype]].values())
        s = jparse(ask(SEL.format(atype=atype, hard=json.dumps(c['hard']), obj=c.get('objective'), sheets=sh), 800))
        return dict(tid=tid, atype=atype, gold=gold, crit=c, chosen=s['chosen'], acceptable=s['acceptable'], why=s['why'],
                    hit=norm(s['chosen']) == norm(gold), gold_acceptable=any(norm(x) == norm(gold) for x in s['acceptable']))
    with ThreadPoolExecutor(6) as ex: out = list(ex.map(one, dec))
    json.dump({'sheets': sheets, 'decisions': out}, open(X + '/mech_open.json', 'w'), indent=1)
    for r in out: print(f"{r['tid']} {r['atype']:17s} gold={r['gold']!r:28s} mech={r['chosen']!r:30s} {'OK' if r['hit'] else 'MISS'} acceptable={len(r['acceptable'])} gold_in={r['gold_acceptable']}")
    print(f"mechanism picks gold: {sum(r['hit'] for r in out)}/{len(out)}; gold among acceptable {sum(r['gold_acceptable'] for r in out)}/{len(out)}; spend ${SPEND['usd']:.3f}")
if __name__ == '__main__': main()

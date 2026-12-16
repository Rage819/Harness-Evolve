"""Step 2: propose condition from TRAIN contrasts -> verify on TRAIN instances (gate) -> store only if it passes ->
predict DIAG decisions. Six decision points. TRAIN|DIAG only (test never touched).
Situation per instance = (a) other gold args of the action, minus ids/PII/fees (what a correct agent would fill) and
(b) for need-based choices, the customer's turns from one rollout of that task (a passing run if any), up to the
decision call, plus (order_debit_card) the account level from the task DB.
Arms on DIAG: doc only | gated memory (rule+doc if the rule passed the gate, else doc only) | rule+doc (ungated) |
agent's own per-call accuracy. Gate: rule (with docs) reproduces >= 80% of its TRAIN instances.
Spend cap $1.0 at conservative $1/M in, $5/M out."""
import json, re, glob, os, hashlib, collections, runpy, io, contextlib, random
X = os.path.dirname(os.path.abspath(__file__)); HE = '/scratch/users/astar/cfar/yux/tangxj/Harness-Evolve'
B = '/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau2-bench/data/tau2/domains/banking_knowledge'
with contextlib.redirect_stdout(io.StringIO()): g = runpy.run_path(X + '/failure_census.py')
gold, unpack, paths = g['gold'], g['unpack'], g['paths']
src = open(HE + '/experiments/causal-evolve-v9/bench_t3.py').read()
TRAIN = set(re.findall(r'"(task_\d+)"', src[src.index('TRAIN = ['):src.index(']', src.index('TRAIN = ['))]))
DIAG = set(re.findall(r'task_\d+', open(HE + '/experiments/tau3-split/diagnostic_tasks.txt').read()))
OK = TRAIN | DIAG
SP, CP = X + '/spend_pipe.json', X + '/cache_pipe.json'
SPEND = json.load(open(SP)) if os.path.exists(SP) else {'usd': 0, 'calls': 0}
CACHE = json.load(open(CP)) if os.path.exists(CP) else {}
class Cap(Exception): pass
def ask(prompt, mt=700):
    k = hashlib.sha256(prompt.encode()).hexdigest()
    if k in CACHE: return CACHE[k]
    if SPEND['usd'] > 1.0: raise Cap()
    import anthropic
    r = anthropic.Anthropic().messages.create(model='claude-haiku-5-5', max_tokens=mt, thinking={'type': 'disabled'}, messages=[{'role': 'user', 'content': prompt}])
    t = ''.join(b.text for b in r.content if getattr(b, 'type', '') == 'text')
    SPEND['usd'] += r.usage.input_tokens * 1e-6 + r.usage.output_tokens * 5e-6; SPEND['calls'] += 1
    if r.stop_reason != 'max_tokens': CACHE[k] = t
    json.dump(CACHE, open(CP, 'w')); json.dump(SPEND, open(SP, 'w')); return t
DOCS = {os.path.basename(f)[:-5]: json.load(open(f)) for f in glob.glob(B + '/documents/*.json')}
def docs_matching(prefix, needle, cap=9000):
    out = [f"## {d.get('title','')}\n{d['content']}" for k, d in sorted(DOCS.items()) if k.startswith(prefix) and needle in d.get('content', '').lower()]
    return '\n\n'.join(out)[:cap]
def product_sheets(fams, cap=12000):
    """compact per-product docs (first 700 chars of each product's docs) for need-based selection"""
    by = collections.defaultdict(str)
    for k, d in sorted(DOCS.items()):
        for fam in fams:
            m = re.match(rf'doc_{fam}_(.+?)_\d+$', k)
            if m and 'general' not in m.group(1) and len(by[(fam, m.group(1))]) < 1400:
                by[(fam, m.group(1))] += f"[{d.get('title','')}] " + re.sub(r'\s+', ' ', d.get('content', ''))[:700] + ' '
    return '\n'.join(f'### {fam}/{p}: {v}' for (fam, p), v in by.items())[:cap]
DPTS = {
 'credit provisional credit': dict(tool='file_credit_card_transaction_dispute', key='eligible_for_provisional_credit', conv=False, docs=lambda: docs_matching('doc_credit_cards_', 'provisional credit')),
 'debit provisional credit': dict(tool='file_debit_card_transaction_dispute', key='provisional_credit_eligible', conv=False, docs=lambda: docs_matching('doc_bank_accounts_', 'provisional credit')),
 'debit pin_compromised': dict(tool='file_debit_card_transaction_dispute', key='pin_compromised', conv=True, docs=lambda: docs_matching('doc_bank_accounts_', 'pin_compromised') or docs_matching('doc_bank_accounts_', 'dispute', 9000)),
 'debit card_design': dict(tool='order_debit_card', key='card_design', conv=True, level=True, docs=lambda: docs_matching('doc_bank_accounts_', 'tier (', 9000)),
 'debit delivery_option': dict(tool='order_debit_card', key='delivery_option', conv=True, level=True, docs=lambda: docs_matching('doc_bank_accounts_', 'tier (', 9000)),
 'open account_class': dict(tool='open_bank_account', key='account_class', conv=True, docs=lambda: product_sheets(['checking_accounts', 'savings_accounts', 'business_checking_accounts', 'business_savings_accounts'])),
 'credit card_type (recommendation)': dict(tool='apply_for_credit_card', key='card_type', conv=True, docs=lambda: product_sheets(['credit_cards'])),
}
DROP = re.compile(r'(_id$|^id$|name|phone|email|address|last_4|fee|summary|statement$)')
def accounts(tid):
    t = json.load(open(f'{B}/tasks/{tid}.json')); out = {}
    def walk(o):
        if isinstance(o, dict):
            if 'accounts' in o and isinstance(o['accounts'], dict): out.update(o['accounts'].get('data', o['accounts']))
            for v in o.values(): walk(v)
        elif isinstance(o, list):
            for v in o: walk(v)
    walk(t.get('initial_state') or {})
    db = json.load(open(B + '/db.json'))['accounts']; return {**db.get('data', db), **out}
RUNS = collections.defaultdict(list)
for split, p in paths:
    if 'task_' not in p: continue
    try: d = json.load(open(p))
    except Exception: continue
    if d.get('task_id') in OK and d.get('reward_info'): RUNS[d['task_id']].append(d)
def convo(tid, tool):
    ds = sorted(RUNS[tid], key=lambda d: -((d['reward_info'].get('reward') or 0) >= 1))
    d = ds[0]; txt = ''
    for m in d['messages']:
        if any(tool in json.dumps(tc.get('arguments') or {}) or tc['name'] == tool for tc in m.get('tool_calls') or []): break
        if m['role'] == 'user' and m.get('content'): txt += '\n- ' + m['content'][:500]
    return txt[-2500:]
def instances(dp, tids):
    out = []
    for tid in sorted(tids & OK):
        for a in gold(tid):
            if re.sub(r'_\d+$', '', a['tool']) != dp['tool'] or dp['key'] not in a['args']: continue
            ctx = {k: v for k, v in a['args'].items() if k != dp['key'] and not DROP.search(k) and v not in (None, '')}
            if dp.get('level'):
                acc = accounts(tid).get(a['args'].get('account_id'), {}); ctx['account_level'] = acc.get('level') or acc.get('account_type')
            s = json.dumps(ctx)
            if dp['conv']: s += '\nCustomer said:' + convo(tid, dp['tool'])
            out.append(dict(tid=tid, sit=s, y=str(a['args'][dp['key']]).strip().lower()))
    return out
PRED = """Bank policy / product information:
{docs}
{rule}
Situation:
{sit}

Choose the correct value of "{key}" for this action. Allowed values seen before: {opts}.
Answer JSON only: {{"value": "<value>"}}"""
LEARN = """Bank policy / product information:
{docs}

Past cases with the CORRECT value of "{key}" (verified outcomes):
{ex}

Write the decision rule that maps the situation to "{key}": which conditions (customer needs, account facts, dispute
facts) select which value, consistent with ALL cases and the policy. At most 150 words, as if/then rules."""
def yhat(t):
    m = re.search(r'"value"\s*:\s*"?([^"}\n]+)"?', t or ''); return m.group(1).strip().lower() if m else None
def norm(v): return re.sub(r'[^a-z0-9]', '', (v or '').lower().replace('account', ''))
RULEP = '\nDecision rule learned from verified past cases (memory):\n{r}\n'
out = {}; res = collections.defaultdict(collections.Counter)
try:
    for name, dp in DPTS.items():
        tr, dg = instances(dp, TRAIN), instances(dp, DIAG)
        if len(tr) < 2 or not dg: print('skip', name, len(tr), len(dg)); continue
        docs = dp['docs'](); opts = sorted({i['y'] for i in tr + dg})
        ex = '\n'.join(f"- SITUATION: {i['sit']}\n  -> {dp['key']} = {i['y']}" for i in tr)[:14000]
        rule = ask(LEARN.format(docs=docs, key=dp['key'], ex=ex))
        P = lambda i, r: yhat(ask(PRED.format(docs=docs, rule=RULEP.format(r=r) if r else '', sit=i['sit'], key=dp['key'], opts=opts), 80))
        fit = sum(norm(P(i, rule)) == norm(i['y']) for i in tr) / len(tr)
        passed = fit >= 0.8
        for i in dg:
            pd, pr = norm(P(i, None)), norm(P(i, rule))
            for arm, v in (('doc only', pd), ('rule+doc (ungated)', pr), ('gated memory', pr if passed else pd)):
                res[name][arm + ' n'] += 1; res[name][arm] += v == norm(i['y'])
        out[name] = dict(rule=rule, train_fit=fit, passed=passed, n_train=len(tr), n_diag=len(dg), diag_tasks=sorted({i['tid'] for i in dg}))
except Cap:
    print('SPEND CAP reached; partial results')
# agent's own per-call accuracy on DIAG tasks
for name, dp in DPTS.items():
    gl = collections.defaultdict(list)
    for tid in DIAG:
        for a in gold(tid):
            if re.sub(r'_\d+$', '', a['tool']) == dp['tool'] and dp['key'] in a['args']: gl[tid].append(a)
    for tid, ds in RUNS.items():
        if tid not in gl: continue
        for d in ds:
            for m in d['messages']:
                for tc in m.get('tool_calls') or []:
                    n, x = unpack(tc['name'], tc.get('arguments'))
                    if re.sub(r'_\d+$', '', n) != dp['tool'] or dp['key'] not in x: continue
                    best = max(gl[tid], key=lambda a: sum(x.get(k) == v for k, v in a['args'].items()))
                    res[name]['agent n'] += 1; res[name]['agent'] += norm(str(x.get(dp['key']))) == norm(str(best['args'][dp['key']]))
print(f"\n{'decision point':36s} train diag  fit  gate | doc-only  ungated-rule  GATED  | agent(per call)")
tot = collections.Counter()
for name in DPTS:
    r, o = res[name], out.get(name)
    if not o: continue
    f = lambda a: f"{r[a]}/{r[a+' n']}"
    print(f"{name:36s} {o['n_train']:4d} {o['n_diag']:4d}  {o['train_fit']:.2f} {'PASS' if o['passed'] else 'fail'} | {f('doc only'):8s}  {f('rule+doc (ungated)'):12s}  {f('gated memory'):6s} | {r['agent']/max(r['agent n'],1):.2f} (n={r['agent n']})")
    for a in ('doc only', 'rule+doc (ungated)', 'gated memory'): tot[a] += r[a]; tot[a + ' n'] += r[a + ' n']
print('TOTAL', {a: f"{tot[a]}/{tot[a+' n']}" for a in ('doc only', 'rule+doc (ungated)', 'gated memory')}, f"spend ${SPEND['usd']:.3f}")
json.dump(out, open(X + '/cond_pipeline.json', 'w'), indent=1)

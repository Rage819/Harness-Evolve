"""Can an applicability condition be learned from TRAIN contrasts and predict held-out (diag) decisions?
Decision points: provisional-credit eligibility in file_credit_card_transaction_dispute (eligible_for_provisional_credit)
and file_debit_card_transaction_dispute (provisional_credit_eligible). Instances = gold actions of TRAIN|DIAG tasks only
(test never touched). Situation = the other gold arguments (ids / PII removed) = what a correct agent would have filled.
Arms on DIAG instances: majority | doc-only (policy passages) | learned rule (from train instances + docs) | rule only |
Qwen agent's own flag for the same transaction (rollouts). Spend cap $0.3 (conservative $1/M in, $5/M out)."""
import json, re, glob, os, hashlib, collections, runpy, io, contextlib
X = os.path.dirname(os.path.abspath(__file__)); HE = '/scratch/users/astar/cfar/yux/tangxj/Harness-Evolve'
with contextlib.redirect_stdout(io.StringIO()): g = runpy.run_path(X + '/failure_census.py')
T, gold, unpack, paths = g['T'], g['gold'], g['unpack'], g['paths']
src = open(HE + '/experiments/causal-evolve-v9/bench_t3.py').read()
TRAIN = set(re.findall(r'"(task_\d+)"', src[src.index('TRAIN = ['):src.index(']', src.index('TRAIN = ['))]))
DIAG = set(re.findall(r'task_\d+', open(HE + '/experiments/tau3-split/diagnostic_tasks.txt').read()))
ALLOWED = TRAIN | DIAG
DOCS = '/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau2-bench/data/tau2/domains/banking_knowledge/documents'
DP = {'file_credit_card_transaction_dispute': ('eligible_for_provisional_credit', 'doc_credit_cards_'),
      'file_debit_card_transaction_dispute': ('provisional_credit_eligible', 'doc_bank_accounts_')}
DROP = {'transaction_id', 'card_last_4_digits', 'full_name', 'user_id', 'phone', 'email', 'address', 'account_id', 'card_id', 'credit_card_account_id'}
SP = X + '/spend_cond.json'; CACHE_P = X + '/cache_cond.json'
SPEND = json.load(open(SP)) if os.path.exists(SP) else {'usd': 0, 'calls': 0}
CACHE = json.load(open(CACHE_P)) if os.path.exists(CACHE_P) else {}
def ask(prompt, mt=800):
    k = hashlib.sha256(prompt.encode()).hexdigest()
    if k in CACHE: return CACHE[k]
    if SPEND['usd'] > 0.3: raise SystemExit('spend cap')
    import anthropic
    r = anthropic.Anthropic().messages.create(model='claude-haiku-5-5', max_tokens=mt, thinking={'type': 'disabled'}, messages=[{'role': 'user', 'content': prompt}])
    t = ''.join(b.text for b in r.content if getattr(b, 'type', '') == 'text')
    SPEND['usd'] += r.usage.input_tokens * 1e-6 + r.usage.output_tokens * 5e-6; SPEND['calls'] += 1
    if r.stop_reason != 'max_tokens': CACHE[k] = t
    json.dump(CACHE, open(CACHE_P, 'w')); json.dump(SPEND, open(SP, 'w')); return t
def docs_for(prefix):
    out = []
    for f in sorted(glob.glob(f'{DOCS}/{prefix}*.json')):
        d = json.load(open(f))
        if 'provisional credit' in d.get('content', '').lower(): out.append(f"## {d.get('title','')}\n{d['content']}")
    return '\n\n'.join(out)[:9000]
def inst(split_set):
    out = []
    for tid in sorted(split_set & ALLOWED):
        for a in gold(tid):
            b = re.sub(r'_\d+$', '', a['tool'])
            if a['role'] == 'a' and b in DP:
                key = DP[b][0]
                feat = {k: v for k, v in a['args'].items() if k not in DROP and k != key}
                out.append(dict(tid=tid, tool=b, txn=a['args'].get('transaction_id'), feat=feat, y=str(a['args'].get(key)).lower()))
    return out
PRED = """Bank policy passages:
{docs}
{rule}
A dispute is being filed with these details:
{feat}
Under the bank's policy, should "{key}" be true or false for this dispute? Answer JSON only: {{"value": true|false}}"""
LEARN = """Bank policy passages:
{docs}

Below are past disputes with the CORRECT value of "{key}" (from verified outcomes). Some are true and some false.
{ex}

Write the decision rule that determines "{key}": the exact conditions (fields and thresholds) that make it true vs false,
consistent with ALL examples and the policy. At most 120 words, as an if/then rule."""
def yhat(t):
    m = re.search(r'"value"\s*:\s*(true|false)', t or '', re.I); return m.group(1).lower() if m else None
res = collections.defaultdict(lambda: collections.Counter())
rules = {}
for b, (key, pref) in DP.items():
    docs = docs_for(pref); tr = [i for i in inst(TRAIN) if i['tool'] == b]; dg = [i for i in inst(DIAG) if i['tool'] == b]
    ex = '\n'.join(f"- {json.dumps(i['feat'])} -> {key} = {i['y']}" for i in tr)
    rules[b] = ask(LEARN.format(docs=docs, key=key, ex=ex), 600)
    maj = collections.Counter(i['y'] for i in tr).most_common(1)[0][0]
    for i in dg:
        f = json.dumps(i['feat'])
        arms = {'majority (train)': maj,
                'doc only': yhat(ask(PRED.format(docs=docs, rule='', feat=f, key=key), 60)),
                'learned rule + doc': yhat(ask(PRED.format(docs=docs, rule='\nDecision rule learned from verified past cases:\n' + rules[b] + '\n', feat=f, key=key), 60)),
                'learned rule only': yhat(ask(PRED.format(docs='(not shown)', rule='\nDecision rule learned from verified past cases:\n' + rules[b] + '\n', feat=f, key=key), 60))}
        for a, v in arms.items(): res[(b, a)]['n'] += 1; res[(b, a)]['ok'] += (v == i['y'])
    print(f'\n### {b}: train {len(tr)} ({collections.Counter(i["y"] for i in tr)}), diag {len(dg)} ({collections.Counter(i["y"] for i in dg)})')
    print('learned rule:', rules[b].strip()[:900])
# Qwen agent: its own flag for the same (diag task, txn) in rollouts
gl = {(i['tid'], i['txn']): i for i in inst(DIAG)}
for split, p in paths:
    if split != 'diag': continue
    try: d = json.load(open(p))
    except Exception: continue
    tid = d.get('task_id')
    if tid not in DIAG: continue
    for m in d['messages']:
        if m['role'] != 'assistant': continue
        for tc in m.get('tool_calls') or []:
            n, x = unpack(tc['name'], tc.get('arguments')); b = re.sub(r'_\d+$', '', n)
            if b in DP and (tid, x.get('transaction_id')) in gl:
                i = gl[(tid, x.get('transaction_id'))]
                res[(b, 'Qwen agent (rollouts, per call)')]['n'] += 1; res[(b, 'Qwen agent (rollouts, per call)')]['ok'] += str(x.get(DP[b][0])).lower() == i['y']
print('\nDIAG (held-out) accuracy:')
for (b, a), c in sorted(res.items()): print(f'  {b[5:40]:36s} {a:32s} {c["ok"]}/{c["n"]} = {c["ok"]/c["n"]:.2f}')
print(f'spend (conservative) ${SPEND["usd"]:.3f}')
json.dump({'rules': rules}, open(X + '/cond_learn.json', 'w'), indent=1)

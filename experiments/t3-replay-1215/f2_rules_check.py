"""Score f2_rules.compute on all F2 decision contexts (run/contexts_f2.jsonl). Gold used ONLY for scoring.
Prints per field: n, abstain, accuracy on non-abstain, accuracy split by agent wrong/right, per-task table,
plus reading-B sensitivity for the debit provisional-credit field and the distinct (task, txn) decisions.
Run in the tau2 venv via Slurm CPU; output saved to run/f2_rules_check.txt."""
import json, sys, os, collections, io
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import envtool, replay, f2_rules

def norm(v):
    if v is None: return None
    s = str(v).strip().lower()
    if s in ('true', 'false'): return s == 'true'
    try: return float(s)
    except ValueError: return s

R = [json.loads(l) for l in open(os.path.join(HERE, 'run/contexts_f2.jsonl'))]
calls, sims, rows = {}, {}, []
for i, r in enumerate(R):
    assert r['tid'] in envtool.OK
    if r['trial'] not in calls:
        calls[r['trial']] = replay.llm_calls(r['trial']); sims[r['trial']] = json.load(open(r['trial'] + '/agent/tau2_simulation.json'))
    msgs = calls[r['trial']][r['call_idx']]['inputs']['messages']
    nt, nu = replay.counts(msgs)
    E = envtool.Env(r['tid'], sims[r['trial']], nt, nu)
    for f, v in r['fields'].items():
        out = {}
        for rd in ('A', 'B') if f == 'provisional_credit_eligible' else ('A',):
            val, ex = f2_rules.compute(f, r['tid'], E, msgs, r['args'], reading=rd)
            out[rd] = (val, ex)
        rows.append(dict(i=i, tid=r['tid'], field=f, txn=r['args'].get('transaction_id'), gold=norm(v['gold']), agent=norm(v['agent']),
                         agent_ok=v['ok'], A=out['A'], B=out.get('B')))

buf = io.StringIO()
def P(*a): print(*a); print(*a, file=buf)
def score(rs, key='A'):
    n = len(rs); ab = [x for x in rs if x[key][0] is None]; dec = [x for x in rs if x[key][0] is not None]
    ok = sum(norm(x[key][0]) == x['gold'] for x in dec)
    return n, len(ab), len(dec), ok
def fmt(n, ab, nd, ok): return f'n={n:3d} abstain={ab:3d} ({ab/max(n,1):.0%}) decided={nd:3d} acc={ok}/{nd}' + (f' ({ok/nd:.0%})' if nd else '')

for f in ('provisional_credit_eligible', 'eligible_for_provisional_credit', 'customer_max_liability_amount'):
    for key in (('A', 'B') if f == 'provisional_credit_eligible' else ('A',)):
        rs = [x for x in rows if x['field'] == f]
        P(f'\n=== {f}  reading {key}')
        P('all          ', fmt(*score(rs, key)))
        P('agent wrong  ', fmt(*score([x for x in rs if not x['agent_ok']], key)))
        P('agent right  ', fmt(*score([x for x in rs if x['agent_ok']], key)))
        P('agent itself  acc=%d/%d' % (sum(x['agent_ok'] for x in rs), len(rs)))
        for t in sorted({x['tid'] for x in rs}):
            P(f'  {t}  ', fmt(*score([x for x in rs if x['tid'] == t], key)), f" | agent acc={sum(x['agent_ok'] for x in rs if x['tid']==t)}/{sum(1 for x in rs if x['tid']==t)}")
        # distinct decisions: (task, txn, rule value, gold)
        C = collections.Counter((x['tid'], x['txn'], str(x[key][0]), str(x['gold']), x[key][1]['decision'][:90]) for x in rs)
        P('  distinct (task, txn, rule, gold, decision) x count:')
        for k, c in sorted(C.items()): P(f"    {c:2d} {k[0]} {k[1]} rule={k[2]} gold={k[3]} {'OK ' if k[2]==k[3] or (k[2]!='None' and norm(k[2])==norm(k[3])) else ('-- ' if k[2]=='None' else 'XX ')}{k[4]}")

P('\n=== sample explanations')
seen = set()
for x in rows:
    k = (x['field'], x['A'][1]['decision'][:30])
    if k in seen: continue
    seen.add(k); P(x['tid'], x['field'], json.dumps(x['A'][1])[:900])
open(os.path.join(HERE, 'run/f2_rules_check.txt'), 'w').write(buf.getvalue())
json.dump([dict(i=x['i'], tid=x['tid'], field=x['field'], txn=x['txn'], gold=x['gold'], agent=x['agent'], A=x['A'], B=x['B']) for x in rows],
          open(os.path.join(HERE, 'run/f2_rules_rows.json'), 'w'), default=str)

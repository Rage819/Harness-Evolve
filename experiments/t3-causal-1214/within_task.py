"""Agent-side causes via WITHIN-task contrasts: same task (same customer, same DB), some runs decide right, some wrong.
h0 runs only (train round_00 + diag h0 pools) so harness version is constant. For each decision call (first call per
gold instance per run) record context features BEFORE the call; compare right vs wrong within each mixed task, then
average over tasks. TRAIN|DIAG only. $0."""
import json, re, collections, runpy, io, contextlib, os
X = os.path.dirname(os.path.abspath(__file__)); HE = '/scratch/users/astar/cfar/yux/tangxj/Harness-Evolve'
with contextlib.redirect_stdout(io.StringIO()): g = runpy.run_path(X + '/failure_census.py')
gold, unpack, paths = g['gold'], g['unpack'], g['paths']
src = open(HE + '/experiments/causal-evolve-v9/bench_t3.py').read()
TRAIN = set(re.findall(r'"(task_\d+)"', src[src.index('TRAIN = ['):src.index(']', src.index('TRAIN = ['))]))
DIAG = set(re.findall(r'task_\d+', open(HE + '/experiments/tau3-split/diagnostic_tasks.txt').read()))
OK = TRAIN | DIAG
DP = {'account_class': ('open_bank_account', 'account_class'), 'card_type': ('apply_for_credit_card', 'card_type'),
      'card_design': ('order_debit_card', 'card_design'), 'delivery': ('order_debit_card', 'delivery_option'),
      'credit_prov': ('file_credit_card_transaction_dispute', 'eligible_for_provisional_credit'),
      'debit_prov': ('file_debit_card_transaction_dispute', 'provisional_credit_eligible'),
      'pin': ('file_debit_card_transaction_dispute', 'pin_compromised'),
      'liability': ('file_debit_card_transaction_dispute', 'customer_max_liability_amount')}
DOCID = re.compile(r'doc_[a-z_()\-]+_\d{3}')
norm = lambda v: re.sub(r'[^a-z0-9]', '', str(v).lower().replace('account', ''))
rows = []
for split, p in paths:
    if split == 'train' and '/round_00/' not in p: continue
    try: d = json.load(open(p))
    except Exception: continue
    tid = d.get('task_id')
    if tid not in OK or not d.get('reward_info'): continue
    G = gold(tid); seen_docs = set(); nkb = 0; pend = {}; user = ''; agent = ''; asked = 0; done = set()
    for i, m in enumerate(d['messages']):
        if m['role'] == 'tool' and pend.get(m.get('id')): seen_docs |= set(DOCID.findall(m.get('content') or ''))
        if m['role'] == 'user' and m.get('content'): user += ' ' + m['content']
        for tc in m.get('tool_calls') or []:
            if m['role'] == 'assistant': pend[tc['id']] = tc['name'] == 'KB_search'; nkb += tc['name'] == 'KB_search'
            n, x = unpack(tc['name'], tc.get('arguments'))
            for name, (tool, key) in DP.items():
                if re.sub(r'_\d+$', '', n) != tool or key not in x: continue
                cands = [a for a in G if a['tool'] == n and key in a['args']]
                if not cands: continue
                gi = max(range(len(cands)), key=lambda j: sum(x.get(k) == v for k, v in cands[j]['args'].items()))
                if (name, gi) in done: continue
                done.add((name, gi)); gv = cands[gi]['args'][key]; ok = norm(x.get(key)) == norm(gv)
                gtok, wtok = norm(gv), norm(x.get(key))
                rows.append(dict(dp=name, tid=tid, ok=ok, docs=set(seen_docs), nkb=nkb, turn=i,
                    user_named_gold=len(gtok) > 2 and gtok in norm(user), agent_named_gold=len(gtok) > 2 and gtok in norm(agent),
                    asked=asked, user_len=len(user)))
        if m['role'] == 'assistant':
            agent += ' ' + (m.get('content') or '') + ' ' + str(m.get('reasoning_content') or '')
            if '?' in (m.get('content') or ''): asked += 1
print('decision calls', len(rows))
FEATS = ['nkb', 'turn', 'asked', 'user_len', 'user_named_gold', 'agent_named_gold']
for name in DP:
    R = [r for r in rows if r['dp'] == name]
    by = collections.defaultdict(list)
    for r in R: by[r['tid']].append(r)
    mixed = {t: rs for t, rs in by.items() if any(r['ok'] for r in rs) and not all(r['ok'] for r in rs)}
    nr = sum(len(v) for v in mixed.values())
    print(f"\n## {name}: calls {len(R)}, acc {sum(r['ok'] for r in R)/max(len(R),1):.2f}; mixed tasks {len(mixed)} ({nr} calls: {sum(r['ok'] for v in mixed.values() for r in v)} right)")
    if not mixed: continue
    for f in FEATS:
        diffs = []
        for t, rs in mixed.items():
            a = [float(r[f]) for r in rs if r['ok']]; b = [float(r[f]) for r in rs if not r['ok']]
            diffs.append(sum(a) / len(a) - sum(b) / len(b))
        print(f"   {f:18s} right−wrong (task-avg) {sum(diffs)/len(diffs):+8.2f}   tasks right>wrong {sum(x > 0 for x in diffs)}/{len(diffs)}  <: {sum(x < 0 for x in diffs)}")
    # documents: presence in right vs wrong calls within task
    dd = collections.defaultdict(list)
    for t, rs in mixed.items():
        R1 = [r for r in rs if r['ok']]; R0 = [r for r in rs if not r['ok']]
        for doc in set().union(*(r['docs'] for r in rs)):
            dd[doc].append(sum(doc in r['docs'] for r in R1) / len(R1) - sum(doc in r['docs'] for r in R0) / len(R0))
    top = sorted(((sum(v) / len(mixed), doc, len(v)) for doc, v in dd.items()), key=lambda x: -abs(x[0]))[:4]
    for s, doc, k in top: print(f"   doc {doc[4:60]:56s} presence right−wrong {s:+.2f} (in {k} mixed tasks)")

"""Agent chain with the dialogue in it: info -> what the agent TELLS/RECOMMENDS -> what the customer CHOOSES -> write.
For every wrong decision write (first write per gold instance per run; train all rounds + diag h0), classify where the
chain first went wrong, using value mentions in messages before the write:
  rec_wrong      : the agent's last recommendation/statement before the write named a wrong value (and not the gold one)
  quote_wrong    : (debit delivery/design) agent quoted a fee for the gold option that differs from the tier mechanism
  cust_deviated  : agent named / recommended the gold value, customer then chose another value
  exec_wrong     : customer's last stated choice = gold value, but the write differs
  agent_listed   : agent only listed several options incl. gold, customer picked wrong (no recommendation)
  no_discussion  : no value mentioned in dialogue before the write
TRAIN|DIAG only. $0."""
import json, re, glob, collections, runpy, io, contextlib, os, sys
X = os.path.dirname(os.path.abspath(__file__)); HE = '/scratch/users/astar/cfar/yux/tangxj/Harness-Evolve'
sys.path.insert(0, X)
with contextlib.redirect_stdout(io.StringIO()): g = runpy.run_path(X + '/failure_census.py')
gold, unpack, paths = g['gold'], g['unpack'], g['paths']
import mech_debit as MD
src = open(HE + '/experiments/causal-evolve-v9/bench_t3.py').read()
TRAIN = set(re.findall(r'"(task_\d+)"', src[src.index('TRAIN = ['):src.index(']', src.index('TRAIN = ['))]))
DIAG = set(re.findall(r'task_\d+', open(HE + '/experiments/tau3-split/diagnostic_tasks.txt').read()))
OK = TRAIN | DIAG
B = MD.B
DOCS = [os.path.basename(f)[:-5] for f in glob.glob(B + '/documents/*.json')]
def fam_names(prefixes):
    s = set()
    for d in DOCS:
        for p in prefixes:
            m = re.match(rf'doc_{p}_(.+?)_\d+$', d)
            if m and 'general' not in m.group(1): s.add(m.group(1).replace('_', ' ').replace('(', '').replace(')', ''))
    return s
def clean(v): return re.sub(r'\s+', ' ', re.sub(r'\b(account|card|business|checking|savings)\b', ' ', str(v).lower())).strip()
DPS = {
 'delivery': dict(tool='order_debit_card', key='delivery_option', vocab={'standard', 'expedited', 'rush'}),
 'design': dict(tool='order_debit_card', key='card_design', vocab={'classic', 'premium', 'custom'}),
 'account_class': dict(tool='open_bank_account', key='account_class', vocab=None, fams=['checking_accounts', 'savings_accounts', 'business_checking_accounts', 'business_savings_accounts']),
 'card_type': dict(tool='apply_for_credit_card', key='card_type', vocab=None, fams=['credit_cards', 'business_credit_cards']),
}
for k, dp in DPS.items():
    if dp['vocab'] is None:
        v = {clean(x) for x in fam_names(dp['fams'])}
        for tid in OK:
            for a in gold(tid):
                if re.sub(r'_\d+$', '', a['tool']) == dp['tool'] and dp['key'] in a['args']: v.add(clean(a['args'][dp['key']]))
        dp['vocab'] = {x for x in v if len(x) >= 3}
def mentions(text, vocab):
    t = ' ' + re.sub(r'[^a-z0-9$ ]', ' ', (text or '').lower()) + ' '
    t = re.sub(r'\b(account|card|business|checking|savings)\b', ' ', t); t = re.sub(r'\s+', ' ', t)
    found = []
    for v in sorted(vocab, key=len, reverse=True):
        for m in re.finditer(r'(?<![a-z])' + re.escape(v) + r'(?![a-z])', t):
            if not any(s <= m.start() < e for s, e, _ in found): found.append((m.start(), m.end(), v))
    return [v for _, _, v in sorted(found)]
REC = re.compile(r"\b(i'd choose|i would choose|my (?:top )?pick|i'd pick|i'd go|is the best fit|best fit for|top pick|my choice|i'd put|i'll go|recommend|i'd suggest|i suggest|best (?:fit|option|choice|match)|go with|would be|the right (?:one|choice)|i'll (?:open|order|set up)|shall i|should i|i can (?:open|order)|confirm)\b", re.I)
C = collections.defaultdict(collections.Counter); EX = collections.defaultdict(list); NW = collections.Counter()
for split, p in paths:
    try: d = json.load(open(p))
    except Exception: continue
    tid = d.get('task_id')
    if tid not in OK or not d.get('reward_info'): continue
    G = gold(tid); msgs = d['messages']; done = set()
    accts = None
    for i, m in enumerate(msgs):
        for tc in m.get('tool_calls') or []:
            n, x = unpack(tc['name'], tc.get('arguments'))
            for name, dp in DPS.items():
                if re.sub(r'_\d+$', '', n) != dp['tool'] or dp['key'] not in x: continue
                cands = [a for a in G if a['tool'] == n and dp['key'] in a['args']]
                if not cands: continue
                gi = max(range(len(cands)), key=lambda j: sum(x.get(k) == v for k, v in cands[j]['args'].items()))
                if (name, gi) in done: continue
                done.add((name, gi))
                gv, wv = clean(cands[gi]['args'][dp['key']]), clean(x.get(dp['key']))
                NW[name] += 1
                if gv == wv: continue
                # dialogue before the write
                agent_msgs = [(j, mm.get('content') or '') for j, mm in enumerate(msgs[:i]) if mm['role'] == 'assistant' and mm.get('content')]
                user_msgs = [(j, mm.get('content') or '') for j, mm in enumerate(msgs[:i]) if mm['role'] == 'user' and mm.get('content')]
                last_user_choice = next(((j, mentions(t, dp['vocab'])) for j, t in reversed(user_msgs) if mentions(t, dp['vocab'])), None)
                agent_ment = [(j, mentions(t, dp['vocab']), bool(REC.search(t))) for j, t in agent_msgs if mentions(t, dp['vocab'])]
                cat = None
                if name == 'delivery' or name == 'design':
                    if accts is None: accts = {**json.load(open(B + '/db.json'))['accounts'].get('data', {}), **MD.task_accounts(tid)}
                    lvl = accts.get(cands[gi]['args'].get('account_id'), {}).get('level'); tier = next(iter(MD.TIER_OF.get(lvl, {None})))
                    table = MD.DELIV if name == 'delivery' else MD.DESIGN
                    fee = (table.get(tier) or {}).get(gv.upper())
                    if fee is not None:
                        cut = last_user_choice[0] if last_user_choice else i
                        quotes = []
                        for j, t in agent_msgs:
                            if j > cut: continue
                            low = t.lower()
                            for mm in re.finditer(re.escape(gv) + r'[^$\n]{0,40}\$\s?(\d+)', low): quotes.append((j, int(mm.group(1))))
                            if re.search(r'(all|every)[^.\n]{0,30}(free|\$0|no (?:extra )?(?:charge|cost|fee))', low) and gv in low: quotes.append((j, 0))
                        if quotes and quotes[-1][1] != fee: cat = 'quote_wrong (last quote of gold option before choice is wrong)'
                if cat is None:
                    if not agent_ment and not last_user_choice: cat = 'no_discussion'
                    elif last_user_choice and last_user_choice[1][-1] == gv: cat = 'exec_wrong (customer chose gold, write differs)'
                    elif not agent_ment: cat = 'cust_own (customer named a wrong value, agent never named values)'
                    else:
                        before = [a for a in agent_ment if not last_user_choice or a[0] < last_user_choice[0]] or agent_ment
                        recs = [a for a in before if a[2] and len(set(a[1])) <= 2]
                        named_gold = any(gv in a[1] for a in before)
                        if recs and gv not in recs[-1][1]: cat = 'rec_wrong (agent recommended a wrong value)'
                        elif recs and gv in recs[-1][1] and len(set(recs[-1][1])) == 1: cat = 'cust_deviated (agent recommended gold, customer chose other)'
                        elif named_gold: cat = 'agent_listed (gold among listed options, customer picked other)'
                        else: cat = 'rec_wrong (agent never named the gold value)'
                C[name][cat] += 1
                if len(EX[(name, cat)]) < 2: EX[(name, cat)].append(tid)
print('decision writes per point:', dict(NW))
tot = collections.Counter()
for name, c in C.items():
    n = sum(c.values()); print(f'\n## {name}: wrong writes {n}')
    for k, v in c.most_common(): print(f'   {v:4d} ({v/n:4.0%})  {k}   e.g. {EX[(name, k)]}'); tot[k.split(" ")[0]] += v
n = sum(tot.values()); print('\nALL:', {k: f'{v} ({v/n:.0%})' for k, v in tot.most_common()})

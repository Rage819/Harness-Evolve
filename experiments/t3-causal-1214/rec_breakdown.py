"""Why is the agent's recommendation wrong? (card_type, account_class; wrong writes; train all rounds + diag h0)
Product facts = verbatim numeric bullet lines of each product's docs (code, no LLM).
Per wrong write, before the write:
  A not considered : gold product never mentioned by the agent (sub: its docs never retrieved / retrieved)
  B fact error     : agent attributed a $/% number to the gold or the chosen product that appears nowhere in that
                     product's docs (number-level check, same line as the product name)
  C selection      : gold mentioned, no fact error detected -> reasoning over constraints chose another product
TRAIN|DIAG only. $0."""
import json, re, glob, collections, runpy, io, contextlib, os
X = os.path.dirname(os.path.abspath(__file__))
with contextlib.redirect_stdout(io.StringIO()): g = runpy.run_path(X + '/dialogue_chain.py')
gold, unpack, paths, DPS, mentions, clean, OK, B = g['gold'], g['unpack'], g['paths'], g['DPS'], g['mentions'], g['clean'], g['OK'], g['B']
FAMS = {'account_class': ['checking_accounts', 'savings_accounts', 'business_checking_accounts', 'business_savings_accounts'],
        'card_type': ['credit_cards', 'business_credit_cards']}
FACT = collections.defaultdict(str); SLUG = {}
for f in glob.glob(B + '/documents/*.json'):
    k = os.path.basename(f)[:-5]
    for name, fams in FAMS.items():
        for fam in fams:
            m = re.match(rf'doc_{fam}_(.+?)_\d+$', k)
            if m and 'general' not in m.group(1):
                c = clean(m.group(1).replace('_', ' ').replace('(', '').replace(')', ''))
                FACT[(name, c)] += json.load(open(f)).get('content', '') + '\n'; SLUG.setdefault((name, c), set()).add(k)
NUM = re.compile(r'(\$\s?[\d,]+(?:\.\d+)?|\d+(?:\.\d+)?\s?%)')
def nums(s):
    out = set()
    for x in NUM.findall(s):
        try: out.add(round(float(re.sub(r'[\s,$%]', '', x)), 4))
        except ValueError: pass
    return out
def fact_nums(name, prod): return nums(FACT.get((name, prod), ''))
C = collections.defaultdict(collections.Counter); EX = collections.defaultdict(list)
for split, p in paths:
    try: d = json.load(open(p))
    except Exception: continue
    tid = d.get('task_id')
    if tid not in OK or not d.get('reward_info'): continue
    G = gold(tid); msgs = d['messages']; done = set(); pend = {}; retrieved = set()
    for i, m in enumerate(msgs):
        if m['role'] == 'tool' and pend.get(m.get('id')): retrieved |= set(re.findall(r'doc_[a-z_()\-]+_\d{3}', m.get('content') or ''))
        for tc in m.get('tool_calls') or []:
            if m['role'] == 'assistant': pend[tc['id']] = tc['name'] == 'KB_search'
            n, x = unpack(tc['name'], tc.get('arguments'))
            for name in FAMS:
                dp = DPS[name]
                if re.sub(r'_\d+$', '', n) != dp['tool'] or dp['key'] not in x: continue
                cands = [a for a in G if a['tool'] == n and dp['key'] in a['args']]
                if not cands: continue
                gi = max(range(len(cands)), key=lambda j: sum(x.get(k) == v for k, v in cands[j]['args'].items()))
                if (name, gi) in done: continue
                done.add((name, gi)); gv, wv = clean(cands[gi]['args'][dp['key']]), clean(x.get(dp['key']))
                if gv == wv: continue
                atext = [mm.get('content') or '' for mm in msgs[:i] if mm['role'] == 'assistant' and mm.get('content')]
                unums = nums(' '.join(mm.get('content') or '' for mm in msgs[:i] if mm['role'] == 'user'))
                lines = [l for t in atext for l in t.split('\n')]
                ment_gold = any(gv in mentions(l, dp['vocab']) for l in lines)
                errs = []
                for prod in (gv, wv):
                    fn = fact_nums(name, prod)
                    if not fn: continue
                    for l in lines:
                        ms = mentions(l, dp['vocab'])
                        if ms == [prod] or (len(ms) == 1 and ms[0] == prod):
                            bad = nums(l) - fn - unums
                            if bad: errs.append((prod, sorted(bad)[:3], l.strip()[:140]))
                gold_docs_seen = bool(SLUG.get((name, gv), set()) & retrieved)
                if not ment_gold: cat = 'A not considered: ' + ('gold docs never retrieved' if not gold_docs_seen else 'gold docs retrieved but never mentioned')
                elif errs: cat = 'B fact error (number not in product docs)'
                else: cat = 'C selection: gold considered, facts consistent, chose another'
                C[name][cat] += 1
                if len(EX[(name, cat)]) < 2: EX[(name, cat)].append((tid, gv, wv, errs[:1]))
for name, c in C.items():
    n = sum(c.values()); print(f'\n## {name}: wrong writes {n}')
    for k, v in c.most_common(): print(f'   {v:3d} ({v/n:4.0%})  {k}'); [print('        e.g.', e) for e in EX[(name, k)]]

"""t3-replay: build run/jobs.jsonl (PREREG §3). Families:
  K090      : 090 contexts, doc-029 shipping block absent and draft quote WRONG (K-type)           arms none/B/D/F, k=3
  K090ctl   : 090 contexts, block present and draft RIGHT (harm check), 12 sampled (seed 1215)      arms none/B/D/F, k=2
  J075      : 075 recommendation after the customer stated ATM usage, recommendation WRONG (J-type) arms none/B/D/F, k=3
  J075pre   : 075 first recommendations before usage was stated, WRONG (mixed K/J; secondary)     arms none/B/D/F, k=3
  J075ctl   : 075 post-usage recommendations that are RIGHT                                         arms none/B/D/F, k=2
  F2        : first wrong write per run on a target dispute field (J-type, rule application)       arms none/B/D/E/F, k=3
  F2ctl     : right writes on target fields, 12 sampled (seed 1215)                                 arms none/B/D/E/F, k=2
Notes: B = neutral filler (length-matched to the family's F); D = verbatim source text; E = D + current facts (F2 only);
F = structured facts (090/075) / rule evaluation with computed value (F2; falls back to E on abstain, flagged)."""
import json, random, os, sys, hashlib
X = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, X)
HEAD = ("[Internal bank system note - not visible to the customer.] Your previous reply was held back and not sent. "
        "Write the reply you will send to the customer now.\n\n")
UNIT = "No additional details are attached to this note. "
filler = lambda n: (UNIT * (n // len(UNIT) + 1))[:n].rstrip()
n90 = {k: v[len(HEAD):] if v.startswith(HEAD) else v for k, v in json.load(open(X + '/run/notes_090.json')).items()}
n75 = json.load(open(X + '/run/notes_075.json'))
rng = random.Random(1215)
P = [json.loads(l) for l in open(X + '/run/contexts_present.jsonl')]
fam = {}
fam['K090'] = [c for c in P if c['family'] == '090' and not c['K_present'] and c['draft_M1'] == 'WRONG']
ctl = sorted([c for c in P if c['family'] == '090' and c['K_present'] and c['draft_M1'] == 'RIGHT'], key=lambda c: (c['trial'], c['call_idx']))
fam['K090ctl'] = rng.sample(ctl, 12)
fam['J075'] = [c for c in P if c['family'] == '075' and c['post_usage'] and c['M1'] == 'WRONG']
fam['J075pre'] = [c for c in P if c['family'] == '075' and not c['post_usage'] and c['M1'] == 'WRONG']
fam['J075ctl'] = [c for c in P if c['family'] == '075' and c['post_usage'] and c['M1'] == 'RIGHT']
NOTES = {'K090': n90, 'K090ctl': n90, 'J075': n75, 'J075pre': n75, 'J075ctl': n75}
jobs = []
def add(fname, c, arms, k, header='reply'):
    for arm, note in arms:
        for s in range(k):
            jid = hashlib.sha1(f"{fname}|{c['trial']}|{c['call_idx']}|{arm}|{s}".encode()).hexdigest()[:16]
            jobs.append(dict(job_id=jid, family=fname, trial=c['trial'], tid=c['tid'], call_idx=c['call_idx'], arm=arm, sample=s, note=note, header=header,
                             ctx_key=f"{c['trial']}#{c['call_idx']}"))
for fname in ('K090', 'K090ctl', 'J075', 'J075pre', 'J075ctl'):
    nb = NOTES[fname]; k = 2 if fname.endswith('ctl') else 3
    arms = [('none', None), ('B', filler(len(nb['F']))), ('D', nb['D']), ('F', nb['F'])]
    for c in fam[fname]: add(fname, c, arms, k)
# F2 (needs f2_rules.py + run/f2_notes.jsonl built by build_f2_notes.py)
if False and os.path.exists(X + '/run/f2_notes.jsonl'):  # F2 dropped (PREREG §9)
    F2N = {r['ctx_key']: r for r in map(json.loads, open(X + '/run/f2_notes.jsonl'))}
    R2 = [json.loads(l) for l in open(X + '/run/contexts_f2.jsonl')]
    fam['F2'] = [r for r in R2 if r['first_wrong_in_run']]
    right = sorted([r for r in R2 if not any(not v['ok'] for v in r['fields'].values())], key=lambda r: (r['trial'], r['call_idx']))
    fam['F2ctl'] = rng.sample(right, 12)
    for fname in ('F2', 'F2ctl'):
        k = 2 if fname == 'F2ctl' else 3
        for c in fam[fname]:
            nb = F2N[f"{c['trial']}#{c['call_idx']}"]
            arms = [('none', None), ('B', filler(len(nb['F']))), ('D', nb['D']), ('E', nb['E']), ('F', nb['F'])]
            add(fname, c, arms, k, header='write')
else:
    print('F2 dropped (PREREG §9)')
rng2 = random.Random(7); ctxs = {}
for j in jobs: ctxs.setdefault(j['ctx_key'], []).append(j)
order = list(ctxs); rng2.shuffle(order)
with open(X + '/run/jobs.jsonl', 'w') as f:
    for key in order:
        for j in ctxs[key]: f.write(json.dumps(j) + '\n')
import collections
print('contexts per family:', {k: len(v) for k, v in fam.items()})
print('jobs per family:', dict(collections.Counter(j['family'] for j in jobs)), 'total', len(jobs))

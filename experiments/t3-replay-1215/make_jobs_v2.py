"""t3-replay v2 jobs (PREREG_v2.md; v2b after REVIEW_v2: uniform conclusion-style F, held-back action named in the write header for all arms,
job_id = old id when (header, note) unchanged else includes a hash of header+note). Families / k:
  K090 (19 ctx, k=3)  K020 (9 ctx, k=4)  J086 (11 ctx, k=4)  J061 (5 ctx, k=6)  J054 (3 ctx, k=6); arms none/B/D/F.
B = neutral filler length-matched to the context's F. Jobs grouped by context; context order shuffled (Random(7))."""
import json, random, os, hashlib
X = os.path.dirname(os.path.abspath(__file__))
HEAD = ("[Internal bank system note - not visible to the customer.] Your previous reply was held back and not sent. "
        "Write the reply you will send to the customer now.\n\n")
UNIT = "No additional details are attached to this note. "
filler = lambda n: (UNIT * (n // len(UNIT) + 1))[:n].rstrip()
n90 = {k: v[len(HEAD):] if v.startswith(HEAD) else v for k, v in json.load(open(X + '/run/notes_090b.json')).items()}
P = [json.loads(l) for l in open(X + '/run/contexts_present.jsonl')]
ctxs = [dict(family='K090', trial=c['trial'], tid=c['tid'], call_idx=c['call_idx'], header='reply', D=n90['D'], F=n90['F'])
        for c in P if c['family'] == '090' and not c['K_present'] and c['draft_M1'] == 'WRONG']
ctxs += [json.loads(l) for l in open(X + '/run/contexts_v2b.jsonl')]
K = {'K090': 3, 'K020': 4, 'J086': 4, 'J061': 6, 'J054': 6}
groups = []
import sys; sys.path.insert(0, X)
HW = open(X + '/replay.py').read().split('HEADER_WRITE = (', 1)[1].split(')', 1)[0]
HW = ''.join(eval('[' + HW.replace('\n', ' ') + ']'))
OLD = {}
for l in open(X + '/run/jobs_v2.jsonl'):
    j = json.loads(l); OLD[(j['family'], j['trial'], j['call_idx'], j['arm'], j['sample'])] = (None, j['note'])
for c in ctxs:
    arms = [('none', None), ('B', filler(len(c['F']))), ('D', c['D']), ('F', c['F'])]
    g = []
    for arm, note in arms:
        for s in range(K[c['family']]):
            ht = None
            if c['header'] == 'write' and arm != 'none':
                ht = HW.rstrip() + f" (Held-back action: {c['pending']}.)"
            key = (c['family'], c['trial'], c['call_idx'], arm, s)
            jid = hashlib.sha1(f"v2|{c['family']}|{c['trial']}|{c['call_idx']}|{arm}|{s}".encode()).hexdigest()[:16]
            if OLD.get(key) != (ht, note):
                jid = hashlib.sha1(f"v2b|{c['family']}|{c['trial']}|{c['call_idx']}|{arm}|{s}|{hashlib.sha1(((ht or '') + '|' + (note or '')).encode()).hexdigest()}".encode()).hexdigest()[:16]
            g.append(dict(job_id=jid, header_text=ht, family=c['family'], trial=c['trial'], tid=c['tid'], call_idx=c['call_idx'], arm=arm, sample=s,
                          note=note, header=c['header'], ctx_key=f"{c['trial']}#{c['call_idx']}"))
    groups.append(g)
random.Random(7).shuffle(groups)
jobs = [j for g in groups for j in g]
assert len({j['job_id'] for j in jobs}) == len(jobs)
open(X + '/run/jobs_v2b.jsonl', 'w').write(''.join(json.dumps(j, ensure_ascii=False) + '\n' for j in jobs))
import collections
print('contexts', collections.Counter(c['family'] for c in ctxs), 'jobs', collections.Counter(j['family'] for j in jobs), len(jobs))
print('reused job_ids', sum(1 for j in jobs if (j['family'], j['trial'], j['call_idx'], j['arm'], j['sample']) in OLD and OLD[(j['family'], j['trial'], j['call_idx'], j['arm'], j['sample'])] == (j['header_text'], j['note'])))

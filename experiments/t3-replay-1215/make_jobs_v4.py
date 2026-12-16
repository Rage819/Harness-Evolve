"""t3-replay v4 jobs (PREREG_v4.md): value-type J family J086 (11 contexts, tasks 085/086), k=8, arms:
  B filler length-matched to R ; F = v2b conclusion note (unchanged) ; Rd = F + the same content as a declarative line (REVIEW_v4 #2) ;
  R = F + one imperative line naming the action.
No gate (the error is an argument value, not the choice of tool). Header = HEADER_WRITE + held-back action (as v2b/v3)."""
import json, random, os, hashlib, collections
X = os.path.dirname(os.path.abspath(__file__))
UNIT = "No additional details are attached to this note. "
filler = lambda n: (UNIT * (n // len(UNIT) + 1))[:n].rstrip()
HW = open(X + '/replay.py').read().split('HEADER_WRITE = (', 1)[1].split(')', 1)[0]
HW = ''.join(eval('[' + HW.replace('\n', ' ') + ']'))
DIRECT = "- Therefore file the dispute with customer_max_liability_amount set to one of these tier amounts (50 or 500)."
STATE = "- Conclusion for the dispute form: the correct customer_max_liability_amount is one of these tier amounts (50 or 500)."   # REVIEW_v4 #2: same content, declarative
K = 8
ctxs = [c for c in map(json.loads, open(X + '/run/contexts_v2b.jsonl')) if c['family'] == 'J086']
groups = []
for c in ctxs:
    R = c['F'].rstrip() + '\n' + DIRECT
    ht = HW.rstrip() + f" (Held-back action: {c['pending']}.)"
    g = []
    for arm, note in (('B', filler(len(R))), ('F', c['F']), ('Rd', c['F'].rstrip() + '\n' + STATE), ('R', R)):
        for s in range(K):
            jid = hashlib.sha1(f"v4|{c['family']}|{c['trial']}|{c['call_idx']}|{arm}|{s}|{hashlib.sha1((ht + '|' + note).encode()).hexdigest()}".encode()).hexdigest()[:16]
            g.append(dict(job_id=jid, header_text=ht, family=c['family'], trial=c['trial'], tid=c['tid'], call_idx=c['call_idx'], arm=arm, sample=s,
                          note=note, gate=None, header='write', ctx_key=f"{c['trial']}#{c['call_idx']}"))
    groups.append(g)
random.Random(9).shuffle(groups)
jobs = [j for g in groups for j in g]
assert len({j['job_id'] for j in jobs}) == len(jobs)
open(X + '/run/jobs_v4.jsonl', 'w').write(''.join(json.dumps(j, ensure_ascii=False) + '\n' for j in jobs))
print('contexts', len(ctxs), 'jobs', collections.Counter(j['arm'] for j in jobs), len(jobs))

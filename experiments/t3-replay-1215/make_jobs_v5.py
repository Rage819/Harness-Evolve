"""t3-replay v5 jobs (PREREG_v5.md): do AUTOMATICALLY written lessons help, on the same task and on a paired other task?
Contexts = v2b contexts of K020 (9; tasks 020/027), J086 (11; 085/086), J061 (5), J054 (3). k = 6. Arms:
  B     neutral filler, length-matched to Hand
  BA    neutral filler, length-matched to the AutoX lesson of that sample (REVIEW_v5 #5; primary control for the Auto arms)
  Hand  best hand-written note: K020 = D (verbatim clause, v2b); J061/J054 = v3 R; J086 = v4 R (fixed in advance)
  AutoS lesson written by lessons_v5.py from the SAME task's runs of the OTHER pool (the context's own run is never seen)
  AutoX lesson written from the PAIRED task's runs of the other pool (pairs 020<->027, 085<->086, 054<->061)
  2 lessons per (task, pool) (halves a/b, k = 2 runs each): samples 0-2 get half a, 3-5 half b. k = 6 -> 840 jobs.
Header: K020 = reply header (v2b); J = write header + held-back action (v2b/v3/v4)."""
import json, random, os, hashlib, collections
X = os.path.dirname(os.path.abspath(__file__))
UNIT = "No additional details are attached to this note. "
filler = lambda n: (UNIT * (n // len(UNIT) + 1))[:n].rstrip()
HW = open(X + '/replay.py').read().split('HEADER_WRITE = (', 1)[1].split(')', 1)[0]; HW = ''.join(eval('[' + HW.replace('\n', ' ') + ']'))
HR = open(X + '/replay.py').read().split('HEADER = (', 1)[1].split(')', 1)[0]; HR = ''.join(eval('[' + HR.replace('\n', ' ') + ']'))
L = json.load(open(X + '/run/lessons_v5.json'))
PAIR = {'task_020': 'task_027', 'task_027': 'task_020', 'task_085': 'task_086', 'task_086': 'task_085', 'task_054': 'task_061', 'task_061': 'task_054'}
DIRECT = {'J061': "- Therefore open the savings account first, then close the checking account.",
          'J054': "- Therefore process the credit limit increase first, then order the replacement and file the dispute.",
          'J086': "- Therefore file the dispute with customer_max_liability_amount set to one of these tier amounts (50 or 500)."}
K = 6
ctxs = [c for c in map(json.loads, open(X + '/run/contexts_v2b.jsonl')) if c['family'] in ('K020', 'J086', 'J061', 'J054')]
groups = []
for c in ctxs:
    pool = 'E1v2-h0-diag' if 'E1v2-h0-diag' in c['trial'] else 'orion-consist-E1v2h0'
    other = 'orion-consist-E1v2h0' if pool == 'E1v2-h0-diag' else 'E1v2-h0-diag'
    hand = c['D'] if c['family'] == 'K020' else c['F'].rstrip() + '\n' + DIRECT[c['family']]
    LS = {h: L[f"{c['tid']}|{other}|{h}"]['lesson'] for h in 'ab'}; LX = {h: L[f"{PAIR[c['tid']]}|{other}|{h}"]['lesson'] for h in 'ab'}
    ht = None if c['header'] == 'reply' else HW.rstrip() + f" (Held-back action: {c['pending']}.)"
    g = []
    for arm in ('B', 'BA', 'Hand', 'AutoS', 'AutoX'):
        for s in range(K):
            h_ = 'a' if s < K // 2 else 'b'   # samples 0-2 use lesson half a, 3-5 half b (REVIEW_v5 #3)
            note = {'B': filler(len(hand)), 'BA': filler(len(LX[h_])), 'Hand': hand, 'AutoS': LS[h_], 'AutoX': LX[h_]}[arm]
            h = ht or HR
            jid = hashlib.sha1(f"v5|{c['family']}|{c['trial']}|{c['call_idx']}|{arm}|{s}|{hashlib.sha1((h + '|' + note).encode()).hexdigest()}".encode()).hexdigest()[:16]
            g.append(dict(job_id=jid, header_text=h, family=c['family'], trial=c['trial'], tid=c['tid'], call_idx=c['call_idx'], arm=arm, sample=s,
                          note=note, gate=None, header=c['header'], pool=pool, lesson_half=h_, ctx_key=f"{c['trial']}#{c['call_idx']}"))
    groups.append(g)
random.Random(10).shuffle(groups)
jobs = [j for g in groups for j in g]
assert len({j['job_id'] for j in jobs}) == len(jobs)
open(X + '/run/jobs_v5.jsonl', 'w').write(''.join(json.dumps(j, ensure_ascii=False) + '\n' for j in jobs))
print('contexts', collections.Counter(c['family'] for c in ctxs), 'jobs', len(jobs), collections.Counter(j['arm'] for j in jobs))

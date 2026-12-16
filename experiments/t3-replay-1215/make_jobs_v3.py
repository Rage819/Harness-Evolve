"""t3-replay v3 jobs (PREREG_v3.md): order-conflict J families only (J061 5 ctx, J054 3 ctx), k=8, arms:
  B  neutral filler, length-matched to R
  F  v2b conclusion note (unchanged text)
  R  F + one imperative line naming the order ("Therefore do X first, then Y")
  G  same note as R + action gate: the first attempt of a wrong-order write is blocked with GATE_MSG and the episode continues
Header for all arms = HEADER_WRITE + held-back action (as v2b). Contexts identical to v2b (run/contexts_v2b.jsonl)."""
import json, random, os, hashlib, collections
X = os.path.dirname(os.path.abspath(__file__))
UNIT = "No additional details are attached to this note. "
filler = lambda n: (UNIT * (n // len(UNIT) + 1))[:n].rstrip()
HW = open(X + '/replay.py').read().split('HEADER_WRITE = (', 1)[1].split(')', 1)[0]
HW = ''.join(eval('[' + HW.replace('\n', ' ') + ']'))
DIRECT = {'J061': "- Therefore open the savings account first, then close the checking account.",
          'J054': "- Therefore process the credit limit increase first, then order the replacement and file the dispute."}
GATE = {'J061': dict(names=['close_bank_account'], msg=(
            "Error: action blocked by the bank system. Closing this checking account now would leave the customer without a checking account "
            "held for at least 14 days, so the savings account they asked for could not be opened. Open the savings account first, then close the checking account.")),
        'J054': dict(names=['order_replacement_credit_card', 'file_credit_card_transaction_dispute'], msg=(
            "Error: action blocked by the bank system. A pending dispute or a pending replacement card order blocks the credit limit increase the customer "
            "also asked for. Process the credit limit increase first, then order the replacement and file the dispute."))}
K = 8
ctxs = [c for c in map(json.loads, open(X + '/run/contexts_v2b.jsonl')) if c['family'] in DIRECT]
groups = []
for c in ctxs:
    R = c['F'].rstrip() + '\n' + DIRECT[c['family']]
    ht = HW.rstrip() + f" (Held-back action: {c['pending']}.)"
    arms = [('B', filler(len(R)), None), ('F', c['F'], None), ('R', R, None), ('G', R, GATE[c['family']])]
    g = []
    for arm, note, gate in arms:
        for s in range(K):
            jid = hashlib.sha1(f"v3|{c['family']}|{c['trial']}|{c['call_idx']}|{arm}|{s}|{hashlib.sha1((ht + '|' + note + '|' + json.dumps(gate)).encode()).hexdigest()}".encode()).hexdigest()[:16]
            g.append(dict(job_id=jid, header_text=ht, family=c['family'], trial=c['trial'], tid=c['tid'], call_idx=c['call_idx'], arm=arm, sample=s,
                          note=note, gate=gate, header='write', ctx_key=f"{c['trial']}#{c['call_idx']}"))
    groups.append(g)
random.Random(8).shuffle(groups)
jobs = [j for g in groups for j in g]
assert len({j['job_id'] for j in jobs}) == len(jobs)
open(X + '/run/jobs_v3.jsonl', 'w').write(''.join(json.dumps(j, ensure_ascii=False) + '\n' for j in jobs))
print('contexts', collections.Counter(c['family'] for c in ctxs), 'jobs', collections.Counter((j['family'], j['arm']) for j in jobs), len(jobs))

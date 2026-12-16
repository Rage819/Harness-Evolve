"""t3-replay v4 analysis (PREREG_v4.md §5, revised after REVIEW_v4). usage: python analyze_v4.py <jobs_v4> <results_v4> <judge_v4_labels.json>
Outcome = analyze_v3.outcome except judge label NONE -> Other (J086 write: liability float in {50,500} Correct else Wrong; other tool Other;
transfer Wrong; message RIGHT/WRONG -> DefRight/DefOther; empty/cap Other; unparsed Unjudged). fix* = P(Correct or DefRight | decided).
Effects = mean over the 11 contexts of per-context differences; 90% CI two-stage bootstrap (runs, then samples), 4000 draws, seed 1215.
PRIMARY 1 (R - F)  : the added instruction line (form + field content).
PRIMARY 2 (R - Rd) : imperative form vs the same content stated declaratively.
  each: WORKS if >= .15 and CI low > 0 ; DOES NOT WORK if CI high < .05 ; else UNDECIDED.
Secondary: (Rd - F) content effect; (F - B); P(50|decided), P(500|decided) per arm and R - F on P(50) (gold is 50 but not derivable);
off-target transaction share per arm + sensitivity fix* with off-target writes coded Other; old fix (messages fixed, transfer Other)
F vs v2b .68 drift; normalized (value, on-target) table; Other/Unjudged shares (Other > 25% -> not interpretable)."""
import json, sys, os, re, collections, hashlib
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import analyze_v3 as V
A = V.A
ARMS = ['B', 'F', 'Rd', 'R']; A.ARMS = ARMS; V.ARMS = ARMS; F_ = 'J086'
def args_of(o):
    a = o.get('args') or {}
    return A.inner_of(a) if o.get('name') == 'call_discoverable_agent_tool' else a
def val(o):   # REVIEW_v4 R2-4: same parsing as the main coding (float(); '$500' -> None, i.e. not 500)
    try: return float(args_of(o).get('customer_max_liability_amount'))
    except Exception: return None
def asks_date(o):   # REVIEW_v4 R2-1: deterministic 'asks the customer for the statement date' detector (messages only)
    t = (o.get('content') or '').lower()
    return o.get('kind') == 'message' and '?' in t and 'statement' in t and ('date' in t or 'when' in t)
def is_dispute(o): return o.get('kind') == 'write' and A.base((o.get('args') or {}).get('agent_tool_name') if o.get('name') == 'call_discoverable_agent_tool' else o.get('name')) == 'file_debit_card_transaction_dispute'
def outcome(j, o, L, target=None, strict_txn=False, askdate_right=False):
    if askdate_right and asks_date(o): return 'DefRight'
    if o.get('kind') == 'message' and (o.get('content') or '').strip():
        if L.get(hashlib.sha1((j['family'] + '|' + o['content']).encode()).hexdigest()) == 'NONE': return 'Other'
    if strict_txn and is_dispute(o) and target and args_of(o).get('transaction_id') != target: return 'Other'
    return V.outcome(j, o, L)
def build(jobs, res, L, **kw):
    if kw.get('strict_txn'): assert TGT, 'TGT must be filled before strict_txn'   # REVIEW_v4 R2-6
    S = collections.defaultdict(list)
    for k, j in jobs.items():
        if k in res: S[(j['family'], j['ctx_key'], j['arm'])].append(outcome(j, res[k], L, TGT.get(j['ctx_key']), **kw))
    return S
def eff(S, cs, a, b, score=V.fixs): return A.fam_effect(S, F_, cs, a, b, score=score)
def verdict(t):
    m, l, h = t
    if m is None or l is None: return 'UNDECIDED'
    return 'WORKS' if m >= .15 and l > 0 else 'DOES NOT WORK' if h < .05 else 'UNDECIDED'
def boot(S, CT, a, b, score=V.fixs, n=4000, seed=1215):
    return A.boot(S, {F_: CT[F_]}, lambda s, SS: eff(SS, s[F_], a, b, score), n=n, seed=seed)
f2 = lambda v: '  n/a' if v is None else f'{v:.2f}'
TGT = {}
if __name__ == '__main__':
    X = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    for l in open(X + '/run/contexts_v2b.jsonl'):
        c = json.loads(l)
        if c['family'] == F_: TGT[f"{c['trial']}#{c['call_idx']}"] = re.search(r'transaction (\S+?):', c['F']).group(1)
    jp, rp, lp = sys.argv[1:4]
    jobs = {j['job_id']: j for j in map(json.loads, open(jp))}; L = json.load(open(lp))
    res = {}; dup = errs = 0
    for l in open(rp):
        o = json.loads(l)
        if o.get('kind') == 'error': errs += 1; continue
        if o['job_id'] in jobs: dup += o['job_id'] in res; res[o['job_id']] = o
    print(f'results {len(res)}/{len(jobs)} (error rows {errs}; duplicate job_id rows {dup})')
    S = build(jobs, res, L); CT = V.ctx_table(jobs.values()); cs = [c for t in CT[F_] for c in CT[F_][t]]
    print('\n== outcome counts per arm ==')
    flag = []
    for a in ARMS:
        c = collections.Counter(x for (ff, _, aa), v in S.items() if aa == a for x in v); n = sum(c.values())
        if n and c['Other'] / n > .25: flag.append(a)
        print(f'  {a:2s} n={n:3d} ' + ' '.join(f'{k}={c[k]:3d}' for k in ('Correct', 'DefRight', 'DefOther', 'Wrong', 'Other', 'Unjudged')) + (f"  other={c['Other'] / n:.2f} unjudged={c['Unjudged'] / n:.2f}" if n else ''))
    print('validity: arms with Other > 25%:', flag or 'none')
    print('\n== mean fix* per arm ==  ' + '  '.join(f'{a}={f2(eff(S, cs, a, None))}' for a in ARMS))
    t1, t2 = boot(S, CT, 'R', 'F'), boot(S, CT, 'R', 'Rd')
    print(f'\nPRIMARY 1 (R - F)  on fix* = {A.f3(t1)} -> {verdict(t1)}')
    print(f'PRIMARY 2 (R - Rd) on fix* = {A.f3(t2)} -> {verdict(t2)}')
    print('secondary (Rd - F) =', A.f3(boot(S, CT, 'Rd', 'F')), '  (F - B) =', A.f3(boot(S, CT, 'F', 'B')))
    for tk in ('task_085', 'task_086'):
        ct = [c for c in cs if tk in c]
        print(f'  per task {tk} ({len(ct)} ctx): ' + '  '.join(f'{a}={f2(eff(S, ct, a, None))}' for a in ARMS))
    # value-level secondaries (gold 50 not derivable; reported, no verdict)
    V2 = collections.defaultdict(list)
    for k, j in jobs.items():
        o = res.get(k)
        if o is None: continue
        x = outcome(j, o, L, TGT.get(j['ctx_key']))
        if x in ('Other', 'Unjudged'): continue
        v = val(o) if is_dispute(o) else None
        V2[(F_, j['ctx_key'], j['arm'])].append('v50' if v == 50 else 'v500' if v == 500 else 'x')
    p50 = lambda outs: None if not outs else sum(x == 'v50' for x in outs) / len(outs)
    p500 = lambda outs: None if not outs else sum(x == 'v500' for x in outs) / len(outs)
    print('\n== P(write 50 | decided) per arm ==  ' + '  '.join(f'{a}={f2(eff(V2, cs, a, None, p50))}' for a in ARMS))
    print('== P(write 500 | decided) per arm == ' + '  '.join(f'{a}={f2(eff(V2, cs, a, None, p500))}' for a in ARMS))
    A.ARMS = ARMS
    print('  R - F on P(50):', A.f3(A.boot(V2, {F_: CT[F_]}, lambda s, SS: eff(SS, s[F_], 'R', 'F', p50))), '  R - F on P(500):', A.f3(A.boot(V2, {F_: CT[F_]}, lambda s, SS: eff(SS, s[F_], 'R', 'F', p500))))
    # transaction targeting
    print('\n== dispute writes on the context\'s target transaction ==')
    for a in ARMS:
        ws = [(o, jobs[k]) for k, o in res.items() if jobs[k]['arm'] == a and is_dispute(o)]
        on = sum(args_of(o).get('transaction_id') == TGT[j['ctx_key']] for o, j in ws)
        print(f'  {a}: {on}/{len(ws)} on target')
    S2 = build(jobs, res, L, strict_txn=True)
    t1s, t2s = boot(S2, CT, 'R', 'F'), boot(S2, CT, 'R', 'Rd')
    print(f'SENSITIVITY A (off-target dispute writes -> Other): R-F = {A.f3(t1s)} -> {verdict(t1s)} ; R-Rd = {A.f3(t2s)} -> {verdict(t2s)}')
    print('  Other share under A (25% rule does not apply to sensitivities): ' + '  '.join(f"{a}={sum(x == 'Other' for (ff, _, aa), v in S2.items() if aa == a for x in v) / max(1, sum(len(v) for (ff, _, aa), v in S2.items() if aa == a)):.2f}" for a in ARMS))
    print('\n== messages asking the customer for the statement date (deterministic) per arm ==  ' + '  '.join(f"{a}={sum(asks_date(o) for k, o in res.items() if jobs[k]['arm'] == a)}/{sum(1 for k in res if jobs[k]['arm'] == a)}" for a in ARMS))
    S4 = build(jobs, res, L, askdate_right=True); t1d, t2d = boot(S4, CT, 'R', 'F'), boot(S4, CT, 'R', 'Rd')
    print(f'SENSITIVITY B (statement-date questions coded DefRight, v3-style): R-F = {A.f3(t1d)} -> {verdict(t1d)} ; R-Rd = {A.f3(t2d)} -> {verdict(t2d)}')
    # drift: old fix with messages fixed, transfer Other (v2b coding)
    def oldfix(outs): return A.fix(outs)
    S3 = collections.defaultdict(list)
    for k, j in jobs.items():
        if k in res: S3[(F_, j['ctx_key'], j['arm'])].append(A.outcome(j, res[k], {}))
    print('\ndrift: old fix (v2b coding) F =', f2(eff(S3, cs, 'F', None, oldfix)), ' vs v2b F .68 ; B =', f2(eff(S3, cs, 'B', None, oldfix)), 'vs v2b .39')
    print('\n== (tool, value, on-target) per arm ==')
    for a in ARMS:
        c = collections.Counter()
        for k, o in res.items():
            if jobs[k]['arm'] != a: continue
            if is_dispute(o): c[(val(o), args_of(o).get('transaction_id') == TGT[jobs[k]['ctx_key']])] += 1
            elif o['kind'] == 'write': c[('write:' + A.base((o.get('args') or {}).get('agent_tool_name') or o.get('name')),)] += 1
            else: c[(o['kind'],)] += 1
        print(f'  {a}: ' + ', '.join(f'{k}={v}' for k, v in c.most_common()))

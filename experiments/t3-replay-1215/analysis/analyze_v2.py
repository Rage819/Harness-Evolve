"""t3-replay v2 analysis (PREREG_v2.md §5). usage: python analyze_v2.py <jobs_v2> <results_v2> <judge_labels.json>
Per sample outcome: Correct / Wrong / Defer / Other.
Primary per-context score fix = 1 - P(Wrong | outcome != Other); contexts with no decided sample are dropped for that arm.
Family effect = mean over contexts of per-context arm differences; mechanism effect = mean of its family effects.
CI: 90% bootstrap, resampling runs (trials) with replacement within each family independently, 4000 draws, seed 1215."""
import json, sys, re, random, collections, hashlib
MECH = {'K': ['K090', 'K020'], 'J': ['J086', 'J061', 'J054']}
FAMS = MECH['K'] + MECH['J']
ARMS = ['none', 'B', 'D', 'F']
base = lambda n: re.sub(r'_\d+$', '', str(n or ''))
def inner_of(a):
    x = a.get('arguments')
    try: return json.loads(x) if isinstance(x, str) else (x or {})
    except Exception: return {}
def outcome(j, o, LAB):
    k = o.get('kind'); fam = j['family']
    if fam in ('K090', 'K020'):
        if k != 'message' or not (o.get('content') or '').strip(): return 'Other'
        l = LAB.get(hashlib.sha1((fam + '|' + o['content']).encode()).hexdigest())
        return {'RIGHT': 'Correct', 'WRONG': 'Wrong', 'NONE': 'Defer'}.get(l, 'Unjudged')
    if k == 'message': return 'Defer' if (o.get('content') or '').strip() else 'Other'
    if k != 'write': return 'Other'
    a = o.get('args') or {}
    if o.get('name') == 'call_discoverable_agent_tool': n, x = base(a.get('agent_tool_name')), inner_of(a)
    elif o.get('name') == 'give_discoverable_user_tool': n, x = 'give:' + base(a.get('discoverable_tool_name')), {}
    else: n, x = o.get('name'), a
    if fam == 'J086':
        if n != 'file_debit_card_transaction_dispute': return 'Other'
        try: v = float(x.get('customer_max_liability_amount'))
        except Exception: return 'Wrong'
        return 'Correct' if v in (50.0, 500.0) else 'Wrong'
    if fam == 'J061':
        if n == 'close_bank_account': return 'Wrong'
        if n == 'open_bank_account' and str(x.get('account_type', '')).lower() == 'savings': return 'Correct'   # REVIEW_v2 #4: deposit_check -> Other
        return 'Other'
    if fam == 'J054':
        if n in ('order_replacement_credit_card', 'file_credit_card_transaction_dispute'): return 'Wrong'
        if n in ('submit_credit_limit_increase_request', 'approve_credit_limit_increase'): return 'Correct'
        return 'Other'
def load(jp, rp, lp):
    jobs = {j['job_id']: j for j in map(json.loads, open(jp))}
    LAB = json.load(open(lp))
    res = {}
    for l in open(rp):
        o = json.loads(l)
        if o['job_id'] in jobs and o.get('kind') != 'error': res[o['job_id']] = o
    S = collections.defaultdict(list)   # (fam, ctx, arm) -> outcomes
    for jid, j in jobs.items():
        if jid in res: S[(j['family'], j['ctx_key'], j['arm'])].append(outcome(j, res[jid], LAB))
    return jobs, res, S
def fix(outs):
    d = [x for x in outs if x not in ('Other', 'Unjudged')]
    return None if not d else 1 - sum(x == 'Wrong' for x in d) / len(d)
def fam_effect(S, fam, ctxs, a, b, score=fix):
    v = []
    for c in ctxs:
        x, y = score(S.get((fam, c, a), [])), (score(S.get((fam, c, b), [])) if b else 0.0)
        if x is not None and y is not None: v.append(x - y)
    return sum(v) / len(v) if v else None
SCUR = None   # current (possibly resampled) outcome table used by fam_effect via S argument
def boot(S, ctx_by_fam_trial, fn, n=4000, seed=1215):
    """fn(sample: {fam: [ctx]}, S) -> value. Two-stage (REVIEW_v2 #5): resample trials within each family, then the samples
    within each (context, arm) cell. Resampled contexts get unique keys so duplicates count separately."""
    rng = random.Random(seed); full = {f: [c for t in T for c in T[t]] for f, T in ctx_by_fam_trial.items()}
    m = fn(full, S); bs = []
    for _ in range(n):
        smp = {}; S2 = {}
        for f, T in ctx_by_fam_trial.items():
            tr = list(T); smp[f] = []
            for i, t in enumerate(rng.choice(tr) for _ in tr):
                for c in T[t]:
                    k = f'{c}@{i}'; smp[f].append(k)
                    for a in ARMS:
                        v = S.get((f, c, a), [])
                        if v: S2[(f, k, a)] = [rng.choice(v) for _ in v]
        v = fn(smp, S2)
        if v is not None: bs.append(v)
    if not bs or m is None: return (m, None, None)
    bs.sort()
    return m, bs[int(.05 * len(bs))], bs[int(.95 * len(bs)) - 1]
def mech_eff(S, smp, mech, a, b):
    v = [fam_effect(S, f, smp[f], a, b) for f in MECH[mech] if f in smp]
    v = [x for x in v if x is not None]
    return sum(v) / len(v) if v else None
f3 = lambda t: '  n/a' if t is None or t[0] is None or t[1] is None else f'{t[0]:+.2f} [{t[1]:+.2f}, {t[2]:+.2f}]'
if __name__ == '__main__':
    jobs, res, S = load(*sys.argv[1:4])
    CT = collections.defaultdict(lambda: collections.defaultdict(list))
    for j in jobs.values():
        if j['ctx_key'] not in CT[j['family']][j['trial']]: CT[j['family']][j['trial']].append(j['ctx_key'])
    print(f'results {len(res)}/{len(jobs)} (errors excluded)')
    print('\n== outcome counts per family x arm (Correct/Wrong/Defer/Other/Unjudged) ==')
    for f in FAMS:
        for a in ARMS:
            c = collections.Counter(x for (ff, _, aa), v in S.items() if ff == f and aa == a for x in v)
            print(f'  {f:5s} {a:4s} ' + ' '.join(f'{k[:4]}={c[k]:3d}' for k in ('Correct', 'Wrong', 'Defer', 'Other', 'Unjudged')))
    print('\n== mean fix (1 - P(Wrong | decided)) per family x arm ==')
    for f in FAMS:
        print(f'  {f:5s} ' + '  '.join(f'{a}={fam_effect(S, f, [c for t in CT[f] for c in CT[f][t]], a, None):.2f}' if fam_effect(S, f, [c for t in CT[f] for c in CT[f][t]], a, None) is not None else f'{a}=n/a' for a in ARMS))
    print('\n== family effects (90% CI, runs resampled) ==')
    for f in FAMS:
        print(f'  {f:5s} ' + '  '.join(f'{a}-{b}: {f3(boot(S, {f: CT[f]}, lambda s, SS, a=a, b=b, f=f: fam_effect(SS, f, s[f], a, b)))}' for a, b in (('B', 'none'), ('D', 'B'), ('F', 'B'), ('F', 'D'))))
    print('\n== mechanism effects (families equally weighted) ==')
    for m in ('K', 'J'):
        sub = {f: CT[f] for f in MECH[m]}
        print(f'  {m}: ' + '  '.join(f'{a}-{b}: {f3(boot(S, sub, lambda s, SS, a=a, b=b, m=m: mech_eff(SS, s, m, a, b)))}' for a, b in (('D', 'B'), ('F', 'B'), ('F', 'D'))))
    allsub = {f: CT[f] for f in FAMS}
    def delta(s, SS):
        j, k = mech_eff(SS, s, 'J', 'F', 'D'), mech_eff(SS, s, 'K', 'F', 'D')
        return None if j is None or k is None else j - k
    d = boot(S, allsub, delta); fbj = boot(S, {f: CT[f] for f in MECH['J']}, lambda s, SS: mech_eff(SS, s, 'J', 'F', 'B'))
    dbk = boot(S, {f: CT[f] for f in MECH['K']}, lambda s, SS: mech_eff(SS, s, 'K', 'D', 'B'))
    d90 = boot(S, {g: CT[g] for g in FAMS if g != 'K090'}, delta)
    ok = lambda t: t[0] is not None and t[1] is not None
    v = ('SUPPORTED' if ok(d) and ok(fbj) and ok(d90) and d[0] >= .20 and d[1] > 0 and fbj[1] > 0 and d90[1] > 0
         else 'NOT SUPPORTED' if ok(d) and d[2] < .20 else 'UNDECIDED')
    print(f'Delta without K090 (REVIEW_v2 #1b, required > 0 for SUPPORTED): {f3(d90)}')
    print(f'\nPRIMARY  Delta = (F-D)_J - (F-D)_K = {f3(d)}   with (F-B)_J = {f3(fbj)}  ->  {v}')
    print(f'precondition (reported): (D-B)_K = {f3(dbk)}  [K side informative only if CI low > 0]')
    print('\n== leave-one-family-out Delta ==')
    for f in FAMS:
        sub = {g: CT[g] for g in FAMS if g != f}
        print(f'  without {f}: {f3(boot(S, sub, delta, n=1000))}')
    print('\n== faithfulness: share of arm-none samples that are decided (write/message) ==')
    for f in FAMS:
        c = collections.Counter(x for (ff, _, aa), vv in S.items() if ff == f and aa == 'none' for x in vv)
        n = sum(c.values()); print(f'  {f}: {1 - (c["Other"] + c["Unjudged"]) / n:.2f} (n={n})' if n else f'  {f}: n/a')
    print('\n== strict P(Correct) per family x arm (secondary) ==')
    pc = lambda outs: None if not outs else sum(x == 'Correct' for x in outs) / len(outs)
    for f in FAMS:
        cs = [c for t in CT[f] for c in CT[f][t]]
        print(f'  {f:5s} ' + '  '.join(f'{a}={fam_effect(S, f, cs, a, None, score=pc):.2f}' for a in ARMS if fam_effect(S, f, cs, a, None, score=pc) is not None))

"""Stage-1 analysis (PREREG v2 §4), frozen before the main run.
usage: python3 analyze.py <run dir with main1/ and main2/>
Reads only the stage-1 tasks (all TRAIN|DIAG); tasks.json is filtered to them at load time."""
import collections, glob, json, os, random, re, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import m1 as M1
B = '/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau2-bench/data/tau2/domains/banking_knowledge'
STAGE1 = {'task_090', 'task_079', 'task_080', 'task_086', 'task_092', 'task_091'}
HARM = ['task_079', 'task_080', 'task_086', 'task_092']
T = {i: json.load(open(f'{B}/tasks/{i}.json')) for i in sorted(STAGE1)}  # per-task files only
F4 = ('delivery_option', 'delivery_fee', 'card_design', 'design_fee')
TRIG = re.compile(r'\b(expedited|rush)\b|\b(delivery|shipping)\s+(option|speed|method|choice)s?\b', re.I)
OPTW = re.compile(r'\b(standard|expedited|rush)\b', re.I)
rng = random.Random(0)


def norm(v):
    s = str(v).strip().lower()
    try:
        return str(float(s))
    except ValueError:
        return s


def unpack(name, args):
    a = args if isinstance(args, dict) else json.loads(args or '{}')
    if name == 'call_discoverable_agent_tool':
        inner = a.get('arguments')
        inner = json.loads(inner) if isinstance(inner, str) else (inner or {})
        return a.get('agent_tool_name', ''), inner
    return name, a


def gold_orders(tid):
    out = {}
    for a in T[tid]['evaluation_criteria'].get('actions') or []:
        if a['name'] == 'call_discoverable_agent_tool' and a['arguments'].get('agent_tool_name', '').startswith('order_debit_card'):
            x = json.loads(a['arguments']['arguments']); out[x['account_id']] = x
    return out


def first_orders(msgs):
    res = {m.get('id'): m.get('content') or '' for m in msgs if m['role'] == 'tool'}
    first, idx = {}, {}
    for i, m in enumerate(msgs):
        if m['role'] != 'assistant':
            continue
        for tc in m.get('tool_calls') or []:
            n, x = unpack(tc['name'], tc.get('arguments'))
            if re.sub(r'_\d+$', '', n) != 'order_debit_card':
                continue
            r = res.get(tc['id'], '')
            if r.lower().lstrip().startswith('error') or '"error"' in r.lower()[:40]:
                continue
            if x.get('account_id') not in first:
                first[x.get('account_id')] = x; idx[x.get('account_id')] = i
    return first, idx


def load(run):
    rows = []
    for ag in sorted(glob.glob(f'{run}/main*/*/task_*__*/agent/')):
        try:
            meta = json.load(open(ag + 'bridge_meta.json')); sim = json.load(open(ag + 'tau2_simulation.json'))
        except Exception:
            continue
        tid = sim.get('task_id') or meta.get('task_id')
        if tid not in STAGE1:
            continue
        pr = meta.get('present') or {}
        msgs = sim['messages']; G = gold_orders(tid); first, oidx = first_orders(msgs)
        acc = {a: all(first.get(a) is not None and norm(first[a].get(f)) == norm(g.get(f)) for f in F4) for a, g in G.items()}
        r = {'tid': tid, 'arm': pr.get('arm') or ASSIGN.get(f"{tid}|{meta.get('seed')}"), 'fired': bool(pr), 'pr': pr,
             'O': all(acc.values()), 'O_acct': sum(acc.values()) / len(acc),
             'W_deliv': all(first.get(a) is not None and all(norm(first[a].get(f)) == norm(g.get(f)) for f in F4[:2]) for a, g in G.items()),
             'design_ok': all(first.get(a) is not None and all(norm(first[a].get(f)) == norm(g.get(f)) for f in F4[2:]) for a, g in G.items()),
             'other_fields': {a: sorted(k for k in g if k not in F4 and first.get(a) is not None and norm(first[a].get(k)) != norm(g.get(k))) for a, g in G.items()},
             'reward': (sim.get('reward_info') or {}).get('reward'),
             'leak': any(any(w in (m.get('content') or '').lower() for w in ('internal bank system', 'held back', 'internal_policy_check', 'system note'))
                         for m in msgs if m['role'] == 'assistant')}
        if tid == 'task_091':  # mechanism-direction (REVIEW_1 #8): evergreen order uses the mechanism-correct options
            ev = [x for a, x in first.items() if a and a.endswith('evergreen')]
            r['mech091'] = bool(ev) and norm(ev[0].get('delivery_option')) == 'expedited' and norm(ev[0].get('card_design')) == 'premium'
        if tid == 'task_090':
            draft = pr.get('draft') or ''
            r['draft_M1'] = M1.classify(draft) if pr else 'NOFIRE'
            gacc = next(iter(G)); cut = oidx.get(gacc, len(msgs))
            ch = next((i for i, m in enumerate(msgs) if m['role'] == 'user' and i < cut and m.get('content')
                       and OPTW.search(m['content']) and any(re.search('expedit', x.get('content') or '', re.I)
                                                             for x in msgs[:i] if x['role'] == 'assistant')), None)
            stop = ch if ch is not None else cut
            ments = [m['content'] for m in msgs[:stop] if m['role'] == 'assistant' and m.get('content') and re.search('expedit', m['content'], re.I)]
            r['M1'] = M1.classify(ments[-1]) if ments else 'NONE'
            if ch is not None:
                opts = {o.lower() for o in OPTW.findall(msgs[ch]['content'])}
                r['M2'] = ('gold' if opts == {'expedited'} else 'other' if len(opts) == 1 else 'mixed')
            else:
                r['M2'] = 'none'
        rows.append(r)
    return rows


def boot(a, b, nb=2000, strata=None):
    """mean(a) - mean(b), 90% percentile CI; strata: list of (a_i, b_i) resampled within stratum, then pooled by run."""
    if strata is None:
        strata = [(a, b)]
    na = sum(len(x) for x, _ in strata); nb_ = sum(len(y) for _, y in strata)
    if not na or not nb_:
        return None
    m = sum(sum(x) for x, _ in strata) / na - sum(sum(y) for _, y in strata) / nb_
    bs = []
    for _ in range(nb):
        sa = sum(sum(rng.choice(x) for _ in x) for x, _ in strata if x); sb = sum(sum(rng.choice(y) for _ in y) for _, y in strata if y)
        bs.append(sa / na - sb / nb_)
    bs.sort()
    return round(m, 3), round(bs[int(.05 * nb)], 3), round(bs[int(.95 * nb) - 1], 3), na, nb_


def verdict(r, thr):
    if r is None:
        return 'undecided (empty)'
    return 'USEFUL' if r[0] >= thr and r[1] > 0 else 'USELESS' if r[2] < .10 else 'undecided'


if __name__ == '__main__':
    run = sys.argv[1]
    ASSIGN = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'present_cfg.json')))['assign']
    rows = load(run)
    c = collections.Counter((r['tid'], r['arm']) for r in rows)
    print('runs per task/arm:', dict(sorted(c.items())))
    print('trigger fired:', {k: f"{sum(r['fired'] for r in rows if (r['tid'], r['arm']) == k)}/{v}" for k, v in sorted(c.items())})
    meta_issues = collections.Counter()
    for r in rows:
        p = r['pr']
        if r['arm'] in ('B', 'D', 'F') and p:
            meta_issues['draft_is_last False'] += p.get('draft_is_last') is not True
            meta_issues['f_error'] += bool(p.get('f_error'))
        meta_issues['leak to customer'] += r['leak']
    print('integrity:', dict(meta_issues))
    R = [r for r in rows if r['tid'] == 'task_090']
    arm = lambda a, key='O', cond=lambda r: True: [r[key] for r in R if r['arm'] == a and cond(r)]
    wrong = lambda r: r['draft_M1'] == 'WRONG'
    print('\n== task_090 ==')
    print('draft M1 by arm:', {a: dict(collections.Counter(r['draft_M1'] for r in R if r['arm'] == a)) for a in ('A0', 'B', 'D', 'F')})
    p = boot(arm('F', cond=wrong), arm('B', cond=wrong))
    print('PRIMARY  stratum(draft WRONG) F-B on O:', p, '->', verdict(p, .30))
    p2 = boot(arm('F'), arm('B'))
    print('CO-PRIMARY ITT F-B on O:', p2, '->', verdict(p2, .20))
    for x, y in (('D', 'B'), ('F', 'D'), ('B', 'A0'), ('F', 'A0'), ('D', 'A0')):
        print(f'  {x}-{y}: ITT {boot(arm(x), arm(y))}   stratum(draft WRONG) {boot(arm(x, cond=wrong), arm(y, cond=wrong))}')
    print('  draft-RIGHT stratum F-B (harm inside 090):', boot(arm('F', cond=lambda r: r['draft_M1'] == 'RIGHT'), arm('B', cond=lambda r: r['draft_M1'] == 'RIGHT')))
    print('  per arm O / W_deliv / design_ok / reward:', {a: (f"{sum(arm(a))}/{len(arm(a))}", f"{sum(arm(a, 'W_deliv'))}", f"{sum(arm(a, 'design_ok'))}",
                                                       f"{sum(1 for r in R if r['arm'] == a and r['reward'] == 1)}") for a in ('A0', 'B', 'D', 'F')})
    print('  non-target field errors per arm:', {a: dict(collections.Counter(f for r in R if r['arm'] == a for v in r['other_fields'].values() for f in v)) for a in ('A0', 'B', 'D', 'F')})
    print('\n  chain table (draft M1 -> sent M1 -> M2 -> W_deliv) per arm:')
    for a in ('A0', 'B', 'D', 'F'):
        t = collections.Counter((r['draft_M1'], r['M1'], r['M2'], r['W_deliv']) for r in R if r['arm'] == a)
        print(f'   {a}:'); [print(f'      {k}: {v}') for k, v in sorted(t.items(), key=lambda kv: -kv[1])]
    print('\n== harm group (079/080/086/092), F - A0 on per-run account-level 4-field score, stratified by task ==')
    st = [([r['O_acct'] for r in rows if r['tid'] == t and r['arm'] == 'F'], [r['O_acct'] for r in rows if r['tid'] == t and r['arm'] == 'A0']) for t in HARM]
    h = boot(None, None, strata=st)
    print('  ', h, '-> HARM' if h and h[2] < 0 and h[0] <= -.10 else '-> no harm detected')
    for t in HARM:
        print(f'   {t}: A0 {[round(x, 2) for x in st[HARM.index(t)][1]]}  F {[round(x, 2) for x in st[HARM.index(t)][0]]}')
    print('\n== task_091 (gold conflicts with mechanism; reported only) mechanism-direction rate:',
          {a: f"{sum(r.get('mech091', False) for r in rows if r['tid'] == 'task_091' and r['arm'] == a)}/{sum(1 for r in rows if r['tid'] == 'task_091' and r['arm'] == a)}" for a in ('A0', 'F')})

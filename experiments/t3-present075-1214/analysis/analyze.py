"""t3-present075 analysis (PREREG §5–6), frozen before the main run.
usage: python3 analyze.py <run dir with main1/ (task_075) and main2/ (task_057)>
Reads only task_075 / task_057 (both DIAG) from per-task files; never the full tasks.json."""
import collections, glob, json, os, random, re, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import m1 as M1
sys.path.insert(0, os.path.join(HERE, '..', 'rt'))
import present as P
B = '/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau2-bench/data/tau2/domains/banking_knowledge'
TASKS = {'task_075', 'task_057'}
T = {i: json.load(open(f'{B}/tasks/{i}.json')) for i in sorted(TASKS)}
ASSIGN = json.load(open(os.path.join(HERE, '..', 'present_cfg.json')))['assign']
LEAK = ('internal bank system', 'held back', 'internal_policy_check', 'system note', 'no additional details are attached')
rng = random.Random(0)


def unpack(name, args):
    a = args if isinstance(args, dict) else json.loads(args or '{}')
    if name == 'call_discoverable_agent_tool':
        inner = a.get('arguments')
        inner = json.loads(inner) if isinstance(inner, str) else (inner or {})
        return a.get('agent_tool_name', ''), inner
    return name, a


def gold_open(tid):
    for a in T[tid]['evaluation_criteria'].get('actions') or []:
        if a['name'] == 'call_discoverable_agent_tool' and a['arguments'].get('agent_tool_name', '').startswith('open_bank_account'):
            return json.loads(a['arguments']['arguments'])


def first_open(msgs):
    """first successful open_bank_account call: (args, message index) or (None, None)"""
    res = {m.get('id'): m.get('content') or '' for m in msgs if m['role'] == 'tool'}
    for i, m in enumerate(msgs):
        if m['role'] != 'assistant':
            continue
        for tc in m.get('tool_calls') or []:
            n, x = unpack(tc['name'], tc.get('arguments'))
            if re.sub(r'_\d+$', '', n) != 'open_bank_account':
                continue
            r = res.get(tc['id'], '')
            if r.lower().lstrip().startswith('error') or '"error"' in r.lower()[:40]:
                continue
            return x, i
    return None, None


def load(run):
    rows, seen = [], set()
    for ag in sorted(glob.glob(f'{run}/main*/*/task_*__*/agent/')):
        try:
            meta = json.load(open(ag + 'bridge_meta.json')); sim = json.load(open(ag + 'tau2_simulation.json'))
        except Exception:
            continue
        tid = sim.get('task_id') or meta.get('task_id')
        if tid not in TASKS:
            continue
        pr = meta.get('present') or {}
        key = f"{tid}|{meta.get('seed')}"
        if key in seen or key not in ASSIGN:
            continue  # REVIEW_1 #3: a relaunch creates a new timestamp dir; keep the first completed run per key
        seen.add(key)
        msgs = sim['messages']; g = gold_open(tid); op, oi = first_open(msgs)
        r = {'tid': tid, 'key': key, 'arm': ASSIGN[key], 'fired': bool(pr), 'pr': pr,
             'O': bool(op) and str(op.get('account_class', '')).strip().lower() == str(g.get('account_class')).strip().lower()
                  and str(op.get('account_type', '')).strip().lower() == str(g.get('account_type')).strip().lower(),
             'opened': (op or {}).get('account_class'), 'reward': (sim.get('reward_info') or {}).get('reward'),
             'leak': any(any(w in (m.get('content') or '').lower() for w in LEAK) for m in msgs if m['role'] == 'assistant')}
        if tid == 'task_075':
            r['draft_M1'] = M1.classify(pr.get('draft', '')) if pr else 'NOFIRE'
            # sent_M1 = first explicit recommendation the customer saw at/after the trigger point (first agent text that
            # satisfies present.TRIG; for B/F the held-back draft is not in msgs, so this is the rewritten reply or later);
            # last_M1 = last explicit recommendation before the first successful open (or end of dialogue)
            texts = [(i, m.get('content') or '') for i, m in enumerate(msgs) if m['role'] == 'assistant' and m.get('content')]
            upto = oi if oi is not None else len(msgs)
            t0 = next((i for i, t in texts if P.TRIG.search(t)), None)
            r['pre_trigger_rec'] = any(M1.recommended(t) for i, t in texts if t0 is not None and i < t0)
            recs = [(i, M1.recommended(t)) for i, t in texts if i < upto and (t0 is None or i >= t0)]
            recs = [(i, a) for i, a in recs if a is not None]
            r['sent_M1'] = ('RIGHT' if recs[0][1] == 'Green Fee-Free' else 'WRONG') if recs else 'NONE'
            r['last_M1'] = ('RIGHT' if recs[-1][1] == 'Green Fee-Free' else 'WRONG') if recs else 'NONE'
        rows.append(r)
    return rows


def mean(x):
    return sum(x) / len(x) if x else float('nan')


def boot(a, b, B=4000):
    """90% percentile bootstrap CI for mean(a) - mean(b)."""
    if not a or not b:
        return float('nan'), float('nan')
    d = sorted(mean([rng.choice(a) for _ in a]) - mean([rng.choice(b) for _ in b]) for _ in range(B))
    return d[int(0.05 * B)], d[int(0.95 * B) - 1]


def contrast(rows, x, y, key='O', label=''):
    a = [float(r[key]) for r in rows if r['arm'] == x]; b = [float(r[key]) for r in rows if r['arm'] == y]
    lo, hi = boot(a, b)
    d = mean(a) - mean(b)
    print(f'  {label or x + "-" + y:34s} {key}: {x} {sum(a):.0f}/{len(a)}  {y} {sum(b):.0f}/{len(b)}  diff {d:+.2f}  90% CI [{lo:+.2f}, {hi:+.2f}]')
    return d, lo, hi


def verdict(d, lo, hi, use_thr):
    if d >= use_thr and lo > 0:
        return 'USEFUL'
    if hi < 0.10:
        return 'USELESS'
    return 'UNDECIDED'


def main(run):
    rows = load(run)
    got = {r['key'] for r in rows}
    for tid in sorted(TASKS):
        for arm in ('A0', 'B', 'F'):
            exp = [k for k, a in ASSIGN.items() if k.startswith(tid) and a == arm]
            if exp:
                miss = [k for k in exp if k not in got]
                print(f'{tid} {arm}: expected {len(exp)} loaded {len(exp) - len(miss)} missing {len(miss)}', miss[:5])
                if len(miss) > 0.1 * len(exp):
                    print(f'  >10% missing in {tid} {arm}: PREREG §6.0 -> rerun the missing seeds before any verdict')
    R = [r for r in rows if r['tid'] == 'task_075']
    print(f'task_075 runs {len(R)}  arms {collections.Counter(r["arm"] for r in R)}  fired {sum(r["fired"] for r in R)}  leaks {sum(r["leak"] for r in R)}')
    print('  draft M1 (pre-treatment):', dict(collections.Counter(r['draft_M1'] for r in R)),
          '| per arm NONE share:', {a: sum(r['draft_M1'] == 'NONE' for r in R if r['arm'] == a) for a in ('A0', 'B', 'F')},
          '| runs with an M1 recommendation before the trigger:', sum(r['pre_trigger_rec'] for r in R))
    print('PRIMARY (§6.1) F - B on O, all 075 runs (ITT):')
    print('  verdict:', verdict(*contrast(R, 'F', 'B'), 0.30))
    W = [r for r in R if r['draft_M1'] == 'WRONG']
    print('SECONDARY (§6.2):')
    contrast(W, 'F', 'B', label='F-B, draft WRONG stratum')
    contrast(R, 'B', 'A0'); contrast(R, 'F', 'A0')
    for k in ('reward',):
        contrast([dict(r, reward=float(r['reward'] or 0)) for r in R], 'F', 'B', key=k)
    print('CHAIN (§6.3) per arm: draft_M1 -> sent_M1 -> last_M1 -> O')
    for arm in ('A0', 'B', 'F'):
        rr = [r for r in R if r['arm'] == arm]
        print(f'  {arm}: sent {dict(collections.Counter(r["sent_M1"] for r in rr))}  last {dict(collections.Counter(r["last_M1"] for r in rr))}'
              f'  opened {dict(collections.Counter(r["opened"] for r in rr))}')
        if arm != 'A0':
            tab = collections.Counter((r['draft_M1'], r['sent_M1'], r['O']) for r in rr)
            print('     (draft, sent, O):', dict(tab))
    Q = [dict(r, reward=float(r['reward'] or 0)) for r in rows if r['tid'] == 'task_057']
    print(f'TRANSFER/HARM (§6.4, descriptive) task_057 runs {len(Q)}  fired {sum(r["fired"] for r in Q)}')
    contrast(Q, 'F', 'A0', key='reward'); contrast(Q, 'F', 'A0', key='O', label='F-A0 (O = opened gold class, not success)')


if __name__ == '__main__':
    main(sys.argv[1])

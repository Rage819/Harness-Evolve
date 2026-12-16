"""v9. Pure training policy. The unit of attribution is a removal group, never a semantic class."""
from collections import Counter, defaultdict
from math import comb
import random
import hashlib


def version_id(eids) -> str:
    return "ed-" + hashlib.sha256(",".join(sorted(eids)).encode()).hexdigest()[:10] if eids else "ed-none"




def inherited(state):
    return [e for e in state['edits'] if e['status'] == 'inherited']


def removal_groups(edits):
    """Close explicit dependencies and cross-generation file dependencies.
    Independent same-round siblings were already split and checked on the same parent.
    """

    links = {e['eid']: {e['eid']} for e in edits}
    if len(links) != len(edits):
        raise ValueError("duplicate edit id")
    owners = defaultdict(list)
    for e in edits:
        key = e['eid']
        peers = list(e.get('depends_on', []))
        for path in e.get('files', []):
            for previous in owners[path]:
                if previous['round'] != e['round']:
                    peers.append(previous['eid'])
            owners[path].append(e)
        for peer in peers:
            if peer not in links:
                raise ValueError(f'{key}: missing dependency {peer}')
            merged = links[key] | links[peer]
            for member in merged:
                links[member] = merged
    return sorted({tuple(sorted(v)) for v in links.values()})


def resolve_dependencies(state, accepted, retire, i):
    """Resolve unit and rule IDs together, including forward and cross-kind references."""
    active = {e['eid']: e for e in inherited(state)}
    retiring = set(retire)
    if not all(eid in active and active[eid]['kind'] == 'situ' for eid in retiring):
        raise ValueError("retire_rules must reference live plugin rule IDs")
    mapping = {}
    for e in accepted:
        for cid in e['chg_ids']:
            if cid in active or cid in mapping:
                raise ValueError(f"ambiguous manifest id {cid}")
            mapping[cid] = e['eid']
    for e in accepted:
        refs = set()
        for dep in e.get('depends_on', []):
            if dep not in mapping and dep not in active:
                raise ValueError(f"unresolved manifest dependency {dep}")
            refs.add(mapping.get(dep, dep))
        e['depends_on'] = sorted(refs - {e['eid']})
    # Do not allow a retirement to silently break a live change.
    removal_groups([e for eid,e in active.items() if eid not in retiring] + accepted)
    for eid in retiring:
        active[eid].update(status='retired', retired_round=i)


def historical(state, i, coverage):
    # Freeze BEFORE collecting the final pairs. Ties go to the latest snapshot.
    eligible = [(r['score']['rate'], k) for k in range(i)
                if (r := state['rounds'][str(k)])['score']['coverage'] >= coverage
                and r['score']['rate'] is not None]
    return max(eligible)[1] if eligible else None


def rank_rules(state, i):
    edits = inherited(state)
    groups = {eid: list(group) for group in removal_groups(edits) for eid in group}
    for e in edits:
        if e['kind'] != 'situ':
            continue
        scope = state['relations'][e['target']]['scope']
        m = e.get('last_pair', {})
        if m.get('group') != groups[e['eid']]:
            m = {}
        e['priority'] = [int((m.get('delta_pass') or 0) > 0), len(set(scope['T'])), e['round']]
        e['explore'] = e['round'] == i - 1 and not m


def plan(tasks, state, i, cfg):
    """One complete run per task. All controls and seed slots chosen before any outcome."""
    rng = random.Random(f"v9/{cfg['assign_seed']}/{i}")
    order = sorted(tasks)
    rng.shuffle(order)
    edits = inherited(state)
    groups = removal_groups(edits)
    last = i == cfg['rounds'] - 1
    ref = historical(state, i, cfg['policy']['coverage']) if last else None
    if last and ref is None:
        raise IncompleteRound('no eligible historical snapshot')
    members = {}
    for e in edits:
        sc = state['relations'][e['target']]['scope']
        members[e['eid']] = set(sc.get('T', [])) | set(e.get('predicted_fixes', []))
    counts = Counter()
    rows = {}
    for t in order:
        slot = rng.randrange(2)
        group = ()
        role = 'repeat'
        if last:
            if ref is not None:
                role = 'reference'
        elif groups:
            # Half the draws are unrestricted. Balance exposure within the available pool.
            relevant = [g for g in groups if any(t in members[x] for x in g)]
            pool = relevant if relevant and rng.random() < .5 else groups
            group = min(pool, key=lambda g: (counts[g], rng.random()))
            counts[group] += 1
            role = 'remove'
        rows[t] = {'slot': slot, 'control': role, 'removed': list(group)}
    return ref, rows


def estimate(pairs):
    """Descriptive within-task contrasts. Local estimates have no veto."""

    n = len(pairs)
    wins = sum(a > b for a, b in pairs)
    losses = sum(a < b for a, b in pairs)
    return dict(n=n, wins=wins, losses=losses, delta_pass=(wins-losses)/n if n else None)


def paired(pairs, margin, alpha):
    """Exact one-sided McNemar test used only for final whole-version selection."""
    m = estimate(pairs)
    wins, losses, delta = m['wins'], m['losses'], m['delta_pass']
    d = wins + losses
    p = sum(comb(d, k) for k in range(losses, d + 1)) / (2 ** d)
    return dict(**m, p_harm=p, harm=bool(delta is not None and delta < 0 and delta <= -margin and p <= alpha))


class IncompleteRound(ValueError):
    """Missing or ungraded runs prevent a reliable decision."""


def graded(record):
    return record.get('passed') in (0, 1) and bool(record.get('basis'))


def observations(state, records, i, cfg):
    """Validate the frozen plan before spending on diagnosis or changing the state."""
    rnd = state['rounds'][str(i)]
    protocol = cfg['policy']
    last = i == cfg['rounds'] - 1
    if last and rnd['reference'] is None:
        raise IncompleteRound('no eligible historical snapshot')
    by = defaultdict(dict)
    for r in records:
        if r['round'] != i:
            continue
        t, role = r['task'], r['role']
        if t not in rnd['plan'] or role in by[t]:
            raise ValueError(f'unexpected or duplicate trial {t} {role}')
        spec = rnd['plan'][t]
        expected = rnd['snapshot']
        if role == 'full' and r['removed']:
            raise ValueError('full rollout cannot remove edits')
        if role != 'full':
            if role != spec['control'] or r['removed'] != spec['removed']:
                raise ValueError('control differs from frozen assignment')
            if role == 'reference':
                expected = state['rounds'][str(rnd['reference'])]['snapshot']
        if set(r['on_edits']) != set(expected['ids']) - set(r['removed']):
            raise ValueError('observed edit set differs from plan')
        by[t][role] = r
    full = []
    contrasts = defaultdict(list)
    for t, spec in rnd['plan'].items():
        f = by[t].get('full', {})
        c = by[t].get(spec['control'], {})
        if not graded(f):
            continue
        full.append(f['passed'])
        if graded(c) and spec['control'] != 'repeat':
            contrasts[tuple(spec['removed'])].append((f, c))
    total = len(rnd['plan'])
    if total == 0 or len(full) < total * protocol['coverage']:
        raise IncompleteRound(f'round {i}: graded full {len(full)}/{total}')
    if last and len(contrasts[()]) < total * protocol['coverage']:
        raise IncompleteRound(f'round {i}: graded final pairs {len(contrasts[()])}/{total}')
    return dict(rate=sum(full)/len(full), n=len(full), coverage=len(full)/total), contrasts


def assess(state, records, i, cfg):
    """Keep local effects for the proposer. Only the final version can roll back."""
    rnd = state['rounds'][str(i)]
    protocol = cfg['policy']
    score, contrasts = observations(state, records, i, cfg)
    rnd['score'] = score
    total = len(rnd['plan'])
    planned = Counter(tuple(v['removed']) for v in rnd['plan'].values() if v['control'] == 'remove')
    log = []
    lookup = {e['eid']: e for e in state['edits']}
    for g, n in sorted(planned.items()):
        pairs = contrasts[g]
        m = estimate([(a['passed'], b['passed']) for a, b in pairs])
        m.update(round=i, group=list(g), planned=n, coverage=len(pairs)/n)
        # Secondary diagnostic only: run contains any failed in-scope check.
        m['delta_failure'] = {}
        for target in sorted({lookup[x]['target'] for x in g}):
            scope = set(state['relations'][target]['scope'].get('W_out', []))
            if scope and pairs:
                def failure(r):
                    return any(not slot['passed'] for slot in r['slots'] if slot['wtype'] in scope)
                m['delta_failure'][target] = sum(failure(a)-failure(b) for a,b in pairs) / len(pairs)
        for eid in g:
            e = lookup[eid]
            e['last_pair'] = m
        log.append(m)
    rnd['contrasts'] = log
    if i == cfg['rounds'] - 1:
        pairs = contrasts[()]
        m = paired([(a['passed'], b['passed']) for a, b in pairs], protocol['margin'], protocol['alpha'])
        m['coverage'] = len(pairs)/total
        ref = rnd['reference']
        rollback = m['harm']
        rnd['decision'] = dict(reference=ref, selected=ref if rollback else i, **m)
    return log


def guidance(e):
    m = e.get('last_pair', {})
    if e['status'] in ('retired', 'superseded'):
        return 'Historical version. No longer active.'
    effects = Counter(e.get('effects', {}))
    effects.pop('not_reached', None)
    if effects and effects.most_common(1)[0][0] == 'ignored':
        return 'Often ignored. Inspect timing, wording or delivery channel.'
    if effects and effects.most_common(1)[0][0] == 'followed_no_help':
        return 'Followed without success. Check downstream errors and scope.'
    if not m.get('n'):
        return 'Insufficient evidence. Preserve unless a concrete revision is justified.'
    if m.get('delta_failure', {}).get(e['target'], 0) < 0 and m['delta_pass'] <= 0:
        return 'Local error fell without overall gain. Trace downstream failures.'
    if m['delta_pass'] < 0:
        return 'Negative estimate. Inspect the group and decide whether to revise, narrow or remove it.'
    if m['delta_pass'] > 0:
        return 'Positive estimate. Check transfer and exceptions.'
    return 'Inspect failures, conflicts and scope. Do not reject the class based on this estimate.'


def feedback(state):
    lines = ['Paired removals: full minus control task success. Attribute only to the listed group.',
             'Use evidence to revise the intervention. Class validity is a separate question.']
    for e in state.get('edits', []):
        m = e.get('last_pair') or {}
        delta = m.get('delta_pass')
        effect = f"{delta:+.3f}" if delta is not None else 'unknown'
        if e['status'] != 'inherited':
            continue
        lines.append(f"{e['eid']} {e['target']} {e['status']} group={m.get('group')} "
                     f"r={m.get('round')} n={m.get('n',0)} delta={effect} files={e.get('files', [])} {guidance(e)}")
    return '\n'.join(lines)

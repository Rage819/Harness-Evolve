"""$0 calibration of the detector on recorded h0 runs (TRAIN|DIAG only): max no-new-doc KB streak, and the first time a streak >= s
occurs, for passed vs failed (max_steps) runs."""
import json, re, collections, sys
INV = json.load(open('../t3-taskcards-1215/run/runs_inventory.json'))
H0 = {'v9-round_00', 'E1v2-h0-diag', 'orion-consist-E1v2h0'}
DOC = re.compile(r'ID: (doc_[A-Za-z0-9_()\-]+)')
rows = []
for r in INV:
    if r['pool'] not in H0: continue
    try: d = json.load(open(r['trial'] + '/agent/tau2_simulation.json'))
    except Exception: continue
    seen, best, cur, pend = set(), 0, 0, {}
    for m in d['messages']:
        if m['role'] == 'assistant':
            for tc in m.get('tool_calls') or []: pend[tc.get('id')] = tc['name']
        elif m['role'] == 'tool' and pend.get(m.get('id')) == 'KB_search':
            ids = set(DOC.findall(str(m.get('content'))))
            if not ids: continue
            cur = 0 if ids - seen else cur + 1; seen |= ids; best = max(best, cur)
    rows.append((r['tid'], (r['reward'] or 0) >= 1, d.get('termination_reason'), best))
for s in (3, 4, 5, 6):
    for lab, f in (('passed', lambda x: x[1]), ('max_steps', lambda x: x[2] == 'max_steps'), ('other fail', lambda x: not x[1] and x[2] != 'max_steps')):
        g = [x for x in rows if f(x)]; print(f'streak>={s} {lab}: {sum(x[3] >= s for x in g)}/{len(g)}')

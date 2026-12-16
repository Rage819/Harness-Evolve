"""Reallocation 12-15 ~14:15: driver steps on the overloaded GPUs 254741/254742 were cancelled.
For every unfinished row started there: keep the simulations that FINISHED (in jobs/<ts>/tau2/results.json, with reward_info) as
<row>/salvaged.json (+ the memnote events of the finished traces), move jobs/ -> jobs_killed/ (unfinished runs dropped), and write a
row for the missing runs (k - finished) with seed + 100 into rows_rem.tsv (run by drive3 into <row>/jobs_r)."""
import glob, json, os
X = os.path.dirname(os.path.abspath(__file__)); out = []; tot = 0
for r in sorted(glob.glob(f'{X}/run/rows/*/task_*/row.json')):
    d = os.path.dirname(r); j = json.load(open(r))
    if os.path.exists(d + '/done') or j['job'] not in ('254741', '254742') or not os.path.isdir(d + '/jobs'): continue
    sims, notes = [], []
    for res in glob.glob(d + '/jobs/*/tau2/results.json'):
        try: R = json.load(open(res))
        except Exception: continue
        sims += [s for s in R.get('simulations', []) if s.get('reward_info')]
        for tr in glob.glob(os.path.dirname(os.path.dirname(res)) + '/_traces/*'):
            if os.path.exists(tr + '/nexau_in_memory_tracer.json') and os.path.exists(tr + '/memnote.jsonl'):
                notes.append([json.loads(l) for l in open(tr + '/memnote.jsonl')])
    json.dump({'sims': sims, 'memnote': notes}, open(d + '/salvaged.json', 'w'))
    os.rename(d + '/jobs', d + '/jobs_killed'); tot += len(sims)
    need = int(j['k']) - len(sims)
    if need > 0: out.append(f"{j['arm']}\t{j['task']}\t{j['ws']}\t{d}\t{need}\t{int(j['seed']) + 100}")
    else: open(d + '/done', 'w').write('salvaged')
open(f'{X}/rows_rem.tsv', 'w').write('\n'.join(out) + '\n'); print('salvaged sims', tot, 'rows to finish', len(out), 'runs needed', sum(int(l.split('\t')[4]) for l in out))

"""Self-check of the learned rules on their own TRAIN instances (would a 'verify before storing' gate accept them?)."""
import json, runpy, io, contextlib, os, collections
X = os.path.dirname(os.path.abspath(__file__))
with contextlib.redirect_stdout(io.StringIO()): c = runpy.run_path(X + '/cond_learn.py')
for b, (key, pref) in c['DP'].items():
    docs = c['docs_for'](pref); rule = c['rules'][b]; tr = [i for i in c['inst'](c['TRAIN']) if i['tool'] == b]
    for name, dd, rr in (('rule only', '(not shown)', rule), ('rule + doc', docs, rule), ('doc only', docs, None)):
        ok = sum(c['yhat'](c['ask'](c['PRED'].format(docs=dd, rule=('\nDecision rule learned from verified past cases:\n' + rr + '\n') if rr else '', feat=json.dumps(i['feat']), key=key), 60)) == i['y'] for i in tr)
        print(f'{b[5:40]:36s} TRAIN {name:12s} {ok}/{len(tr)} = {ok/len(tr):.2f}')
print(f"spend ${c['SPEND']['usd']:.3f}")

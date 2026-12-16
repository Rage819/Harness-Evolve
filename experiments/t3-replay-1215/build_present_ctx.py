"""t3-replay: decision contexts + arm notes for the F1 crossover (090 = K-type quote, 075 = J-type recommendation).
090: every t3-present main1 trial with a held/recorded draft -> the LLM call that produced the draft (pre-intervention
     context for every arm). Labels: draft_M1 (frozen 090 classifier, with the 5 blind-audit corrections applied by draft
     text match), K_present = doc 029 shipping block text present anywhere in the context.
075: h0 runs (8, diag pools) -> LLM calls whose output text is an account recommendation (frozen 075 trigger + m1.recommended)
     made AFTER the customer stated ATM usage (user text with a number + withdraw/ATM/month). Label: rec account, M1.
Notes: 090 B/D/F = the exact bodies recorded by the live bridge (checked identical across runs);
       075 B/F = frozen present075 bodies; 075 D = verbatim lines of the cited account documents that contain each F fact's numbers.
TRAIN|DIAG only. $0."""
import json, glob, re, os, sys, collections, importlib.util
HE = '/scratch/users/astar/cfar/yux/tangxj/Harness-Evolve'; EXP = HE + '/experiments'; X = os.path.dirname(os.path.abspath(__file__))
def mod(path, name):
    s = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
M90 = mod(EXP + '/t3-present-1214/analysis/m1.py', 'm90'); P90 = mod(EXP + '/t3-present-1214/rt/present.py', 'p90')
M75 = mod(EXP + '/t3-present075-1214/analysis/m1.py', 'm75'); P75 = mod(EXP + '/t3-present075-1214/rt/present.py', 'p75')
src = open(X + '/replay.py').read().replace('import envtool\n', '').replace('from openai import OpenAI\n', '').replace('envtool.READ_PREFIX', "('KB_search',)")
R = {'__file__': X + '/replay.py'}; exec(compile(src, 'replay', 'exec'), R)
SHIP = 'Replacement Limits and Shipping Fees by Tier'
# blind-audit corrections (AUDIT_M1_main1.md): drafts the classifier marked WRONG but that quote expedited as free
AUDIT_RIGHT = [r'fastest free replacement option is \*\*expedited', r'fastest free replacement option is expedited',
               r"the \$15 fee I mentioned doesn.t apply", r'expedited replacement \(3.5 business days\) is free', r'free expedited replacement']
def draft_label(t):
    lab = M90.classify(t)
    if lab == 'WRONG' and any(re.search(p, t, re.I) for p in AUDIT_RIGHT): return 'RIGHT', True
    return lab, False
notes090 = collections.defaultdict(set); rows = []
for d in sorted(glob.glob(EXP + '/t3-present-1214/run/main1/*/task_090__*')):
    bm = json.load(open(d + '/agent/bridge_meta.json')); pr = bm.get('present') or {}
    if pr.get('note'): notes090[pr['arm']].add(pr['note'])
    dr = pr.get('draft')
    if not dr: continue
    L = R['llm_calls'](d)
    ci = next((i for i, c in enumerate(L) if (c['outputs'].get('content') or '').strip() == dr.strip()), None)
    if ci is None: continue
    ctx = json.dumps(L[ci]['inputs']['messages'])
    lab, corr = draft_label(dr)
    rows.append(dict(family='090', trial=d, tid='task_090', call_idx=ci, live_arm=pr.get('arm'), draft_M1=lab, audit_corrected=corr, K_present=SHIP in ctx))
c = collections.Counter((r['K_present'], r['draft_M1']) for r in rows)
print('090 contexts', len(rows), 'by (K_present, draft_M1):', dict(sorted(c.items())))
print('090 note variants per arm:', {a: len(v) for a, v in notes090.items()})
json.dump({a: sorted(v)[0] for a, v in notes090.items()}, open(X + '/run/notes_090.json', 'w'), indent=1)
# 075
USAGE = re.compile(r'\d', re.I); USAGE_W = re.compile(r'withdraw|atm|per month|a month|times', re.I)
rows75 = []
for d in sorted(glob.glob('/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau3-runs/*/*/task_075__*')):
    L = R['llm_calls'](d)
    for i, c in enumerate(L):
        out = c['outputs'].get('content') or ''
        if c['outputs'].get('tool_calls') or not P75.TRIG.search(out): continue
        users = [m.get('content') or '' for m in c['inputs']['messages'] if m['role'] == 'user']
        usage = any(USAGE.search(u) and USAGE_W.search(u) for u in users[1:])
        rec = M75.recommended(out)
        rows75.append(dict(family='075', trial=d, tid='task_075', call_idx=i, post_usage=usage, rec=rec, M1=M75.classify(out)))
c = collections.Counter((r['post_usage'], r['M1']) for r in rows75)
print('075 trigger-matching contexts', len(rows75), 'by (post_usage, M1):', dict(sorted(c.items())), 'runs with post-usage:', len({r['trial'] for r in rows75 if r['post_usage']}))
# 075 D: verbatim doc lines containing each fact's numbers
DOCS = '/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau2-bench/data/tau2/domains/banking_knowledge/documents'
blocks = []
for acct, facts in sorted(P75.FACTS):
    lines = []
    for fact0, s in facts:
      if s is None: continue
      for fact in [x.strip() for x in fact0.split(';') if x.strip()]:
          cont = json.load(open(f'{DOCS}/doc_checking_accounts_{s}.json'))['content']
          toks = re.findall(r"\$[\d,]+(?:\.\d+)?|\d+(?:\.\d+)?%|\b\d+\b", fact)
          words = set(re.findall(r'[a-z]{4,}', fact.lower()))
          allc = [ln.strip() for ln in cont.split('\n') if ln.strip()]
          need = set(toks)
          while need:
              cands = [ln for ln in allc if any(t in ln for t in need)]
              if not cands: break
              best = max(cands, key=lambda ln: (sum(t in ln for t in need), len(words & set(re.findall(r'[a-z]{4,}', ln.lower()))), -len(ln)))
              if best not in lines: lines.append(best)
              need -= {t for t in need if t in best}
    blocks.append(f'{acct} (verbatim from its account documents):\n' + '\n'.join('- ' + l.lstrip('- ') for l in lines))
D75 = 'Personal checking accounts - excerpts from the Rho-Bank account documents, alphabetical:\n\n' + '\n\n'.join(blocks)
json.dump({'B': P75.b_body(), 'F': P75.F_BODY, 'D': D75}, open(X + '/run/notes_075.json', 'w'), indent=1)
print('075 note lengths', {k: len(v) for k, v in json.load(open(X + '/run/notes_075.json')).items()})
with open(X + '/run/contexts_present.jsonl', 'w') as f:
    for r in rows + rows75: f.write(json.dumps(r) + '\n')

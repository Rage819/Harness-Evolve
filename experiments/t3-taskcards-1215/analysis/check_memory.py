"""Part B checks (deterministic): for every policy entry
  V1 quote is a verbatim substring (whitespace/case-normalised) of the cited doc, and the doc is one of the source task's required docs
  V2 no customer specifics: no string value (len >= 4) of the source task's gold action arguments appears in E/D/trigger/scope text
  V3 trigger tool is a real tool name (appears in some task's gold writes or tools.py)
  V4 trigger tool is in the source task's gold writes or census first-divergence tools
  (v3 entries) E may cite 'code:<tool>': V1 = quote verbatim in that tool's source and tool in the source task's gold writes
  V5 (v3 entries, id P3_*; REVIEW_F S3/S4): >= 1 support string, each >= 5 words and verbatim in the source task's required docs, the code
     of its gold write tools, or the correct-action lines of the source task and its SHOWN siblings, and >= 1 of them from a doc or code;
     v1/v2 entries: V5 = True. V2 also covers the shown siblings' customer specifics (REVIEW_F S6). Curly quotes normalised (S5).
Sets m['_valid'] = V1 and V2 and V3 in run/mem_policy.json; prints counts. Code entries are sandbox-verified by construction."""
import json, re, os, collections
X = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KB = '/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau2-bench/data/tau2/domains/banking_knowledge/documents'
TD = '/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau2-bench/data/tau2/domains/banking_knowledge/tasks'
TOOLS = open('/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau2-bench/src/tau2/domains/banking_knowledge/tools.py').read()
import sys
PF = X + '/run/' + (sys.argv[1] if len(sys.argv) > 1 else 'mem_policy.json')
CARDS = json.load(open(X + '/run/cards.json')); P = json.load(open(PF))
QM = str.maketrans({'\u2018': "'", '\u2019': "'", '\u201c': '"', '\u201d': '"', '\u2013': '-', '\u2014': '-'})   # REVIEW_F S5
norm = lambda s: re.sub(r'\s+', ' ', re.sub(r'[*_`#>]', '', str(s).translate(QM))).strip().lower()
def vals(o):
    if isinstance(o, dict):
        for v in o.values(): yield from vals(v)
    elif isinstance(o, list):
        for v in o: yield from vals(v)
    elif isinstance(o, str):
        try: yield from vals(json.loads(o)) if o.strip().startswith('{') else iter([o])
        except Exception: yield o
import glob
KBALL = ' '.join(norm(open(f).read()) for f in glob.glob(KB + '/*.json'))   # REVIEW: values that occur in any KB doc are product/policy terms
C = '/scratch/users/astar/cfar/yux/tangxj/Harness-Evolve/experiments/t3-causal-1214'
FD = collections.defaultdict(set)
for r in json.load(open(C + '/mech_runs.json')):
    if r.get('tool'): FD[r['tid']].add(r['tool'])
c = {'V1': 0, 'V2': 0, 'V3': 0, 'V4': 0, 'V5': 0, 'all': 0}
def code_of(name):
    mm = re.search(r'\n    def ' + re.escape(name) + r'\(.*?(?=\n    @|\n    def |\nclass |\Z)', TOOLS, re.S)
    return mm.group(0) if mm else ''
def support_corpus(tid, shown):
    sys.path.insert(0, X); import memory_build_v2 as V2
    parts = []
    for d in CARDS[tid]['query']['required_documents'] or []:
        try: dd = json.load(open(f'{KB}/{d}.json')); parts.append(dd.get('title', '') + ' ' + dd.get('content', ''))
        except Exception: pass
    parts += [code_of(n) for n in (CARDS[tid]['gold']['writes'] or [])]
    gl = [V2.gold_actions(u)[0] for u in [tid] + list(shown)]
    return norm(' \n '.join(parts)), norm(' \n '.join(gl))   # (docs + code, correct-action lines)
for m in P:
    # format repair (deterministic, content unchanged): the writer sometimes nested 'trigger'/'scope' inside 'D' or 'E' (brace slip)
    for k in ('trigger', 'scope'):
        for host in ('D', 'E'):
            if k not in m and isinstance(m.get(host), dict) and k in m[host]: m[k] = m[host].pop(k); m['_repaired'] = True
    if 'E' not in m or 'trigger' not in m: m['_valid'] = False; m['_why'] = 'unparsed'; continue
    tid = m['source_tasks'][0]; did = m['E'].get('doc_id', '')
    if str(did).startswith('code:'):
        dt = code_of(did[5:]); okdoc = did[5:] in (CARDS[tid]['gold']['writes'] or [])
    else:
        try: doc = json.load(open(f'{KB}/{did}.json')); dt = doc.get('title', '') + ' ' + doc.get('content', '')
        except Exception: dt = ''
        okdoc = did in (CARDS[tid]['query']['required_documents'] or [])
    v1 = bool(dt) and okdoc and len(norm(m['E'].get('quote', ''))) > 10 and norm(m['E'].get('quote', '')) in norm(dt)
    raw = set()
    for u in [tid] + list(m.get('siblings_shown') or []):   # REVIEW_F S6: shown siblings' customer specifics count too
        t = json.load(open(f'{TD}/{u}.json'))
        raw |= {str(v) for a in t['evaluation_criteria']['actions'] for v in vals(a.get('arguments') or {}) if isinstance(v, (str, int, float)) and not isinstance(v, bool)}
    # REVIEW: check identity values and numbers only; anything that also appears in a KB document is a product/policy term, not a customer specific
    spec = {v for v in raw if len(v) >= 3 and not re.fullmatch(r'[a-z_]+_\d{4}', v) and norm(v) not in KBALL}
    text = json.dumps([m.get('E', {}).get('statement'), m.get('D'), m.get('trigger'), m.get('scope')]).lower()
    leaks = [s for s in spec if s.lower() in text]
    v2 = not leaks
    tool = m['trigger'].get('tool', '')
    v3 = bool(tool) and (f'def {tool}' in TOOLS or tool in {'apply_for_credit_card', 'submit_referral'} or any(tool in (cd['gold']['writes'] or []) for cd in CARDS.values()))
    # REVIEW V4: trigger tool must be a gold write or a census first-divergence tool of the source task (else it can never match)
    if m['trigger'].get('type') == 'reply': v3 = v4 = True   # v2 reply-type trigger: no tool
    elif m['trigger'].get('type') == 'tool': v4 = tool in set(m.get('agent_tools') or [])
    else: v4 = tool in set(CARDS[tid]['gold']['writes'] or []) | FD[tid]
    D = m.get('D') if isinstance(m.get('D'), dict) else {}
    if str(m.get('id', '')).startswith('P3_'):   # REVIEW_F S3: v3 entries must carry support
        sup = [norm(x) for x in (D.get('support') or []) if isinstance(x, str)]
        dc, gl = support_corpus(tid, m.get('siblings_shown') or [])
        bad = [x for x in sup if len(x.split()) < 5 or (x not in dc and x not in gl)]   # REVIEW_F S4: >= 5 words each
        v5 = bool(sup) and not bad and any(x in dc for x in sup)                      # REVIEW_F S4: >= 1 from a doc or code
    else: v5, bad = True, []
    v6 = not m.get('_struct_problems') if str(m.get('id', '')).startswith('P4_') else True   # v4: program-side structural checks
    m['_valid'] = v1 and v2 and v3 and v4 and v5 and v6; m['_why'] = dict(V1=v1, V2=v2, leaks=leaks[:3], V3=v3, V4=v4, V5=v5, unsupported=bad[:3], V6=v6)
    c['V5'] += v5; c['V1'] += v1; c['V2'] += v2; c['V3'] += v3; c['V4'] += v4; c['all'] += m['_valid']
json.dump(P, open(PF, 'w'), indent=1)
print(f'policy entries {len(P)}: ' + ', '.join(f'{k} {v}/{len(P)}' for k, v in c.items()))

"""Policy memory entries v3 — changes driven ONLY by the v2 blind check (run/BLINDCHECK2.md, usable 10/15; all 5 failures were D):
  (1) D adds prohibitions/exclusions not in the doc (#1, #10)     -> D.support: every clause of D must carry a VERBATIM support string
      from the cited doc / tool code / the correct actions; no prohibition, exclusion or 'otherwise' branch without support
      (deterministic check V5 in analysis/check_memory.py).
  (2) D generalises one task's specifics (#4)                     -> writer also sees the situation + correct actions of up to 2 SHOWN
      sibling tasks (TRAIN|DIAG tasks whose correct actions use the same about_tool); D must be right there too (or not apply).
      One sibling per entry is HELD OUT (never shown) for the blind check's transfer test.
  (3) wrong else-branch (#8)                                      -> 'otherwise' only if supported (as (1)); else D has no else-branch.
  (4) two unrelated rules merged (#9)                             -> ONE rule per entry: the rule at the decision point.
  (5) EXTRA change, not from BLINDCHECK2 (REVIEW_F S1): code-only constraints (J061 family never fixed by doc lessons in the replays) -> writer sees the source code of the task's correct write tools;
      E may cite doc_id 'code:<tool>' with a verbatim quote from that code.
Verifier (same model) adds q4 'contradicts a shown sibling's correct actions?' — used only for one revision, not as evidence.
usage: python memory_build_v3.py [--smoke] -> run/mem_policy_v3.json + run/v3_siblings.json (Haiku, cap $1.5, incremental save)"""
import json, re, os, sys, threading, collections, random
from concurrent.futures import ThreadPoolExecutor
X = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, X)
import memory_build_v2 as V2
V1 = V2.V1; CARDS = V2.CARDS; MR = V2.MR; USER_TOOLS = V2.USER_TOOLS
TOOLS_PY = open('/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau2-bench/src/tau2/domains/banking_knowledge/tools.py').read()
def tool_code(name, n=6000):
    """REVIEW_F S2: docstring removed (it took most of the old 2500-char budget), 6000 chars per tool."""
    m = re.search(r'\n    def ' + re.escape(name) + r'\(.*?(?=\n    @|\n    def |\nclass |\Z)', TOOLS_PY, re.S)
    if not m: return ''
    body = re.sub(r'"""[\s\S]*?"""', '', m.group(0), count=1)
    return body.strip()[:n]
V2_ENT = {e['source_tasks'][0]: e for e in json.load(open(X + '/run/mem_policy_v2.json'))}
def siblings(tid, about):
    sib = sorted(u for u in CARDS if u != tid and about and about in (CARDS[u]['gold']['writes'] or []))
    random.Random(f'1217|{tid}').shuffle(sib)
    return (sib[1:3], sib[0]) if sib else ([], None)   # (shown to writer, held out for the blind check)
PW3 = V2.PW.replace("""TOOLS THE AGENT ITSELF WRONGLY CALLED""", """OTHER CUSTOMERS (sibling tasks) whose correct actions use the same tool — your rule must be right for them too
(it either leads to their correct actions, or its condition correctly does not apply to them):
{sibs}

SOURCE CODE of the tools in the correct actions (constraints enforced by the system; may matter as much as the documents):
{code}

TOOLS THE AGENT ITSELF WRONGLY CALLED""").replace('''{{"E": {{"doc_id": "<one doc id above>", "quote": "<EXACT substring of that doc, 5-40 words>",''',
'''{{"E": {{"doc_id": "<one doc id above, or code:<tool name> to cite tool code>", "quote": "<EXACT substring of that doc or code, 5-40 words>",''').replace(
''' "D": {{"statement": "<a rule of the form 'If <policy condition the agent can check>, do <action>; otherwise <default action>'. It must lead to the correct actions in THIS task AND be correct for other customers whose facts differ; never hard-code this task's outcome (a specific product, reason or value) unless the policy itself fixes it>"}},''',
''' "D": {{"statement": "<ONE rule, at the decision point that went wrong: 'If <condition the agent can check>, do <action>.' Add '; otherwise <action>' ONLY if a document, the code or the correct actions state what to do otherwise. It must lead to the correct actions in THIS task and in the sibling tasks (or not apply to them). Never add a prohibition, exclusion or extra requirement that no document or code states; never hard-code this task's outcome (a product, reason or value) unless the policy itself fixes it>",
        "support": ["<for EACH condition, action and any otherwise-branch of D: an EXACT substring (5-30 words) of a document above, of the tool code, or of a correct-action line, that supports it>"]}},''')
assert 'support' in PW3 and '{sibs}' in PW3 and 'code:<tool name>' in PW3
assert 'Output {{"q1"' in V2.PV and 'CITED DOCUMENT [{doc_id}]:' in V2.PV   # REVIEW_F S7
PV3 = V2.PV.replace('''Output {{"q1"''', '''q4: For the sibling customers below, would following D contradict their correct actions (where D's condition holds for them)? (YES = bad)
SIBLINGS:
{sibs}
Output {{"q4": "YES" or "NO", "q1"''').replace('CITED DOCUMENT [{doc_id}]:', 'CITED DOCUMENT OR CODE [{doc_id}]:')
def cited_text(doc_id):
    doc_id = str(doc_id or '')
    return tool_code(doc_id[5:], 8000) if doc_id.startswith('code:') else (V1.doc_text(doc_id) or '')
def sib_block(sibs):
    out = []
    for u in sibs:
        g, s = V2.gold_actions(u); out.append(f'--- sibling {u}\nsituation: {s[:1500]}\ncorrect actions:\n{g}')
    return '\n'.join(out) or '(none)'
def main(smoke=False):
    if smoke:   # FAKE inputs only: no API; checks prompt assembly and output shape
        tid = sorted(V2_ENT)[0]; about = V2_ENT[tid].get('about_tool'); sh, ho = siblings(tid, about)
        g, s = V2.gold_actions(tid); code = '\n\n'.join(tool_code(n) for n in sorted(set(CARDS[tid]['gold']['writes'] or []))[:4])
        p = PW3.format(decision='FAKE', governing='FAKE', whys='- [x] FAKE', scenario='FAKE SCENARIO', gold=g, sibs=sib_block(sh), code=code[:500], agent_tools=[], docs='[FAKE_DOC]\nfake text', feedback='')
        print(len(p), 'chars; shown', sh, 'held out', ho); print(p[-2500:]); return
    import anthropic
    cl = anthropic.Anthropic(); spent = [0.0]; lock = threading.Lock(); out = {}; errs = []; SIB = {}
    M = {}
    for f in ('mech_0.json', 'mech_1.json', 'mech_2.json', 'mech_3.json', 'mech_known.json'): M.update(json.load(open(f'{V2.C}/{f}')))
    todo = [t for t in sorted(M) if t in CARDS and M[t].get('decision')]
    random.Random(1215).shuffle(todo)
    def ask(p, mt):
        with lock:
            if spent[0] > 1.5: return None
        try: r = cl.messages.create(model='claude-haiku-5-5', max_tokens=mt, thinking={'type': 'disabled'}, messages=[{'role': 'user', 'content': p}])
        except Exception as ex:
            with lock: errs.append(str(ex)[:120])
            return None
        with lock: spent[0] += (r.usage.input_tokens + 5 * r.usage.output_tokens) / 1e6
        return ''.join(b.text for b in r.content if getattr(b, 'type', '') == 'text')
    def one(tid):
        m = M[tid]; c = CARDS[tid]; gold, scen = V2.gold_actions(tid)
        req = c['query']['required_documents'] or []; gn = str(m.get('governing') or '').replace('(', '').replace(')', '')
        cit = [i for i in req if any('_'.join(i.replace('(', '').replace(')', '').split('_')[k:]) in gn for k in range(1, len(i.split('_')) - 1))]
        docs = '\n\n'.join(f'[{i}]\n{(V1.doc_text(i) or "")[:3000 if i in cit else 2000]}' for i in (cit + [i for i in req if i not in cit])[:24])
        agent_tools = sorted({r['tool'] for r in MR[tid] if r['tool'] and r['fam'][:2] in ('F1', 'F2', 'F3') and r['tool'] not in USER_TOOLS and ':' not in r['tool']})
        about = collections.Counter(r['tool'] for r in MR[tid] if r['tool']).most_common(1); about = about[0][0] if about else None
        shown, held = siblings(tid, about); sibs = sib_block(shown)
        code = '\n\n'.join(f'[code:{n}]\n{tool_code(n)}' for n in ([about] if about in (c['gold']['writes'] or []) else []) + sorted(set(c['gold']['writes'] or []) - {about}))
        code = code[:15000]
        whys = '\n'.join(f"- [{r['label']}] {r['why']}" for r in m['runs'][:6])
        fb = ''; best = None
        ok = lambda v: v.get('q1') == 'YES' and v.get('q2') == 'YES' and v.get('q3') == 'NO' and v.get('q4') == 'NO'
        for attempt in range(2):
            t = ask(PW3.format(decision=m['decision'], governing=m['governing'], whys=whys, scenario=scen[:3000], gold=gold, sibs=sibs, code=code,
                               agent_tools=agent_tools, docs=docs, feedback=fb), 1800)
            e = V2.parse(t or '')
            if not e or not isinstance(e.get('E'), dict): continue
            t2 = ask(PV3.format(scenario=scen[:3000], gold=gold, doc_id=e['E'].get('doc_id'), doc=cited_text(e['E'].get('doc_id'))[:6000], sibs=sibs,
                                entry=json.dumps({k: e.get(k) for k in ('E', 'D', 'trigger', 'scope')})), 300)
            ver = V2.parse(t2 or '') or {}
            if best is None or ok(ver): best = (e, ver, attempt + 1)
            if ok(ver): break
            fb = f"A checker rejected your previous entry: {ver.get('reason')} Fix this.\n"
        e, ver, att = best if best else ({}, None, 2)
        e.update(id=f'P3_{tid}', kind='policy', source_tasks=[tid], about_tool=about, agent_tools=agent_tools, verifier=ver, attempts=att,
                 siblings_shown=shown, sibling_heldout=held,
                 mechanism=collections.Counter(r['label'] for r in m['runs']).most_common(1)[0][0],
                 evidence_level='L1 (observational census) + source/sibling consistency check')
        e['_support_corpus'] = {'docs': req, 'code_tools': sorted(set(c['gold']['writes'] or [])), 'gold_tasks': [tid] + shown}
        with lock:
            out[tid] = e; json.dump([out[k] for k in sorted(out)], open(X + '/run/mem_policy_v3.json', 'w'), indent=1)
    with ThreadPoolExecutor(8) as ex: list(ex.map(one, todo))
    print(f'v3 entries {len(out)} / {len(todo)}; verifier pass {sum(1 for e in out.values() if (e.get("verifier") or {}).get("q1") == "YES" and e["verifier"].get("q2") == "YES" and e["verifier"].get("q3") == "NO" and e["verifier"].get("q4") == "NO")}; API errors {len(errs)}; spent <= ${spent[0]:.3f}')
if __name__ == '__main__': main(smoke='--smoke' in sys.argv)

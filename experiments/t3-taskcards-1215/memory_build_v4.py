"""Policy memory entries v4 — EXTRACTIVE D (12-15, after v3 NOT improved and same-criteria v2 8/15).
Evidence that drives the change:
  - Blind checks v2 (recal) / v3: when the model writes D in its own words, it keeps adding prohibitions, hard-coding the specifics of
    one task, getting the else-branch wrong, and merging rules, even with more information. Asking it for verbatim support made it
    fabricate quotes (v3 valid count 15/46).
  - Replays v3/v4: J errors are fixed by ACTION-LEVEL content (which tool first, which field value), not by the abstract constraint
    (R-F +.56, J086 +.33; R-Rd = 0, so the content matters, not the wording).
Design:
  (1) A PROGRAM cuts the source task's required docs (cited docs first) and the code of its correct write tools (if-conditions and
      error messages, docstrings removed) into numbered candidate sentences.
  (2) The model only SELECTS 1-3 sentence ids that state the governing rule, and fills an ACTION slot:
      tool (must be a correct write tool of the source task), field + value (the value must appear verbatim in the selected
      sentences, so no customer specifics), or order_before (another correct write tool). It also writes trigger and scope.
  (3) The program ASSEMBLES the entry: E = first selected sentence (verbatim by construction);
      D = "Rule: <selected sentences verbatim>. Action: <tool>[ with <field> = <value>][ before <tool2>]."
Writer sees the same inputs as v2 (failure notes, situation, placeholdered correct actions, docs) + shown siblings (as v3; held-out
sibling for the blind check). No verifier call (it was never evidence).
usage: python memory_build_v4.py [--smoke] -> run/mem_policy_v4.json (Haiku, cap $1.5 after REVIEW_G B1, incremental save)"""
import json, re, os, sys, threading, collections, random
from concurrent.futures import ThreadPoolExecutor
X = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, X)
import memory_build_v2 as V2
import memory_build_v3 as V3
V1 = V2.V1; CARDS = V2.CARDS; MR = V2.MR; USER_TOOLS = V2.USER_TOOLS
norm = lambda s: re.sub(r'\s+', ' ', str(s).translate(str.maketrans({'‘': "'", '’': "'", '“': '"', '”': '"'}))).strip().lower()

def sentences(text):
    out = []
    for line in str(text).split('\n'):
        line = line.strip().lstrip('-*# ').strip()
        if len(line) < 20: continue
        for s in re.split(r'(?<=[.;])\s+(?=[A-Z0-9(])|\s(?=\d\)\s)', line):
            s = s.strip()
            if 20 <= len(s) <= 320: out.append(s)
    return out
def code_sentences(tool):
    out = []
    for l in V3.tool_code(tool, 20000).split('\n'):
        l = l.strip()
        if re.match(r'(if |elif )', l) or 'Error' in l or re.search(r'\b(must|only|cannot|not allowed|required)\b', l, re.I):
            if 12 <= len(l) <= 240: out.append(f'[code:{tool}] {l}')
    return out
def candidates(tid, cit, req, tools, cap=2000):
    """REVIEW_G B1: no effective cap (2000 > any task); order = cited docs, other required docs, tool code."""
    seen, out = set(), []
    srcs = [(d, sentences(V1.doc_text(d) or '')) for d in cit] + [(d, sentences(V1.doc_text(d) or '')) for d in req if d not in cit] + [(f'code:{t}', code_sentences(t)) for t in tools]
    for src, items in srcs:
        for s in items:
            k = norm(s)
            if k in seen: continue
            seen.add(k); out.append({'id': len(out), 'src': src, 'text': s})
    return out[:cap]

PW4 = """You help build a memory for a bank customer-service agent. You do NOT write rules yourself: you SELECT rule sentences that
already exist in the bank's documents or system code, and name the action they imply.

WHAT WENT WRONG in past runs of one task (analyst notes):
decision point: {decision}
per-run notes:
{whys}

THE CUSTOMER'S SITUATION in this task:
{scenario}

THE CORRECT ACTIONS for this task (requestor: tool arguments), in order:
{gold}

OTHER CUSTOMERS (sibling tasks) whose correct actions use the same tool:
{sibs}

CANDIDATE RULE SENTENCES (verbatim from documents [doc id] or system code [code:tool]):
{cands}

CORRECT WRITE TOOLS of this task: {wtools}

Output a JSON object:
{{"rule_ids": [1 to 3 candidate ids whose sentences together state the rule that decides the step that went wrong],
 "action": {{"tool": "<one of the correct write tools>",
            "field": "<argument name the rule decides, or null>",
            "value": "<the value of that field EXACTLY as written in the selected sentences, or null>",
            "before": "<another correct write tool that must come AFTER this one because of the rule, or null>"}},
 "trigger": {{"type": "reply" or "tool", "tool": "<only if type=tool, else null>",
             "cue": "<the situation, as it shows in a new conversation, in which to recall this>"}},
 "scope": {{"applies_when": "<conditions>", "not_when": "<conditions>"}}}}
The selected rule must lead to the correct actions here and must not contradict the sibling customers' correct actions.
No customer names, ids, dates or amounts that belong to this customer. Output only the JSON."""

def assemble(e, cands, gold_writes, gold_calls=None):
    """Program-side assembly + structural checks. Returns (entry fields, problems)."""
    prob = []
    nul = lambda v: None if v is None or str(v).strip().lower() in ('', 'null', 'none') else v   # REVIEW_G B3
    def toint(i):
        try: return int(str(i).strip())
        except Exception: return None
    ids = [i for i in map(toint, e.get('rule_ids') or []) if i is not None and 0 <= i < len(cands)][:3]
    if not ids: prob.append('no valid rule_ids')
    sel = [cands[i] for i in ids]
    a = e.get('action') or {}
    tool, field, value, before = nul(a.get('tool')), nul(a.get('field')), nul(a.get('value')), nul(a.get('before'))
    if tool not in gold_writes: prob.append(f'action.tool not a correct write tool: {tool}')
    if before and before not in gold_writes: prob.append(f'action.before not a correct write tool: {before}')
    if value is not None and not any(norm(value) in norm(c['text']) for c in sel): prob.append(f'value not in selected sentences: {value}')
    # REVIEW_G B2: the action slot must agree with THIS task's correct actions (order, argument name, policy value)
    if gold_calls is not None and tool in gold_writes:
        idx = [i for i, (n, _) in enumerate(gold_calls) if n == tool]
        if before and before in gold_writes:
            jdx = [i for i, (n, _) in enumerate(gold_calls) if n == before]
            if idx and jdx and not min(idx) < max(jdx): prob.append(f'order contradicts correct actions: {tool} before {before}')
        if field:
            gargs = [g for n, g in gold_calls if n == tool and isinstance(g, dict)]
            if gargs and not any(field in g for g in gargs): prob.append(f'field not an argument of {tool} in correct actions: {field}')
            gv = [g.get(field) for g in gargs if field in g]
            if value is not None and gv and not any(str(x).startswith('<') for x in gv) and not any(norm(value) == norm(x) or norm(value) in norm(x) or norm(x) in norm(value) for x in gv):
                prob.append(f'value contradicts correct actions: {field}={value} vs {gv[:2]}')
    act = f'{tool}' + (f' with {field} = {value}' if field and value is not None else '') + (f', before {before}' if before else '')
    rule = ' '.join(f'"{c["text"]}" [{c["src"]}]' for c in sel)
    first = sel[0] if sel else {'src': None, 'text': ''}
    E = {'doc_id': first['src'], 'quote': re.sub(r'^\[code:[^\]]+\]\s*', '', first['text']), 'statement': re.sub(r'^\[code:[^\]]+\]\s*', '', first['text'])}
    D = {'statement': f'Rule: {rule}. Action: {act}.', 'rule_sentences': [c['text'] for c in sel], 'action': a}
    return {'E': E, 'D': D}, prob

def gold_calls_of(tid):
    out = []
    for line in V2.gold_actions(tid)[0].split('\n'):
        m = re.match(r'\w+: (\S+) (.*)$', line)
        if not m: continue
        try: args = json.loads(m.group(2))
        except Exception: args = {}
        out.append((m.group(1), args))
    return out
def build_inputs(tid, M):
    m = M[tid]; c = CARDS[tid]; gold, scen = V2.gold_actions(tid)
    req = c['query']['required_documents'] or []; gn = str(m.get('governing') or '').replace('(', '').replace(')', '')
    cit = [i for i in req if any('_'.join(i.replace('(', '').replace(')', '').split('_')[k:]) in gn for k in range(1, len(i.split('_')) - 1))]
    wt = sorted(set(c['gold']['writes'] or []))
    about = collections.Counter(r['tool'] for r in MR[tid] if r['tool']).most_common(1); about = about[0][0] if about else None
    shown, held = V3.siblings(tid, about)
    cands = candidates(tid, cit, req, wt)
    return dict(m=m, gold=gold, scen=scen, wt=wt, about=about, shown=shown, held=held, cands=cands)

def main(smoke=False):
    M = {}
    for f in ('mech_0.json', 'mech_1.json', 'mech_2.json', 'mech_3.json', 'mech_known.json'): M.update(json.load(open(f'{V2.C}/{f}')))
    todo = [t for t in sorted(M) if t in CARDS and M[t].get('decision') and (CARDS[t]['gold']['writes'] or [])]   # REVIEW_G: tasks without correct writes excluded (reported)
    random.Random(1215).shuffle(todo)
    if smoke:   # FAKE model outputs, no API: candidate extraction + assembly/check logic
        tid = 'task_061'; I = build_inputs(tid, M)
        print(tid, 'candidates', len(I['cands']), 'writes', I['wt']); [print(' ', c['id'], c['src'][:40], '|', c['text'][:110]) for c in I['cands'][:6]]
        tenure = next((c['id'] for c in I['cands'] if '14 days' in c['text']), None)
        fakes = [{'rule_ids': [tenure], 'action': {'tool': 'open_bank_account_4821', 'field': None, 'value': None, 'before': 'close_bank_account_7392'}},
                 {'rule_ids': [tenure], 'action': {'tool': 'open_bank_account_4821', 'field': 'account_class', 'value': 'Platinum Account', 'before': None}},
                 {'rule_ids': [str(tenure)], 'action': {'tool': 'close_bank_account_7392', 'field': 'null', 'value': 'null', 'before': 'open_bank_account_4821'}},
                 {'rule_ids': [999], 'action': {'tool': 'made_up_tool', 'field': None, 'value': None, 'before': None}}]
        for f in fakes:
            ent, prob = assemble(f, I['cands'], I['wt'], gold_calls_of(tid)); print('FAKE ->', prob or 'OK', '|', ent['D']['statement'][:200])
        lens = [len(build_inputs(t, M)['cands']) for t in todo]; print('candidates per task: min', min(lens), 'median', sorted(lens)[len(lens) // 2], 'max', max(lens))
        return
    import anthropic
    cl = anthropic.Anthropic(); spent = [0.0]; lock = threading.Lock(); out = {}; errs = []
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
        I = build_inputs(tid, M); m = I['m']
        whys = '\n'.join(f"- [{r['label']}] {r['why']}" for r in m['runs'][:6])
        cands = '\n'.join(f"{c['id']}. [{c['src']}] {c['text']}" for c in I['cands'])
        t = ask(PW4.format(decision=m['decision'], whys=whys, scenario=I['scen'][:3000], gold=I['gold'], sibs=V3.sib_block(I['shown']),
                           cands=cands, wtools=I['wt']), 900)
        e = V2.parse(t or '') or {}
        if e:
            ent, prob = assemble(e, I['cands'], I['wt'], gold_calls_of(tid))
            e.update(ent)
        else: prob = ['unparsed']
        e.update(id=f'P4_{tid}', kind='policy', source_tasks=[tid], about_tool=I['about'], siblings_shown=I['shown'], sibling_heldout=I['held'],
                 _struct_problems=prob, agent_tools=sorted({r['tool'] for r in MR[tid] if r['tool'] and r['fam'][:2] in ('F1', 'F2', 'F3') and r['tool'] not in USER_TOOLS and ':' not in r['tool']}),
                 evidence_level='L1 (observational census); rule text verbatim by construction')
        with lock:
            out[tid] = e; json.dump([out[k] for k in sorted(out)], open(X + '/run/mem_policy_v4.json', 'w'), indent=1)
    with ThreadPoolExecutor(8) as ex: list(ex.map(one, todo))
    print(f'v4 entries {len(out)} / {len(todo)}; structurally OK {sum(1 for e in out.values() if not e["_struct_problems"])}; API errors {len(errs)}; spent <= ${spent[0]:.3f}')
if __name__ == '__main__': main(smoke='--smoke' in sys.argv)

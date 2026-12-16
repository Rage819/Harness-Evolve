"""Step 2 (environment propositions): automatic extraction of tool preconditions / effects / dependencies from the banking tool code.
Extractor = claude-haiku-5-5 (thinking off). Stage A: one call per write tool (36): tool source (+ helper functions it calls) WITH line
numbers -> JSON preconditions (state-dependent checks only) + effects. Stage B: candidate pairs (X, Y) whose X-effect collections overlap
Y-precondition collections (deterministic prefilter) -> one call per pair: does a successful X make a precondition of Y fail (negative)
or hold (positive)? Outputs run/stageA.json, run/stageB.json. Hard cap $3 (conservative $1/$5 per M). usage: python extract.py [A|B]"""
import json, os, re, sys, threading
from concurrent.futures import ThreadPoolExecutor
import anthropic
X = os.path.dirname(os.path.abspath(__file__))
SRC = '/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau2-bench/src/tau2/domains/banking_knowledge/tools.py'
L = open(SRC).read().split('\n')
DEFS = [(m.group(2), i, len(m.group(1))) for i, l in enumerate(L) for m in [re.match(r'(\s*)def (\w+)\(', l)] if m]
def span(name):
    for k, (n, i, ind) in enumerate(DEFS):
        if n == name:
            j = next((i2 for (_, i2, ind2) in DEFS[k + 1:] if ind2 <= ind), len(L))
            return i, j
def numbered(a, b): return '\n'.join(f'{i + 1:5d}| {L[i]}' for i in range(a, b))
def source(name):
    a, b = span(name); body = '\n'.join(L[a:b]); out = [numbered(a, b)]
    for h in sorted({m for m in re.findall(r'(?:self\.)?(\w+)\(', body)} & {n for n, _, _ in DEFS} - {name}):
        ha, hb = span(h)
        if not (a <= ha < b) and hb - ha < 150: out.append(f'# helper {h}\n' + numbered(ha, hb))
    return '\n\n'.join(out)
WRITE = json.load(open(X + '/gold/sample.json'))['write_tools']
PA = """Shared helpers used by all tools (defined elsewhere): add_to_db(table, record_id, record, db) returns False (and writes
nothing) if a record with that id already exists or the table does not exist; query_db(table, ...) reads records; get_now() returns the
fixed current date.
Below is the Python source of one tool of a simulated bank's back-end (with line numbers), plus helper functions it calls.
List, as JSON only:
{{"preconditions": [{{"lines": [<line of the condition>, <line of the error/refusal return>], "reads": ["<collection>.<field>", ...],
   "condition": "<when the call fails, in words>", "category": "existence|status|temporal|count_limit|balance|pending_item|other"}}],
  "effects": [{{"line": <line>, "var": "<collection>.<field>", "change": "<new value / append / delete, in words>"}}]}}
preconditions = every check that can make the call fail, refuse or return an error DEPENDING ON THE DATABASE STATE (existence or
ownership of records, statuses, dates or ages, counts or limits, pending items, balances, flags, states of other records). Do NOT list
pure argument validation that does not read the database (missing parameters, enum or format checks).
effects = every write to the database when the call succeeds. Use the collection names as they appear in the code.

Tool: {name}
{src}"""
PB = """Two tools of a simulated bank's back-end. X's effects on the database and Y's state preconditions are listed below (extracted from code).
Question: can a SUCCESSFUL call of X change the database so that
 (negative) a precondition of Y that held before X now fails, or
 (positive) a precondition of Y that failed before X now holds?
Answer as JSON only: {{"negative": [{{"y_precondition": <index>, "condition": "<when, in words>"}}], "positive": [{{"y_precondition": <index>, "condition": "..."}}]}}
(empty lists if none). Only count a dependency if the effect really changes a variable the precondition reads in the stated direction.

X = {x}
X effects: {xe}

Y = {y}
Y preconditions (index: condition [reads]):
{yp}"""
def price(i, o): return i * 1e-6 + o * 5e-6
def call(cl, p, spent, lock, mt=1500, tries=2):
    for _ in range(tries):   # REVIEW S: retry once if truncated / unparsed
        with lock:
            if spent[0] > 3.0: return None
        r = cl.messages.create(model='claude-haiku-5-5', max_tokens=mt, thinking={'type': 'disabled'}, messages=[{'role': 'user', 'content': p}])
        t = ''.join(b.text for b in r.content if getattr(b, 'type', '') == 'text')
        with lock: spent[0] += price(r.usage.input_tokens, r.usage.output_tokens)
        m = re.search(r'\{.*\}', t, re.S)
        try:
            o = json.loads(m.group(0)); o['_stop'] = r.stop_reason; return o
        except Exception: continue
    return {'_unparsed': t, '_stop': r.stop_reason}
DM = '/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau2-bench/src/tau2/domains/banking_knowledge/data_model.py'
TABLES = set(re.findall(r'^\s{4}(\w+): DatabaseTable', open(DM).read(), re.M))
def coll(v):
    """REVIEW B3: map an extracted variable to the set of real DB tables (data_model.py). Strips self./db. prefixes; exact name, then
    plural, then substring match; unmapped -> {'*'} (wildcard: the pair is kept for Stage B)."""
    t = re.sub(r'^(self\.)?(db\.)?', '', v.strip().lower()); t = re.split(r'[.\[\s(]', t)[0]
    if t in TABLES: return {t}
    if t + 's' in TABLES: return {t + 's'}
    sub = {x for x in TABLES if t and (t in x or t.rstrip('s') in x)}
    return sub or {'*'}
def colls(vs):
    out = set()
    for v in vs: out |= coll(v)
    return out
if __name__ == '__main__':
    cl = anthropic.Anthropic(api_key=os.environ['ANTHROPIC_API_KEY'], base_url='https://api.anthropic.com', max_retries=3, timeout=180)
    spent = [0.0]; lock = threading.Lock()
    if sys.argv[1] == 'A':
        out = {}
        def one(n): out[n] = call(cl, PA.format(name=n, src=source(n)), spent, lock, 6000)
        with ThreadPoolExecutor(8) as ex: list(ex.map(one, WRITE))
        json.dump(out, open(X + '/run/stageA.json', 'w'), indent=1)
    else:
        A = json.load(open(X + '/run/stageA.json')); pairs = []
        for x in WRITE:
            ec = colls(e.get('var', '') for e in (A[x] or {}).get('effects', []))
            for y in WRITE:   # REVIEW B1: self pairs (X == Y) kept
                pc = colls(v for p in (A[y] or {}).get('preconditions', []) for v in p.get('reads', []))
                if (ec & pc) or ('*' in ec and pc) or ('*' in pc and ec): pairs.append((x, y))
        out = {}
        def one(xy):
            x, y = xy; P = A[y]['preconditions']
            out[f'{x}|{y}'] = call(cl, PB.format(x=x, xe=json.dumps(A[x]['effects']), y=y,
                yp='\n'.join(f"{i}: {p.get('condition')} {p.get('reads')}" for i, p in enumerate(P))), spent, lock, 800)
        with ThreadPoolExecutor(8) as ex: list(ex.map(one, pairs))
        json.dump(dict(pairs=len(pairs), out=out), open(X + '/run/stageB.json', 'w'), indent=1)
    print(f'stage {sys.argv[1]} done, spent <= ${spent[0]:.3f}')

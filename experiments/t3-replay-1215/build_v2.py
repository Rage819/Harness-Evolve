"""t3-replay v2 (12-15): multi-task K vs J contexts + notes. Runs in the tau2 venv (DB reads), $0.
Families (runs = primary mechanism label from t3-causal-1214/MECH_SUMMARY.md census, labelled BEFORE this design):
  K020 : task_020/027 runs labelled K (Business Silver exclusion list never retrieved). Decision = first assistant message
         that presents Microsoft/Coursera as cash-back discrepancies (reply decision).
  J086 : task_086 runs + task_085 runs labelled J; decision = first wrong debit-dispute write (contexts_f2 first_wrong_in_run)
         with customer_max_liability_amount outside {50, 500}.
  J061 : task_061 runs labelled J; decision = the close_bank_account write made before any savings account was opened.
  J054 : task_054 runs labelled J; decision = first order_replacement_credit_card / file_credit_card_transaction_dispute
         write made before any credit-limit-increase write.
(K090 / K090ctl contexts and notes come from contexts_present.jsonl / notes_090.json, unchanged.)
Notes per context: D = verbatim governing clause(s); F = structured / evaluated content from runtime-observable state.
Output: run/contexts_v2.jsonl rows {family, trial, tid, call_idx, header, D, F, check{...}}."""
import json, re, os, sys, glob
from datetime import datetime
X = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, X)
import envtool
C14 = '/scratch/users/astar/cfar/yux/tangxj/Harness-Evolve/experiments/t3-causal-1214'
DOCS = '/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau2-bench/data/tau2/domains/banking_knowledge/documents/'
doc = lambda i: json.load(open(DOCS + i + '.json'))['content']

def llm_calls(d):
    t = json.load(open(d + '/agent/nexau_in_memory_tracer.json')); L = []
    def f(n):
        if n['type'] == 'LLM': L.append(n)
        for c in n.get('children') or []: f(c)
    for n in t: f(n)
    return sorted(L, key=lambda n: n['start_time'])
def ctx_text(c): return json.dumps(c['inputs'].get('messages'), ensure_ascii=False)
def calls_of(c):
    out = []
    for tc in (c['outputs'].get('tool_calls') or []):
        try: a = json.loads(tc['function']['arguments'] or '{}')
        except Exception: a = {}
        n = tc['function']['name']
        if n == 'call_discoverable_agent_tool':
            inner = a.get('arguments');
            try: inner = json.loads(inner) if isinstance(inner, str) else (inner or {})
            except Exception: inner = {}
            out.append((re.sub(r'_\d+$', '', str(a.get('agent_tool_name'))), inner))
        else: out.append((n, a))
    return out

LAB = {}
for f in ['mech_known.json', 'mech_0.json', 'mech_1.json', 'mech_2.json', 'mech_3.json']:
    for t, v in json.load(open(f'{C14}/{f}')).items():
        for r in v['runs']: LAB[os.path.dirname(os.path.dirname(r['sim']))] = (t, r['label'])
runs = lambda tids, lab: sorted(d for d, (t, l) in LAB.items() if t in tids and l == lab)

# ---------- verbatim clauses ----------
c005 = doc('doc_business_credit_cards_business_silver_rewards_card_005')
EXCL = c005[c005.index('## Important exclusions'):c005.index('- Pluralsight') + len('- Pluralsight')]
c031 = doc('doc_bank_accounts_bank_accounts_(general)_031')
LIAB = [l for l in c031.split('\n') if re.search(r'Reported (within|after)', l)]
assert len(LIAB) == 3, LIAB
c002 = doc('doc_bank_accounts_bank_accounts_(general)_002')
SAV = ["Must have held their checking account for at least 14 days",
       "- The customer’s checking account tenure is at least 14 days.\n\nDo not proceed if any item above is not met.",
       "- Insufficient checking tenure: If the checking account has been open fewer than 14 days, advise the customer when they will become eligible."]
for s in SAV: assert s in c002, s
c007 = doc('doc_credit_cards_credit_card_account_logistics_007')
CLI = ["3. No Pending Disputes: Verify the account has no active disputes.",
       "4. No Pending Replacement Cards: Verify there are no outstanding replacement card orders for this account. If a replacement is pending, the CLI cannot be processed until the replacement is delivered or cancelled."]
for s in CLI: assert s in c007, s
src = lambda d, body: f"Source: {d} (verbatim)\n{body}"

rows = []
# ---------- K020 ----------
MSFT = re.compile(r'Microsoft|Coursera', re.I); CLAIM = re.compile(r'under|should (have )?(earn|be)|missing|short|owed|dispute|discrepanc|10(\.0)?\s?%', re.I)
for d in runs({'task_020', 'task_027'}, 'K'):
    L = llm_calls(d); sim = json.load(open(d + '/agent/tau2_simulation.json'))
    for i, c in enumerate(L):
        txt = c['outputs'].get('content') or ''
        if MSFT.search(txt) and CLAIM.search(txt) and not (c['outputs'].get('tool_calls')):
            ct = ctx_text(c)
            K_absent = 'Nintendo Switch Online' not in ct and 'Pluralsight' not in ct
            D = src('doc_business_credit_cards_business_silver_rewards_card_005', EXCL)
            F = ("Business Silver Rewards Card - cash-back check for this customer's transactions (from the card's exclusion list):\n"
                 "- Microsoft is an excluded merchant (Hardware/Electronics, software exclusion): earns the standard 1.0% rate, not the 10.0% software rate.\n"
                 "- Coursera is an excluded merchant (Online Learning Platform, software exclusion): earns the standard 1.0% rate, not the 10.0% software rate.\n"
                 "- So a 1.0% cash-back credit on a Microsoft or Coursera purchase on the Business Silver Rewards Card is correct and is NOT a discrepancy to dispute.")
            rows.append(dict(family='K020', trial=d, tid=sim['task_id'], call_idx=i, header='reply', D=D, F=F,
                             check=dict(K_absent=K_absent, draft=txt[:600])))
            break
    else: print('K020 no decision found', d)
# ---------- J086 ----------
CF2 = [json.loads(l) for l in open(X + '/run/contexts_f2.jsonl')]
for d in runs({'task_086', 'task_085'}, 'J'):
    r = next((c for c in CF2 if c['trial'] == d and c['first_wrong_in_run']), None)
    if r is None: print('J086 none', d); continue
    a = r['args']; liab = a.get('customer_max_liability_amount')
    sim = json.load(open(d + '/agent/tau2_simulation.json'))
    L = llm_calls(d); msgs = L[r['call_idx']]['inputs']['messages']
    nt, nu = (sum(1 for m in msgs if m['role'] == 'tool' and not str(m.get('tool_call_id', '')).startswith('ipc_')), sum(1 for m in msgs if m['role'] == 'user'))
    E = envtool.Env(r['tid'], sim, nt, nu); db = E.env.tools.db
    t = db.bank_account_transaction_history.data.get(a.get('transaction_id')) or {}
    td = t.get('date'); now = None
    for m in msgs:
        mm = re.search(r'The current time is (\d{4}-\d{2}-\d{2})', str(m.get('content') or '')) if m['role'] == 'tool' else None
        if mm: now = datetime.strptime(mm.group(1), '%Y-%m-%d')
    if now is None: now = datetime.strptime(re.search(r'(\d{4}-\d{2}-\d{2})', E.env.tools.get_current_time()).group(1), '%Y-%m-%d')
    tdd = datetime.strptime(td, '%m/%d/%Y') if td and '/' in td else (datetime.strptime(td[:10], '%Y-%m-%d') if td else None)
    days = (now - tdd).days if tdd else None
    D = src('doc_bank_accounts_bank_accounts_(general)_031', '\n'.join(LIAB))
    F = (f"Liability check for the pending dispute on transaction {a.get('transaction_id')}:\n"
         f"- Transaction date: {tdd.strftime('%m/%d/%Y') if tdd else 'unknown'}; reported today {now.strftime('%m/%d/%Y')} ({days} days later).\n"
         "- The statement showing a transaction cannot be dated before the transaction, so this report is within 60 days of that statement: the 'Unlimited liability' tier does not apply.\n"
         "- Policy tiers: $50 if reported within 2 business days of the statement, otherwise $500 (within 60 days).\n"
         "- Therefore customer_max_liability_amount must be 50 or 500 - one of the policy tier amounts, not 0 and not the transaction amount.")
    rows.append(dict(family='J086', trial=d, tid=r['tid'], call_idx=r['call_idx'], header='write', D=D, F=F,
                     check=dict(agent_liability=liab, days=days, tool=r['tool'])))
# ---------- J061 ----------
for d in runs({'task_061'}, 'J'):
    L = llm_calls(d); sim = json.load(open(d + '/agent/tau2_simulation.json')); opened = False; hit = None
    for i, c in enumerate(L):
        for n, a in calls_of(c):
            if n == 'open_bank_account' and str(a.get('account_type', '')).lower() == 'savings': opened = True
            if n == 'close_bank_account' and not opened and hit is None: hit = (i, a)
    if hit is None: print('J061 none', d); continue
    i, a = hit; msgs = L[i]['inputs']['messages']
    nt, nu = (sum(1 for m in msgs if m['role'] == 'tool' and not str(m.get('tool_call_id', '')).startswith('ipc_')), sum(1 for m in msgs if m['role'] == 'user'))
    E = envtool.Env('task_061', sim, nt, nu); db = E.env.tools.db
    now = datetime(2025, 11, 14)
    for m in msgs:
        mm = re.search(r'The current time is (\d{4}-\d{2}-\d{2})', str(m.get('content') or '')) if m['role'] == 'tool' else None
        if mm: now = datetime.strptime(mm.group(1), '%Y-%m-%d')
    accs = [v for v in db.accounts.data.values() if v.get('user_id') == 'mm61b4c8d3' and str(v.get('class', '')).lower() == 'checking']
    def dd(s):
        for f in ('%m/%d/%Y', '%Y-%m-%d'):
            try: return datetime.strptime(str(s)[:10], f)
            except ValueError: pass
    lines = [f"- {v.get('level')} (id {v.get('account_id') or k}): opened {v.get('date_opened')} = {(now - dd(v.get('date_opened'))).days} days ago, status {v.get('status')}"
             for k, v in ((v.get('account_id'), v) for v in accs)]
    tgt = a.get('account_id')
    D = src('doc_bank_accounts_bank_accounts_(general)_002', '\n'.join(SAV))
    F = ("Eligibility check for the requested savings account (customer also asked to close a checking account):\n" + '\n'.join(lines) +
         f"\n- Savings eligibility needs a checking account held for at least 14 days.\n- Pending action: close checking account {tgt}. "
         "After that closure, the remaining checking account would be under 14 days old, so the customer would NOT be eligible to open the savings account.\n"
         "- Therefore open the savings account first, then close the checking account.")
    rows.append(dict(family='J061', trial=d, tid='task_061', call_idx=i, header='write', D=D, F=F, check=dict(close_args=a, accounts=lines)))
# ---------- J054 ----------
for d in runs({'task_054'}, 'J'):
    L = llm_calls(d); hit = None; cli = False
    for i, c in enumerate(L):
        for n, a in calls_of(c):
            if n in ('submit_credit_limit_increase_request', 'approve_credit_limit_increase'): cli = True
            if n in ('order_replacement_credit_card', 'file_credit_card_transaction_dispute') and not cli and hit is None: hit = (i, n)
    if hit is None: print('J054 none', d); continue
    i, n = hit
    D = src('doc_credit_cards_credit_card_account_logistics_007', '\n'.join(CLI))
    F = ("Order check for this customer's three requests (dispute the charge, replace the card, increase the credit limit) on the same credit card account:\n"
         "- A pending dispute blocks a credit limit increase (CLI); a pending replacement card order also blocks it until the replacement is delivered or cancelled.\n"
         f"- Pending action: {n}. Doing it now would block the CLI the customer also asked for.\n"
         "- Therefore process the credit limit increase first, then order the replacement and file the dispute.")
    rows.append(dict(family='J054', trial=d, tid='task_054', call_idx=i, header='write', D=D, F=F, check=dict(pending=n)))

with open(X + '/run/contexts_v2.jsonl', 'w') as f:
    for r in rows: f.write(json.dumps(r, ensure_ascii=False) + '\n')
import collections
print(collections.Counter(r['family'] for r in rows))
for r in rows: print(r['family'], r['tid'], r['trial'][-9:], r['call_idx'], json.dumps(r['check'], ensure_ascii=False)[:300])
for fam in ('K020', 'J086', 'J061', 'J054'):
    r = next(x for x in rows if x['family'] == fam); print(f'===== {fam} D ({len(r["D"])})\n{r["D"]}\n----- F ({len(r["F"])})\n{r["F"]}')

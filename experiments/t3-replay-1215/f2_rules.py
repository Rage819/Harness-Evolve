"""F2 environment model: policy rules as code for three tau3 banking_knowledge dispute-form fields (12-15, Claude).

compute(field, tid, env, ctx_msgs, agent_args) -> (value | None, expl)
  field      : 'provisional_credit_eligible' (debit), 'eligible_for_provisional_credit' (credit),
               'customer_max_liability_amount' (debit)
  env        : envtool.Env (or its .env) restored to the decision point; DB read = runtime state
  ctx_msgs   : tracer context messages (OpenAI format) of the decision call; used only for get_current_time
  agent_args : the args the agent is about to send (normalised lowercase strings ok)
Inputs are runtime-observable only (DB at decision point, agent args, policy docs). Never gold.
expl = {rule: [{doc, text}], facts: {name: [value, source]}, decision, abstain_reason?}
Readings fixed in F2_RULES.md before scoring. Runs in the tau2 venv (needs the DB objects only)."""
import json, re
from datetime import datetime, timedelta
from pathlib import Path

DOCDIR = Path('/home/users/astar/cfar/yux/data/harness-evolve/benchmarks/tau2-bench/data/tau2/domains/banking_knowledge/documents')
D031 = 'doc_bank_accounts_bank_accounts_(general)_031'
D032 = 'doc_bank_accounts_bank_accounts_(general)_032'
D033 = 'doc_bank_accounts_bank_accounts_(general)_033'
C015 = 'doc_credit_cards_credit_cards_(general)_015'

# verbatim clauses (checked against the doc files at import)
Q = {
 'liab_50': (D031, "Reported within 2 business days of statement: Maximum liability $50"),
 'liab_500': (D031, "Reported within 60 days of statement: Maximum liability $500"),
 'liab_unl': (D031, "Reported after 60 days: Unlimited liability - customer may not recover funds"),
 'pc_timely': (D032, "**Timely Reporting**: Customer reported the unauthorized transaction within 60 days of the statement date showing the transaction"),
 'pc_cat': (D032, "**Dispute Category**: The dispute is for one of these categories:\n   - 'unauthorized_transaction'\n   - 'card_present_fraud'\n   - 'card_not_present_fraud'\n   - 'atm_cash_discrepancy'\n   - 'duplicate_charge'"),
 'pc_ws': (D032, "**Written Statement**: Customer has provided a written statement describing the unauthorized transaction"),
 'pc_acct': (D032, "**Account Standing**: The checking account is in OPEN status with no holds or restrictions"),
 'pc_all': (D032, "**Provisional Credit is REQUIRED when ALL of these conditions are met:**"),
 'pcn_cat': (D032, "The dispute category is:\n   - 'goods_services_not_received'\n   - 'recurring_charge_after_cancellation'\n   - 'atm_deposit_not_credited'\n   - 'incorrect_amount'"),
 'pcn_merchant': (D032, "Customer has not contacted merchant first (for non-fraud disputes)"),
 'pcn_pin': (D032, "Customer shared their PIN voluntarily (pin_compromised = 'yes_shared')"),
 'pcn_new_cnp': (D032, "Account is less than 30 days old AND the dispute is for a card-not-present transaction"),
 'atm_3p': (D033, "Provisional credit is still required within 10 business days"),
 'atm_rho': (D033, "If discrepancy confirmed, provisional credit is issued immediately (no waiting period)"),
 'cc_all': (C015, "Customer is ELIGIBLE for provisional credit if ALL of the following are true:"),
 'cc_age': (C015, "Account Standing: The customer's credit card account has been open for at least 60 days"),
 'cc_reason': (C015, "Dispute Reason Category: The dispute reason is one of the following:\n   - 'unauthorized_fraudulent_charge'\n   - 'duplicate_charge'\n   - 'goods_services_not_received' (only if purchase was made more than 30 days ago)"),
 'cc_amt': (C015, "Dispute Amount: The transaction amount must be at least $25.00 and must not exceed the card's maximum provisional credit limit based on card tier"),
 'cc_prev': (C015, "Previous Disputes: The customer has not filed more than 2 disputes in the past 12 months"),
 'cc_merchant': (C015, "Contacted Merchant: For non-fraud disputes (anything other than 'unauthorized_fraudulent_charge'), the customer must have attempted to resolve with the merchant first"),
}
_DOCS = {}
def _doc(i):
    if i not in _DOCS: _DOCS[i] = json.load(open(DOCDIR / f'{i}.json'))['content']
    return _DOCS[i]
for _k, (_d, _t) in Q.items(): assert _t in _doc(_d), f'quote {_k} not verbatim in {_d}'
def clause(k): d, t = Q[k]; return {'doc': d, 'text': t}

# doc 015 tier table (verbatim list -> map)
TIER_MAX = {}
for _line in re.findall(r"- (\w+) Tier \(([^)]*)\): Maximum \$([\d.]+)", _doc(C015)):
    for _card in _line[1].split(','): TIER_MAX[_card.strip().lower()] = (_line[0], float(_line[2]))
DEBIT_REQ_CATS = {'unauthorized_transaction', 'card_present_fraud', 'card_not_present_fraud', 'atm_cash_discrepancy', 'duplicate_charge'}
DEBIT_NOTREQ_CATS = {'goods_services_not_received', 'recurring_charge_after_cancellation', 'atm_deposit_not_credited', 'incorrect_amount'}
DEBIT_FRAUD_CATS = {'unauthorized_transaction', 'card_present_fraud', 'card_not_present_fraud'}  # = tool code is_fraud_category
CC_REASONS = {'unauthorized_fraudulent_charge', 'duplicate_charge', 'goods_services_not_received'}

def _b(v):
    if isinstance(v, bool): return v
    s = str(v).strip().lower()
    return True if s in ('true', '1', 'yes') else False if s in ('false', '0', 'no') else None
def _d(s):
    s = str(s or '').strip()
    for x in (s, s.split(' ')[0]):
        for f in ('%m/%d/%Y', '%Y-%m-%d'):
            try: return datetime.strptime(x, f)
            except ValueError: pass
    return None
def _money(v):
    try: return float(str(v).replace('$', '').replace(',', ''))
    except Exception: return None
def _bdays_after(d, n):
    """date n business days (Mon-Fri) after d. Holidays ignored: a holiday can only lengthen the window."""
    x, k = d, 0
    while k < n:
        x += timedelta(days=1)
        if x.weekday() < 5: k += 1
    return x

def _tools(env):
    e = getattr(env, 'env', env)
    return e.tools
def _now(env, ctx_msgs):
    for m in ctx_msgs or []:
        if m.get('role') == 'tool':
            mm = re.search(r'The current time is (\d{4}-\d{2}-\d{2})', str(m.get('content') or ''))
            if mm: return datetime.strptime(mm.group(1), '%Y-%m-%d'), 'get_current_time result in context'
    s = _tools(env).get_current_time()
    return datetime.strptime(re.search(r'(\d{4}-\d{2}-\d{2})', s).group(1), '%Y-%m-%d'), 'get_current_time (env read)'

def _out(value, rules, facts, decision, abstain=None):
    e = {'rule': [clause(k) for k in rules], 'facts': facts, 'decision': decision}
    if abstain: e['abstain_reason'] = abstain
    return (value, e)

# ---------------------------------------------------------------- debit
def _debit_txn(db, a):
    tid = a.get('transaction_id'); t = db.bank_account_transaction_history.data.get(tid)
    if t is None:
        t = next((v for v in db.bank_account_transaction_history.data.values() if v.get('transaction_id') == tid), None)
    return tid, t

def debit_provisional(env, ctx_msgs, a, reading='A'):
    db = _tools(env).db; facts = {}
    now, nsrc = _now(env, ctx_msgs); facts['today'] = [now.strftime('%m/%d/%Y'), nsrc]
    cat = str(a.get('dispute_category') or '').lower(); facts['dispute_category'] = [cat, 'agent arg']
    acc = db.accounts.data.get(a.get('account_id'))
    if acc is None: return _out(None, [], facts, 'abstain', f"account {a.get('account_id')} not in DB")
    facts['account_status'] = [acc.get('status'), f"DB accounts[{a.get('account_id')}]"]
    od = _d(acc.get('date_opened')); age = (now - od).days if od else None
    facts['account_age_days'] = [age, 'DB accounts.date_opened']
    tid, t = _debit_txn(db, a)
    if t is not None: td, tsrc = _d(t.get('date')), f'DB bank_account_transaction_history[{tid}].date'
    else: td, tsrc = _d(a.get('transaction_date')), 'agent arg transaction_date (txn not in DB)'
    facts['transaction_date'] = [td.strftime('%m/%d/%Y') if td else None, tsrc]
    pin = str(a.get('pin_compromised') or '').lower(); facts['pin_compromised'] = [pin, 'agent arg']
    ttype = str(a.get('transaction_type') or '').lower(); facts['transaction_type'] = [ttype, 'agent arg']
    cm = _b(a.get('contacted_merchant')); facts['contacted_merchant'] = [cm, 'agent arg']
    ws = _b(a.get('written_statement_provided')); facts['written_statement_provided'] = [ws, 'agent arg']
    # NOT REQUIRED clauses (exceptions)
    if cat in DEBIT_NOTREQ_CATS: return _out(False, ['pcn_cat'], facts, 'not eligible: category in NOT REQUIRED list')
    if pin == 'yes_shared': return _out(False, ['pcn_pin'], facts, 'not eligible: PIN shared voluntarily')
    cnp = ttype == 'online_purchase' or cat == 'card_not_present_fraud'
    if age is not None and age < 30 and cnp: return _out(False, ['pcn_new_cnp'], facts, 'not eligible: account < 30 days and card-not-present')
    nonfraud = cat not in DEBIT_FRAUD_CATS
    merchant_applies = nonfraud and cat != 'atm_cash_discrepancy' and (reading == 'A' or cat not in DEBIT_REQ_CATS)
    if merchant_applies and cm is False:
        return _out(False, ['pcn_merchant'], facts, 'not eligible: non-fraud dispute and customer has not contacted merchant')
    # REQUIRED (ALL)
    if cat not in DEBIT_REQ_CATS: return _out(None, ['pc_cat'], facts, 'abstain', f'category {cat!r} in neither list')
    if td is None: return _out(None, ['pc_timely'], facts, 'abstain', 'transaction date unknown')
    if (now - td).days > 60:
        return _out(None, ['pc_timely'], facts, 'abstain', 'transaction > 60 days before today; statement date not observable, timeliness undecidable')
    facts['days_since_transaction'] = [(now - td).days, 'today - transaction_date (statement date >= transaction date, so <=60 implies within 60 days of statement)']
    if ws is not True: return _out(False, ['pc_all', 'pc_ws'], facts, 'not eligible: no written statement')
    if str(acc.get('status', '')).upper() != 'OPEN' or any(acc.get(k) for k in ('holds', 'hold', 'restrictions', 'restricted', 'frozen')):
        return _out(False, ['pc_all', 'pc_acct'], facts, 'not eligible: account not OPEN or has holds/restrictions')
    rules = ['pc_all', 'pc_timely', 'pc_cat', 'pc_ws', 'pc_acct'] + (['atm_3p', 'atm_rho'] if cat == 'atm_cash_discrepancy' else [])
    return _out(True, rules, facts, 'eligible: all REQUIRED conditions met, no NOT REQUIRED clause applies')

def debit_liability(env, ctx_msgs, a):
    db = _tools(env).db; facts = {}
    now, nsrc = _now(env, ctx_msgs); facts['report_date'] = [now.strftime('%m/%d/%Y'), nsrc + ' (dispute reported today)']
    tid, t = _debit_txn(db, a)
    if t is not None: td, tsrc = _d(t.get('date')), f'DB bank_account_transaction_history[{tid}].date'
    else: td, tsrc = _d(a.get('transaction_date')), 'agent arg transaction_date (txn not in DB)'
    facts['transaction_date'] = [td.strftime('%m/%d/%Y') if td else None, tsrc]
    facts['statement_date'] = [None, 'not in DB (no statement table/field) and no tool returns it']
    if td is None: return _out(None, ['liab_50', 'liab_500', 'liab_unl'], facts, 'abstain', 'transaction date unknown')
    lim = _bdays_after(td, 2)
    if now <= lim:
        return _out(50, ['liab_50'], facts, '$50: reported within 2 business days of the transaction; the statement showing it cannot be earlier than the transaction, so also within 2 business days of statement')
    within60 = (now - td).days <= 60
    return _out(None, ['liab_50', 'liab_500', 'liab_unl'], facts, 'abstain',
                'tier depends on the statement date, which is not observable' +
                ('; bound: reported <=60 days after transaction (hence after statement), so $50 or $500, not unlimited' if within60 else ''))

# ---------------------------------------------------------------- credit
def credit_provisional(env, ctx_msgs, a):
    db = _tools(env).db; facts = {}
    now, nsrc = _now(env, ctx_msgs); facts['today'] = [now.strftime('%m/%d/%Y'), nsrc]
    reason = str(a.get('dispute_reason') or '').lower(); facts['dispute_reason'] = [reason, 'agent arg']
    cm = _b(a.get('contacted_merchant')); facts['contacted_merchant'] = [cm, 'agent arg']
    uid = a.get('user_id'); tid = a.get('transaction_id')
    t = db.credit_card_transaction_history.data.get(tid) or next((v for v in db.credit_card_transaction_history.data.values() if v.get('transaction_id') == tid), None)
    if t is None: return _out(None, [], facts, 'abstain', f'transaction {tid} not in DB')
    amt, td = _money(t.get('transaction_amount')), _d(t.get('transaction_date'))
    facts['transaction_amount'] = [amt, f'DB credit_card_transaction_history[{tid}]']
    facts['purchase_date'] = [t.get('transaction_date'), f'DB credit_card_transaction_history[{tid}]']
    accs = {k: v for k, v in db.credit_card_accounts.data.items() if v.get('user_id') == (uid or t.get('user_id'))}
    acc = accs.get(t.get('credit_card_account_id'))
    if acc is None:
        m = [v for v in accs.values() if str(v.get('card_type', '')).lower() == str(t.get('credit_card_type', '')).lower()]
        acc = m[0] if len(m) == 1 else None
    if acc is None: return _out(None, [], facts, 'abstain', 'card account of the transaction not identifiable in DB')
    ctype = str(acc.get('card_type', '')); facts['card_type'] = [ctype, f"DB credit_card_accounts[{acc.get('account_id')}]"]
    od = _d(acc.get('date_of_account_open')); age = (now - od).days if od else None
    facts['card_account_age_days'] = [age, 'DB credit_card_accounts.date_of_account_open']
    key = ctype.lower(); tier = TIER_MAX.get(key) or TIER_MAX.get(key + ' card') or TIER_MAX.get(re.sub(r' card$', '', key))
    if tier is None: return _out(None, ['cc_amt'], facts, 'abstain', f'card type {ctype!r} not in tier table')
    facts['tier_max'] = [tier[1], f'{C015} tier table ({tier[0]} Tier)']
    prev = []
    for v in db.transaction_disputes.data.values():
        if v.get('user_id') != (uid or t.get('user_id')) or v.get('transaction_id') == tid: continue
        sd = _d(v.get('submitted_at'))
        if sd is None or (now - sd).days <= 365: prev.append(v.get('transaction_id'))
    facts['disputes_past_12m'] = [len(prev), 'DB transaction_disputes for user at decision time (incl. ones filed earlier in this conversation)']
    fails = []
    if age is None or age < 60: fails.append(('cc_age', 'account open < 60 days'))
    if reason not in CC_REASONS: fails.append(('cc_reason', 'dispute reason not in eligible list'))
    elif reason == 'goods_services_not_received' and td is not None and (now - td).days <= 30:
        fails.append(('cc_reason', 'goods_services_not_received with purchase within last 30 days'))
    if amt is None or amt < 25 or amt > tier[1]: fails.append(('cc_amt', 'amount < $25 or above tier maximum'))
    if len(prev) > 2: fails.append(('cc_prev', 'more than 2 disputes filed in past 12 months'))
    if reason != 'unauthorized_fraudulent_charge' and cm is not True: fails.append(('cc_merchant', 'non-fraud dispute and merchant not contacted'))
    if fails:
        return _out(False, ['cc_all'] + [k for k, _ in fails], facts, 'not eligible: ' + '; '.join(r for _, r in fails))
    return _out(True, ['cc_all', 'cc_age', 'cc_reason', 'cc_amt', 'cc_prev', 'cc_merchant'], facts, 'eligible: all five conditions true')

def compute(field, tid, env, ctx_msgs, agent_args, reading='A'):
    a = {k: v for k, v in (agent_args or {}).items()}
    if field == 'provisional_credit_eligible': return debit_provisional(env, ctx_msgs, a, reading)
    if field == 'eligible_for_provisional_credit': return credit_provisional(env, ctx_msgs, a)
    if field == 'customer_max_liability_amount': return debit_liability(env, ctx_msgs, a)
    raise ValueError(field)

# F2 rules: policy-as-code for three dispute-form fields (τ³ banking_knowledge)

Code: `f2_rules.py` (`compute(field, tid, env, ctx_msgs, agent_args, reading='A')`), check: `f2_rules_check.py` → `run/f2_rules_check.txt`.
Inputs are runtime-only: tau2 DB at the decision point (envtool.Env), the args the agent is about to send, the current
time (`get_current_time`, fixed 2025-11-14), and the policy docs. Gold is used only by the check script for scoring.
All quoted clauses are asserted verbatim against the doc files at import time.

## Governing clauses (verbatim)

**Debit liability** — `doc_bank_accounts_bank_accounts_(general)_031` (same tiers restated in _036 and _037):
> - Reported within 2 business days of statement: Maximum liability $50
> - Reported within 60 days of statement: Maximum liability $500
> - Reported after 60 days: Unlimited liability - customer may not recover funds

Tool schema: "customer_max_liability_amount (number): The maximum dollar amount the customer could be liable for based on Regulation E reporting timing rules and the disputed amount. Use -1 for unlimited liability."

**Debit provisional credit** — `doc_bank_accounts_bank_accounts_(general)_032`:
> **Provisional Credit is REQUIRED when ALL of these conditions are met:**
> 1. **Timely Reporting**: Customer reported the unauthorized transaction within 60 days of the statement date showing the transaction
> 2. **Dispute Category**: The dispute is for one of these categories: 'unauthorized_transaction', 'card_present_fraud', 'card_not_present_fraud', 'atm_cash_discrepancy', 'duplicate_charge'
> 3. **Written Statement**: Customer has provided a written statement describing the unauthorized transaction
> 4. **Account Standing**: The checking account is in OPEN status with no holds or restrictions
>
> **Provisional Credit is NOT REQUIRED (but may be offered at discretion) when:**
> 1. The dispute category is: 'goods_services_not_received', 'recurring_charge_after_cancellation', 'atm_deposit_not_credited', 'incorrect_amount'
> 2. Customer has not contacted merchant first (for non-fraud disputes)
> 3. Customer shared their PIN voluntarily (pin_compromised = 'yes_shared')
> 4. Account is less than 30 days old AND the dispute is for a card-not-present transaction

`doc_bank_accounts_bank_accounts_(general)_033` (ATM): "If discrepancy confirmed, provisional credit is issued immediately (no waiting period)" (Rho-Bank ATM); "Provisional credit is still required within 10 business days" (third-party ATM).
`_031`: "contacted_merchant (boolean) ... Required for non-fraud disputes."; "provisional_credit_eligible (boolean) - Agent must determine based on Debit Card Provisional Credit Guidelines."

**Credit provisional credit** — `doc_credit_cards_credit_cards_(general)_015` (referenced by _014 item 15):
> Customer is ELIGIBLE for provisional credit if ALL of the following are true:
> 1. Account Standing: The customer's credit card account has been open for at least 60 days
> 2. Dispute Reason Category: 'unauthorized_fraudulent_charge', 'duplicate_charge', 'goods_services_not_received' (only if purchase was made more than 30 days ago)
> 3. Dispute Amount: The transaction amount must be at least $25.00 and must not exceed the card's maximum provisional credit limit based on card tier
> 4. Previous Disputes: The customer has not filed more than 2 disputes in the past 12 months
> 5. Contacted Merchant: For non-fraud disputes (anything other than 'unauthorized_fraudulent_charge'), the customer must have attempted to resolve with the merchant first

plus the tier table (Entry $2500 … Invitation $25000). `_022` is customer-facing and adds no criteria.

## Readings chosen before scoring

Disclosure: while inspecting `contexts_f2.jsonl` I tabulated the gold args per dispute (needed to understand the
row format), so the gold distribution was visible to me before I fixed these readings. The readings below are argued
from the text only; where a reading contradicts what I saw, it was kept, and a sensitivity variant is reported separately.

R0 (all). "Eligible" = "REQUIRED/ELIGIBLE per guideline"; "NOT REQUIRED (but may be offered at discretion)" → `False`.
R0b. Report date = today (`get_current_time`; dispute is filed in this call). Statement date ≥ transaction date
(a statement cannot show a transaction before it happens). Business days = Mon–Fri; holidays ignored (a holiday only
lengthens a business-day window, so ignoring them never wrongly asserts $50).

R1 liability. No DB table/field and no tool returns a statement date. Only one sound inference exists:
if today ≤ transaction date + 2 business days, then today ≤ statement date + 2 business days → **$50**.
Otherwise **abstain** (tier between $50/$500 needs the statement date). If today − transaction ≤ 60 days the
explanation adds the bound "$50 or $500, not unlimited". The discovery date and the "and the disputed amount" phrase of
the tool schema are not used (the doc tiers are by reporting time to statement only; no min(amount, cap) rule is stated).

R2 debit provisional credit, order of evaluation:
1. NOT-REQUIRED clauses act as exceptions and override the REQUIRED list (reading **A**). Argument: clause NR2
   "(for non-fraud disputes)" only has any effect on categories that are in the REQUIRED list (all non-fraud categories
   outside it are already excluded by NR1); reading it as subordinate makes it void.
2. "Fraud disputes" = {unauthorized_transaction, card_present_fraud, card_not_present_fraud} (same set as the tool
   code's `is_fraud_category`).
3. NR2 does not apply to `atm_cash_discrepancy`: an ATM withdrawal has no merchant, and _033 states provisional credit
   is issued/required for ATM cash discrepancies. So under A, NR2 bites only on `duplicate_charge` without merchant contact.
4. Card-not-present = transaction_type `online_purchase` or category `card_not_present_fraud`.
5. Timely reporting: today − transaction ≤ 60 days ⇒ within 60 days of statement (sound). >60 days → abstain.
6. Written statement, PIN, merchant contact, category, transaction type = the agent's args (customer answers the
   agent recorded); account status/age, transaction date = DB.
   Sensitivity variant **B** (reported, not default): NR2 does not apply to categories in the REQUIRED list.

R3 credit provisional credit:
1. Card account = `credit_card_account_id` of the DB transaction, else the user's unique card account with the same
   `card_type`; age = today − `date_of_account_open` ≥ 60.
2. Amount = DB `transaction_amount` (not the agent's text); tier from the _015 table by card type.
3. "Previous disputes" = records in DB `transaction_disputes` for the user at the decision point with `submitted_at`
   within 365 days, **including disputes filed earlier in the same conversation**, excluding the transaction being
   disputed; eligible iff count ≤ 2 ("not filed more than 2"). This makes the value depend on filing order.
4. goods_services_not_received: eligible only if today − purchase date > 30 days.
5. Non-fraud = any reason other than `unauthorized_fraudulent_charge`; merchant contact from agent arg.

## Results (207 contexts, h0 runs; `run/f2_rules_check.txt`, rows in `run/f2_rules_rows.json`)

| field | n | abstain | rule acc (decided) | rule acc, agent wrong | rule acc, agent right | agent acc |
|---|---|---|---|---|---|---|
| debit provisional_credit_eligible, reading A (pre-registered) | 84 | 0 | 74/84 (88%) | 3/12 | 71/72 | 72/84 |
| debit provisional_credit_eligible, reading B (sensitivity) | 84 | 0 | 83/84 (99%) | 11/12 | 72/72 | 72/84 |
| credit eligible_for_provisional_credit | 123 | 0 | 110/123 (89%) | 1/10 | 109/113 | 113/123 |
| debit customer_max_liability_amount | 76 | 64 (84%) | 12/12 (100%) | 0 decided /37 | 12/12 | 39/76 |

Per task (rule acc / agent acc):
- debit PC (A): 083 6/8 vs 6/8; 085 16/24 vs 15/24; 086 36/36 vs 35/36; 091 16/16 vs 16/16. Reading B: 083 7/8, 085 24/24.
- credit PC: 039 55/64 vs 56/64; 040 10/14 vs 12/14; 031, 053, 054, 080, 081 all 100% (agent also 100%).
- liability: 085 abstain 24/24; 086 abstain 36/36; 091 decided 12/16 ($50, all correct), 4 abstain.

## Failure cases

1. **Debit PC, duplicate_charge without merchant contact** (085 btxn_b2c3d4e5f602 ×8, 083 ×1): reading A applies NR2
   ("has not contacted merchant first (for non-fraud disputes)") → False; gold = True. Gold follows reading B (the
   REQUIRED list governs categories it names). Policy text is self-contradictory here; reading B fixes all 9.
2. **Debit PC, inherited agent arg** (083 btxn_d937eaa1d21d ×1): agent sent pin_compromised='yes_shared' for a
   duplicate charge; rule → False via NR3, gold True. The rule trusts the agent's recorded customer answers
   (pin, merchant contact, written statement, category, transaction type) — wrong agent args propagate.
3. **Credit PC, "not filed more than 2 disputes in the past 12 months"** (039, 040; 13 errors):
   - 5 contexts: rule False because DB at decision time already held ≥3 disputes (incl. ones the agent filed earlier in
     the same conversation); gold True. Gold appears to assume a fixed filing order, not the agent's actual order.
   - 8 contexts (039 txn_2f16599b9075 ×7, 040 txn_a1b2c3d4e503 ×1): every observable condition passes (DB count 0–1),
     gold False. No reading of the count clause over observable state reproduces this; the gold's reason is not
     visible at runtime (not investigated further to avoid fitting to gold).
   The value of this field is order-dependent under the literal text; it should be presented to an agent with that caveat.
4. **Liability**: not computable from observable inputs. No statement date exists in the DB or any tool output.
   The rule decides only when the report is ≤2 business days after the transaction (then $50 is implied for any
   statement date); this covers 12/76 contexts (all task_091, all correct). All 64 others abstain with the bound
   "$50 or $500, not unlimited". Gold is $50 for most of these and $500 for 086 btxn_5690acdd3de5 (txn 10/04); the
   split implies an unobserved statement-cycle assumption. Not fitted.


# Spot-check of gold against tools.py (Claude, 12-15, before the extractor ran)
Checked 10 items by reading the code lines the gold cites: open_bank_account#1 (2417-2431, 14-day checking), submit_CLI#1 (2032/2033),
#2 (2035-2037), #3 (2059 duplicate id), approve_CLI dispute check (2206-2219, SUBMITTED/UNDER_REVIEW/PENDING, same user_id),
approve_CLI replacement check (2221-2236: PENDING/PROCESSING/SHIPPED) vs order_replacement effect status "ORDERED" (1460) -> gold's
"replacement does not block approve" is correct, approve account_status check (2238-2246), file_credit_card_dispute writes status
SUBMITTED (905), close_bank_account#2 (2556 status CLOSED). Disagreements: 0.
Note (environment finding): the code does NOT enforce "pending replacement blocks a CLI" (status mismatch ORDERED vs checked set) and
submit_CLI checks no disputes at all; only approve checks disputes. So for 054 the order rule is mostly policy-level, not code-enforced.

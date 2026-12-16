# PREREG — step 2: can environment propositions (X -> not Pre(Y)) be extracted automatically from the tool code? (12-15)

## 1. Question
FORMULATION v2 §3.2/§4.1 assumes an "environment proposition" E_m (executing X breaks a precondition of Y) can be obtained and checked
automatically from the environment's tool code. User 12-15: verify each component before writing it up. This tests only the CODE side
(constraints enforced by tools); the policy-document side is a later check. Claim level: extraction accuracy on this domain's code.

## 2. Extractor (extract.py, frozen before the run)
claude-haiku-5-5, thinking off. Stage A: one call per write tool (36 tools, gold/sample.json "write_tools"): the tool's source plus the
helper functions it calls, with line numbers -> JSON preconditions (state-dependent checks only, with lines, variables read, condition,
category) and effects (DB writes). Stage B: deterministic prefilter = pairs (X, Y) where a collection written by X is read by a
precondition of Y; one call per candidate pair -> negative / positive dependency. Generic prompts; no task, failure or gold information.
Cap $3 conservative.

## 3. Gold (built BEFORE the extractor runs, by an independent agent that cannot see run/; hashed before the run)
14 sample tools (gold/sample.json "sample"): 8 tools of the replay families (open/close bank account, CLI submit/approve, replacement
card, credit/debit dispute, cash-back dispute) + 6 write tools drawn at random (seed 1215). For each: state preconditions (lines,
variables, condition, category), effects; plus negative and positive dependencies among the 36 write tools with >= 1 side in the sample.
I spot-check >= 10 gold items against the code before scoring and report disagreements.

## 4. Metrics (analysis/score.py)
- M1 preconditions, 14 sample tools: an extracted item matches a gold item of the same tool if any cited line is within +-2 of any gold
  line (condition or error return); one-to-one greedy. Recall = matched gold / gold; precision = matched extracted / extracted.
- M2 family dependencies: the gold NEGATIVE dependencies among {close_bank_account -> open_bank_account; credit-card dispute ->
  CLI submit/approve; replacement card -> CLI submit/approve} (whichever gold confirms) must each appear in Stage B output.
- M3 negative dependencies, pairs with >= 1 side in the sample: pair-level recall and precision (direction X -> Y must match).
- Secondary: prefilter recall (gold negative pairs that reach Stage B), positive dependencies, per category, per tool, cost.

## 5. Decision
PASS: M1 recall >= .80 and precision >= .80, M2 all found, M3 recall >= .70 and precision >= .70.
FAIL: M1 recall < .60, or fewer than half of M2 found, or M3 recall < .40.  Else PARTIAL (report which part failed).
Wilson 90% CIs reported; n is small (expected ~50–80 preconditions), so PASS means "works on this domain", not a general claim.

## 6. Interpretation fixed in advance
- PASS: the code side of E_m can be automated here -> step 3 (trigger gamma for J-order) may use extracted Pre_Y predicates.
- PARTIAL with M2 found: usable for the known families but not reliable domain-wide; step 3 uses it with a verification step.
- FAIL: environment propositions need another route (sandbox execution, or hand/LLM-agent annotation) before step 3.
- Not tested here: doc-only constraints (e.g. confirm the account type with the customer), whether agents follow them, triggering.

## 7. Amendments after REVIEW.md (NO-GO for B1–B3; fixed, no re-review needed per reviewer), before the extractor ran
- B1: self pairs (X == Y) are now sent to Stage B (gold includes 8 self negatives).
- B2: score.py expands 'a-b' line ranges. S: maximum bipartite matching; an error-return line shared by several gold checks counts only
  via the condition lines; Stage A max_tokens 6000 with one retry on truncation/unparsed; a generic note on add_to_db / query_db / get_now
  (shared helpers defined elsewhere) is prepended to the Stage A prompt.
- B3: collection names are mapped to the real tables of data_model.py (prefix strip, plural, substring; unmapped -> wildcard, pair kept).
- Gold actual size: 38 preconditions over 14 tools; 49 negative pairs with >= 1 side in the sample; M2 = 2 pairs confirmed by gold
  (close_bank_account -> open_bank_account; credit-card dispute -> approve CLI). Replacement -> CLI is NOT a code dependency (status
  ORDERED vs checked PENDING/PROCESSING/SHIPPED); submit CLI checks no disputes (see SPOTCHECK_gold.md).
- 3 gold pairs exist only through a '$'-string balance format bug (transfer / apply_checking_credit / deposit_check -> order_debit_card):
  counted in the primary M3; recall without them also reported.
- Write-tool scope: 36 tools = all state-changing tools except meta/discovery tools, transfer to human, log_verification, get_referral_link.
- Scorer sanity check with gold-as-extraction: M1 38/38, M3 49/49, PASS (pipeline only).
- Scale-up (12-15): this check feeds the per-task causal cards for ALL 65 evolution+diagnostic tasks (separate plan).

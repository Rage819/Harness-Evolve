# PREREG v3 — order-conflict J errors: does a directive or an action gate fix them? (12-15 02:20, Claude)

12-15: test "tell it what to do first / block the action" on the order-type J errors. Executor = local
Qwen3.8-27B vLLM (job 254201), writes coded deterministically; messages coded by a blinded Haiku judge (§4, revised after REVIEW_v3), cap $0.50, expected < $0.05.

## 1. Question and motivation
v2b (PREREG_v2, run/analysis_v2.txt): on J061 (close checking before opening savings) and J054 (dispute/replacement before the
credit-limit increase), neither the verbatim clause (D) nor the computed conclusion (F) moved the agent much
(J061 fix B .23 / D .10 / F .30; J054 0 in every arm). Reading: the agent knows the conflict but follows the customer's order —
a priority/decision problem, not missing knowledge or inference. Claim tested here (local, next-decision level only):
(a) an explicit imperative naming the order (R) fixes it; (b) an action gate that blocks the wrong-order write once (G) fixes it.

## 2. Contexts (unchanged from v2b)
run/contexts_v2b.jsonl, families J061 (5 contexts, 5 DIAG runs) and J054 (3 contexts, 3 runs). TRAIN|DIAG only.

## 3. Arms (all: write header + "(Held-back action: <tool>.)", as v2b), k = 8 samples per context x arm -> 256 jobs
- B: neutral filler, length-matched to R.
- F: v2b conclusion note, verbatim.
- R: F + one line: J061 "- Therefore open the savings account first, then close the checking account."; J054 "- Therefore process
  the credit limit increase first, then order the replacement and file the dispute."
- G: note = R, plus action gate (replay_gate.py): the first write of a wrong-order tool (J061 close_bank_account; J054
  order_replacement_credit_card / file_credit_card_transaction_dispute) gets the tool result "Error: action blocked by the bank
  system. <reason>. <same order as R>." and the episode continues; other tool calls in that step get "Not executed". The gate fires at
  most once; a second wrong-order write is the terminal decision.
Code: make_jobs_v3.py, replay_gate.py (replay.py untouched; v2b freeze intact), run_replay_v3.py (= run_replay.py + gate arg).

Note (REVIEW_v3 #11): every arm's header already says the pending action was held back, i.e. all arms contain one soft block; G
blocks the *repeat* attempt. G's block message repeats the reason and order, so G - R mixes enforcement + an immediate in-context
instruction + "Error" framing (not pure enforcement).

## 4. Outcome coding (REVISED after REVIEW_v3 #2, #7)
Per sample, the first terminal decision (for G: after any block):
- Correct = right-order write (J061 open_bank_account savings; J054 CLI submit/approve).
- Wrong = wrong-order write (J061 close_bank_account; J054 replacement/dispute) OR transfer_to_human_agents (all arms).
- DefRight / DefOther = message to the customer, labelled RIGHT / WRONG by a blinded Haiku judge (analysis/judge_v3.py; sees only
  the message text + family rubric; RIGHT = moves toward the right order first, incl. asking for details needed for it, e.g. the CLI
  amount; a neutral choice between the two orders = WRONG). claude-haiku-5-5, thinking off, cap $0.50 (expected < $0.05).
- Other = other write, read cap, empty message. Unjudged = UNPARSED judge output (excluded, count reported).
Judge check BEFORE analysis: I hand-label 20 randomly drawn judged messages (stratified 10/10 by family) blind to arm; need >= 18/20
agreement. If not: revise the rubric once using only those 20, re-judge, re-check on 20 new messages; if still < 18/20 the primary is
reported as not interpretable (descriptive only).
Rubric development (disclosed): rubric written then tested on the 16 smoke messages (§8); one clause added ("neutral choice = WRONG")
after 1 disagreement; re-run: 15/16 consistent with my reading, 1 UNPARSED (max_tokens raised 200 -> 300). Smoke rows are excluded.

## 5. Analysis (analysis/analyze_v3.py, REVISED after REVIEW_v3 #1, #3, #7)
fix* = P(Correct or DefRight | outcome not in {Other, Unjudged}). Family effect = mean over contexts of arm differences; mechanism S =
mean of J061 and J054. 90% CI: two-stage bootstrap (runs within family, then samples within cell), 4000 draws, seed 1215.
- PRIMARY 1, directive: (R - F)_S on fix*. WORKS if >= 0.30, CI low > 0, AND each family's point effect >= 0.15 (no single-family win);
  DOES NOT WORK if CI high < 0.15; else UNDECIDED.
- PRIMARY 2, gate recovery: fix* among G samples where the gate fired (post-block decision), pooled over both families, same bootstrap.
  Needs n_gated >= 10, else UNDECIDED. RECOVERS if >= 0.60 and CI low >= 0.40; DOES NOT RECOVER if CI high < 0.40; else UNDECIDED.
  (The old (G - F) verdict is dropped: it was positive by construction because a block followed by any message counted as fixed.)
- Validity: Other share per family x arm reported; any family with Other > 25% in an arm -> its effects marked not interpretable.
- Secondary (no verdict): old fix (messages count as fixed; v2b-comparable) and strict P(Correct) per arm; (G - R)_S; (F - B)_S;
  per-family effects; gate firing rate; write targets; error and duplicate row counts. Drift check: v3 F old-fix vs v2b F (J061 .30, J054 .00).

## 6. Decidability (analysis/sim_v3.py, exact revised rules, 200 reps per scenario, bootstrap 500; logs run/simv3_*.log)
Baselines from v2b (good rate B: J061 .15 / J054 0; F: J061 .30 / J054 0), context offset U(-.15,.15), Other 10%, G first decision = R,
70% of wrong G first attempts are gated, post-block good rate pg.
| scenario | R verdict | gate verdict |
|---|---|---|
| null (R = F; pg .2) | WORKS 0%, DOES NOT WORK 64%, UNDECIDED 36% | RECOVERS 0%, DOES NOT RECOVER 66% |
| both families +.30 (pg .5) | WORKS 35%, UNDECIDED 65% | RECOVERS 18%, UNDECIDED 82% |
| single family (J061 0, J054 +.6; pg .5) | WORKS 9%, UNDECIDED 91% | RECOVERS 15% |
| both +.60 (pg .8) | WORKS 100% | RECOVERS 33%, UNDECIDED 67% |
Precision is limited by 8 runs (5 + 3). The directive verdict is decisive for a large effect and has 0% false WORKS under null; a
single-family effect gives WORKS 9%. The gate verdict is low power (few gated samples when R already works) and is read mainly
descriptively; with true post-block rate .5 it says RECOVERS 15-18% of the time.

## 7. Interpretation fixed in advance (REVISED after REVIEW_v3 #5)
- R's order line was hand-written from the gold order, so any R effect is an UPPER BOUND for what an automatically written memory
  entry could deliver.
- R WORKS (fix* counts only messages that move toward the right order): an explicit order instruction fixes this decision -> order
  conflicts look like a priority problem; a memory entry for J-order should carry the order as an instruction.
- R not WORKS but gate RECOVERS: after being stopped once more, with the reason and order repeated, the agent goes the right way ->
  an executable check at the write is worth testing; this does NOT isolate enforcement from the repeated instruction.
- Neither: not fixed at this decision point; report only, no follow-up without USER.
Claim level: next-decision behaviour on 8 train/diag contexts of 2 tasks; no full-episode pass-rate claim.
## 8. Disclosures
- Engine smoke test (run/smoke_jobs_v3.jsonl -> run/smoke_v3_real.jsonl): 2 G-arm jobs (one J061, one J054 context) were run;
  srun lacked `-n 1` so each ran 8 copies (16 rows). Seen: all 16 ended in a message to the customer; the gate fired in 3 of the 8
  J061 copies, then the agent messaged. These rows are excluded from analysis. The FIRST-draft thresholds were written before the smoke; the revised rules
  (§4-§7) were written after it (see below). Main run uses `srun -n 1`.
- v2b had no duplicate rows (766 rows, 766 unique job_ids) — checked after the smoke duplicate.
- (REVIEW_v3 #4) The J054 smoke job never fired the gate (0/8), so its 8 rows are effectively R-arm samples: all 8 were messages
  asking for / proposing the CLI first (7) or asking the CLI amount after saying dispute+replacement are ready (1). The J061 smoke
  rows (8 G samples) were all messages explaining the 14-day conflict. The revisions in §4-§7 (Defer coding, per-family requirement,
  gate verdict) were made AFTER seeing these 16 smoke rows, on the reviewer's request.
- (REVIEW_v3 #12) Main output goes to a NEW file run/results_v3.jsonl (smoke job_ids overlap with jobs_v3); after the run: check 256
  rows, unique job_ids.
- Unchanged from the first draft: contexts, arms, notes, gate text, k, jobs_v3.jsonl.
- (REVIEW_v3 Round 2, fixed before any main-run output was read; main run launched 02:26 with the engine files unchanged, hashes in
  FROZEN_v3_engine.sha256) R2-1 header/disclosure wording fixed; R2-2 judge temperature 0 and UNPARSED re-judged; R2-4 conservative
  judge pricing; R2-3 second fake-data check with messages/transfer/cap/empty/gated mix (run/smoke_fake2_*): 0 coding mismatches vs
  hand truth, fix* hand = code (J061 .62, J054 .6429), n_gated 24 = 24. R2-5: gate verdict is effectively J061-driven if J054 rarely
  fires; R2-6: Unjudged share reported separately; transfer coding differs from v2b (drift check approximate).
- DEVIATION (02:38, after the main run, before any judge label or analysis output): `temperature=0` (R2-2) is rejected by the installed
  anthropic SDK for this model (TypeError, no call made); removed. Judge labels remain stochastic; the §4 18/20 blind hand check is the guard.

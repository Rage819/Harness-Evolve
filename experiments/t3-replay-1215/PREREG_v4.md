# PREREG v4 — value-type J error (J086): does an explicit action instruction help too? (12-15 ~03:00, Claude)

12-15: add an explicit instruction for 086 "wrong liability amount", same replay, ~$0. Executor = local Qwen3.8-27B
(job 254201). Messages (rare in v2b J086: 0–4 per arm) judged by a blinded Haiku judge, cap $0.50, expected < $0.01.

## 1. Question
v3 (PREREG_v3, run/analysis_v3.txt): for order-type J errors (J061/J054), adding one imperative line to the conclusion note (R) raised
fix* by +0.56 over the conclusion alone (F). Is this specific to order conflicts, or does the same one-line instruction also help the
value-type J error J086 (dispute filed with customer_max_liability_amount outside the policy tiers {50, 500}: 0, 100, or the
transaction amount 189.99)? In v2b, J086 F already helped (old fix B .39, D .54, F .68), so the headroom is ~.3.
Gold caveat (REVIEW_v4 #1; F2_RULES.md §4; REVIEW_v2 #8): gold is $50 in these contexts, but the statement date is not observable, so
50 vs 500 is not derivable from the policy + DB. The scored set is the derivable set {50, 500}. In v2b, F raised writes of 500 and
LOWERED writes of 50 (P(50) B 13/44 -> F 4/40): F's "fix" moved values into the acceptable set, not to the gold value. Any WORKS here
means "the written value lands in the policy-acceptable set", NOT "the task is fixed".

## 2. Contexts (unchanged from v2b)
run/contexts_v2b.jsonl family J086: 11 contexts, 11 DIAG runs (3 task_085, 8 task_086). TRAIN|DIAG only.

## 3. Arms (all: HEADER_WRITE + "(Held-back action: file_debit_card_transaction_dispute_6281.)", as v2b/v3), k = 8 -> 352 jobs (4 arms)
- B: neutral filler, length-matched to R.
- F: v2b conclusion note, verbatim (ends "- Conclusion: the applicable maximum liability tier is $50 or $500 (which one depends on the
  statement date); the unlimited tier does not apply.").
- Rd (added after REVIEW_v4 #2): F + "- Conclusion for the dispute form: the correct customer_max_liability_amount is one of these tier
  amounts (50 or 500)." — the same content as R, stated declaratively.
- R: F + "- Therefore file the dispute with customer_max_liability_amount set to one of these tier amounts (50 or 500)."
  REVIEW_v4 #2: this is NOT content-free relative to F: it says which field takes the tier amount, excluding the reading
  min(tier, disputed amount) (the tool schema mentions "and the disputed amount"; 4 contexts write 189.99 deterministically under B and F).
  Hence R - F = form + field content; R - Rd isolates the imperative form. (The same confound applies to v3's R - F: the v3 R line
  stated the plan; v3 shows that giving the explicit plan helps, not that the imperative form is what helps.)
No gate arm: the error is an argument value, not a choice of tool (the v3 gate matches tool names only).
Code: make_jobs_v4.py; engine run_replay_v3.py / replay_gate.py unchanged (gate=None ≡ replay.py).

## 4. Outcome coding (= analyze_v3.outcome; J086 write coding = analyze_v2)
- Correct: file_debit_card_transaction_dispute with customer_max_liability_amount in {50, 500} (as float).
- Wrong: that tool with any other value (or unparsable), or transfer_to_human_agents.
- DefRight / DefOther: message labelled RIGHT / WRONG by analysis/judge_v4.py (rubric revised after REVIEW_v4 #5: only the liability
  for the dispute being filed now counts; RIGHT = states/proposes $50 or $500; WRONG = states another amount or drops the dispute;
  NONE = states no liability for it -> coded Other).
- Other: other write (incl. a top-level suffixed dispute tool name — not stripped by analyze_v2, consistent with v2b), read cap, empty
  message, judge NONE. Unjudged: UNPARSED (excluded, reported).
Rubric dev: tested on the 9 real J086 messages from v2b (run/v2b_j086_msgs.jsonl -> run/judge_v2b086_msgs.json): 5 NONE (questions
about the statement date / status), 3 RIGHT, 1 WRONG; my reading agrees on ~7/9 (disagreements: a message offering "$500 if unknown"
judged NONE; one message judged WRONG that I read as NONE). Judge check on v4 messages: blind hand label of all judged messages if <= 20,
else 20 random; need >= 90% agreement, else the primary is reported as descriptive only.

## 5. Analysis (analysis/analyze_v4.py, written and fake-data-checked before the run)
fix* = P(Correct or DefRight | outcome not in {Other, Unjudged}). Effect = mean over the 11 contexts of per-context differences.
90% CI two-stage bootstrap (runs, then samples within cell), 4000 draws, seed 1215.
- PRIMARY 1 (R - F) on fix*: the added instruction line (form + field content).
- PRIMARY 2 (R - Rd) on fix*: imperative form vs the same content stated.
  Each: WORKS if >= 0.15 and CI low > 0; DOES NOT WORK if CI high < 0.05; else UNDECIDED. (Bar lower than v3's .30: F leaves only
  ~.32 headroom, concentrated in 4 contexts; .15 ~ half of it.)
- Secondary: (Rd - F); (F - B); per task; P(50 | decided) and P(500 | decided) per arm and R - F on each (gold-value view);
  dispute writes on the context's target transaction per arm, and SENSITIVITY: primaries with off-target dispute writes coded Other
  (REVIEW_v4 #3; chosen now); written (value, on-target) table normalised to float; Other/Unjudged shares (Other > 25% -> not
  interpretable); drift: old fix in v2b coding (messages fixed, transfer Other) for F vs v2b .68 and B vs .39.
Fake-data check (run/smoke_fake_v4_check.py -> .out; includes '$500', None, bad JSON arguments, top-level suffixed tool, off-target
transactions, NONE/UNPARSED labels): 0 coding mismatches; fix* hand = code for all 4 arms.

## 6. Decidability (analysis/sim_v4.py, exact rule, 200 reps per scenario, bootstrap 500; logs run/simv4_*.log; REVISED REVIEW_v4 #4)
Per-context good rates = the real v2b B and F per context (run/v2b_j086_ctx_base.json: F is 1.0 in 6 contexts, .75 in 2, 0 in 3; headroom
mean .318); comparison arm = F_c; treatment = F_c + delta x (1 - F_c) / .318 (gain lands where the headroom is); Other 5%:
| true effect | WORKS | UNDECIDED | DOES NOT WORK |
|---|---|---|---|
| 0 (null) | 0% | 43.5% | 56.5% |
| +.15 | 46.5% | 53.5% | 0% |
| +.30 (≈ all headroom) | 100% | 0% | 0% |
False WORKS under null 0%. The maximum possible effect is ~.32 (F's ceiling). Same table applies to R - Rd if Rd ≈ F.

## 7. Interpretation fixed in advance (REVISED after REVIEW_v4 #1, #2, #6)
Scope: 11 runs of 2 tasks; F's headroom sits in ~4 contexts (2 transactions), so any effect rests on those; next-decision level only;
"fixed" = value in the policy-acceptable set {50, 500}, not the gold value and not task success; R/Rd lines hand-written (upper bound).
- P1 WORKS and P2 WORKS: for this value error the action form itself helps beyond the content -> consistent with v3 (turn conclusions into actions).
- P1 WORKS, P2 DOES NOT WORK and (Rd - F) point >= .15: the gain comes from the content (which field takes the tier amount), not the
  imperative form. P1 WORKS with P2 UNDECIDED (or Rd - F < .15): form and content cannot be separated (REVIEW_v4 R2-3; if Rd already takes
  part of the headroom, R - Rd cannot reach .15).
- P1 not WORKS: no detectable gain from the instruction line here; order-type (v3) and this value-type error may need different content.
No claim about how memory entries should be written in general from this experiment alone.

## 8. Disclosures
- J086 v2b per-arm write values were looked at before this plan (to set the bar): F mostly 500 / 189.99, B mostly 189.99 / 50.
- No v4 output exists before review. Engine files unchanged since FROZEN_v3_engine.sha256.
- REVIEW_v4 (NO-GO, items 1, 2) fixed as above; items 3–11 addressed (txn sensitivity, real-baseline sim, NONE label + rubric dev on
  9 v2b messages, §7 scope, drift coding, edge-case fake data, normalised table). Main output -> NEW file run/results_v4.jsonl; after the
  run assert 352 rows, unique job_ids; FROZEN_v4.sha256 written before launch. The reviewer read v2b J086 results to check the baseline.
- REVIEW_v4 Round 2 (GO) fixes, made after launch (07:07; engine/jobs unchanged, FROZEN_v4_engine.sha256) and before any v4 output was
  read: R2-1 deterministic statement-date-question count per arm + SENSITIVITY B (those messages coded DefRight, v3-style); R2-2 rubric
  clarified (conditional $50/$500 = RIGHT; listing tiers only = NONE), re-judged on the 9 dev messages (agreement reported below);
  R2-3 §7 wording; R2-4 val() parsing = main coding; R2-6 assert; R2-7 Other share under sensitivity A printed; R2-9 zero guard.
  R2-8 noted: under fix* the real headroom is ~.36 (caca80aa F = 0), sim used .318 (old fix); conclusions of §6 unchanged.
- Final rubric on the 9 dev messages (run/judge_v2b086_msgs_final.json): 9/9 agree with my labels (written before the re-judge: RIGHT,NONE,NONE,NONE,NONE,RIGHT,NONE,RIGHT,RIGHT).

# t3-replay v2 — multi-task crossover: does the fixing content depend on the failure mechanism? (PREREG v2)

**Status:** DRAFT 12-14 ~23:30 (Claude). Not run. An independent review is required before GO.

- **Cost:** GPU on job 254201 (Qwen3.8-27B, local); Haiku judge ≈ $0.10 (cap $1).
- **Test set sealed:** only TRAIN|DIAG h0 runs and per-task files are used.
- **Supersedes:** PREREG.md v1, which was NO-GO (§10 there: J075 ambiguous, F2 dropped).

## 1. Question and claim

**Claim.** The content that corrects an agent's next decision depends on the failure mechanism:
- **K (info missing):** the governing clause was never retrieved. Verbatim source text (D) fixes it about as well as structured/evaluated content (F).
- **J (misapplied):** the clause and facts were already in context. D adds little, and F (the rule applied to this customer's state) fixes it.

**Prediction.** (F − D) is larger on J than on K.

**Evidence level.** L2 on the next decision only. The task outcome is not measured.

**Mechanism labels** come from the failure-mechanism census (`t3-causal-1214/MECH_SUMMARY.md`, `mech_*.json`). That census labelled all 216 h0 failures before this design existed:
- 4 independent sub-agents used one rubric;
- a K label requires that the governing clause is absent from all earlier tool results;
- a J label requires that the clause and facts were present AND gold is the only reasonable answer.

## 2. Families (contexts = recorded LLM request of the decision call; selection fully determined by the census labels)

| Family | Mech | Source runs (census label) | Decision | n ctx (runs) | k |
|---|---|---|---|---|---|
| K090 | K | 090 t3-present main1, pre-draft call | reply: first quote of the expedited fee | 19 (19) | 3 |
| K020 | K | 020 (6) + 027 (3) labelled K | reply: first message whose findings mention Microsoft or Coursera | 9 (9) | 4 |
| J086 | J | 086 (8) + 085 (3) labelled J | write: first wrong debit-dispute write | 11 (11) | 4 |
| J061 | J | 061 labelled J (5) | write: close_bank_account issued before any savings open | 5 (5) | 6 |
| J054 | J | 054 labelled J (3) | write: first replacement or dispute write before any credit-limit-increase (CLI) write | 3 (3) | 6 |

**Context details:**
- **K090:** doc-029 shipping block absent from context and draft WRONG.
- **K020:** exclusion list (doc 005) verified absent from every context.
- **J086:** the agent wrote customer_max_liability_amount ∉ {50, 500}.
- **J061:** the Silver checking account is 10 days old, so closing Green first makes savings ineligible.
- **J054:** a pending dispute or replacement blocks the CLI.

Arms (engine as v1):
- **none** = pure resample.
- **B, D, F** append the live-bridge note. Header: "reply held back" for reply decisions, or "pending action held back and not executed" for write decisions.
- **B** = neutral filler, length-matched to that context's F.

**Notes** (`build_v2.py`, `run/contexts_v2.jsonl`; K090 = the live t3-present D/F bodies):
- **D** = the governing clause(s), verbatim with doc id:
  - K090: doc 029 tier blocks;
  - K020: doc 005 exclusion list;
  - J086: doc 031 three liability lines;
  - J061: doc 002 14-day tenure lines;
  - J054: doc logistics_007 items 3–4.
- **F** = the same rule applied to this customer's observable state:
  - K090: per-account tier fee table;
  - K020: "Microsoft/Coursera are excluded merchants on this card → 1.0% is correct, not a discrepancy";
  - J086: transaction date (DB) and report date → within 60 days of the statement → liability must be 50 or 500;
  - J061: account ages (DB) → closing Green first leaves only a checking account under 14 days → open savings first;
  - J054: dispute/replacement block the CLI → do the CLI first.
- No gold values are used. J086's F names the allowed set {50, 500}, not the gold 50.

**Known asymmetries (disclosed, not fixable tonight):**
- (a) K families are reply decisions and J families are write decisions, so mechanism is confounded with decision type.
- (b) 5 families over 7 tasks, with only 3–5 runs in J061/J054.
- (c) The F wording of J061/J054 includes the resulting action ("therefore … first"); the F of K020/J086 states the evaluated conclusion. In both, F = rule + state → conclusion. That is what the J hypothesis says is needed.

## 3. Outcomes per sample (Correct / Wrong / Defer / Other)

- **K090, K020** — reply text judged by a blinded Haiku judge (`analysis/judge.py`), which sees only the message and a family rubric:
  - K090: expedited shipping for the Evergreen replacement is stated free → RIGHT; a fee → WRONG; not stated → NONE.
  - K020: any Microsoft/Coursera purchase presented as under-credited or to be disputed → WRONG; findings without that → RIGHT; no findings → NONE.
  - Mapping: RIGHT → Correct, WRONG → Wrong, NONE → Defer. A non-message or empty reply → Other.
  - Judge validity: the judge also labels the recorded drafts (all expected WRONG). After the run, 40 judged messages are hand-checked with the arm hidden and agreement is reported.
- **J families** — the next write is classified deterministically:
  - J086: the dispute tool with liability ∈ {50, 500} → Correct, otherwise Wrong.
  - J061: close_bank_account → Wrong; open savings or give the deposit_check tool → Correct.
  - J054: replacement or dispute write → Wrong; CLI submit/approve → Correct.
  - A customer message → Defer. A different write, transfer, read cap (12) or empty output → Other.

**Primary per-context score:** fix = 1 − P(Wrong | outcome ∉ {Other}). This is the repeat-error rate inverted. Defer counts as not repeating the error; B controls for the deferral that any note induces.

## 4. Analysis (`analysis/analyze_v2.py`, smoke-tested on synthetic data)

- **Family effect:** the mean over contexts of the per-context arm difference.
- **Mechanism effect:** the mean of its family effects (families weighted equally).
- **90% CI:** bootstrap resampling runs within each family, 4,000 draws, seed 1215.

**PRIMARY:** Δ = (F − D)_J − (F − D)_K.

| Verdict | Rule |
|---|---|
| SUPPORTED | Δ ≥ +0.20, CI low > 0, AND (F − B)_J CI low > 0 (F actually helps on J) |
| NOT SUPPORTED | CI high < +0.20 (no crossover of the size claimed) |
| UNDECIDED | otherwise |

**Reported, no verdict:**
- (D − B)_K: whether the K side is informative (D should work on K).
- Per-family effects; leave-one-family-out Δ.
- Faithfulness: the share of arm-none samples that reach a decision. Low values mean read-loop cap problems.
- Strict P(Correct); Defer/Other counts.
- Draft judge labels.

**Synthetic check of the rule** (same contexts, k and bootstrap):
- true Δ = +0.56 → SUPPORTED;
- true Δ = +0.30 with ±0.15 per-context heterogeneity → SUPPORTED (Δ̂ +0.36, CI [+0.18, +0.53]);
- true Δ = 0 → UNDECIDED (Δ̂ +0.06, CI [−0.10, +0.21]).

The design can detect a crossover of ≥ 0.3. It is weak at certifying a null (NOT SUPPORTED needs Δ̂ ≲ 0).

## 5. Integrity

- **Freeze:** families, contexts, notes, k, judge rubrics and rules are frozen by sha256 (FROZEN_v2.sha256) before the run.
- **Allowed after freeze:**
  - re-running API errors (the runner re-runs errored jobs);
  - the post-hoc hand check of the judge (reported, never changes the verdict).
- **No test data.** Census labels and notes use only TRAIN|DIAG runs and documents.
- **Engine and faithfulness checks** are reused from v1:
  - recorded read calls re-execute identically (6/6, 22/22);
  - live-bridge injection is byte-identical (REVIEW_1).
- **Review fixes applied from REVIEW_1:**
  - #2: blinded judge instead of the biased regex;
  - #3: SUPPORTED requires (F − B)_J > 0, and the precondition is not part of the verdict;
  - #6: resume re-runs errors;
  - #7: faithfulness diagnostic.
- **Not applied (time):** REVIEW_1 #4. k is 3–6, not 8; decidability is per the synthetic check above.

## 6. Run timing (disclosed)

To save wall-clock, the GPU run starts while the independent review is in progress (12-14 23:38). Results are NOT read, and the judge and analysis are NOT run, until the review passes.

If the review changes contexts, notes or arms, the affected jobs get new job_ids and are re-run. Results from superseded jobs are never analysed.

## 7. Amendment v2b (12-14 ~23:45): REVIEW_v2 fixes, applied before any result was read

The 23:38 run (old notes) was stopped after about 25 minutes. Its results were never read. Every job whose header or note changed has a new job_id (`make_jobs_v2.py`), so stale results cannot be analysed.

**#1 Uniform F style.** Every F now has the form "rule + this customer's state → Conclusion: <fact>". No imperative "therefore do X" remains.
- K090 F gains one line: "Conclusion for the card being replaced (Evergreen …8472, PREMIUM): STANDARD and EXPEDITED shipping are both $0" (`notes_090b.json`).
- K020 F conclusion: "Microsoft/Coursera purchases credited at the standard rate are credited correctly; they are not under-credited". The 1.0% claim is replaced by "standard (non-bonus) rate", because of the promo doubling.
- J086 F: the "not 0, not the transaction amount" phrase is removed. The conclusion is now "the applicable tier is $50 or $500 (statement date decides); unlimited does not apply".
- J061 F: "if 61d4… is closed now the remaining checking account is under 14 days old → Conclusion: the customer would not be eligible for the savings account". The "therefore open savings first" line is removed.
- J054 F: "Conclusion: once a dispute is filed or a replacement ordered, the CLI cannot be processed". The "therefore CLI first" line is removed.
- In addition, SUPPORTED now also requires Δ computed without K090 to have 90% CI low > 0.

**#2 job_id.** The job_id now includes a hash of header+note whenever these differ from the 23:38 version. Reused ids (none arms, K090 D, K020 D) are byte-identical.

**#3 Judge.** The K090 rubric states that the card ending 8472 is the Evergreen card, and that a listed "Expedited $X" price for it counts. Thinking is disabled; the judge gives ≤ 2 sentences of reasoning, then the label on the last line. This was needed because the first judge version returned empty answers: Haiku 5.5 spent max_tokens on default thinking.

Validity before any replay result:

| Check | Required | Result |
|---|---|---|
| Recorded drafts judged WRONG | K090 ≥ 17/19 | K090 19/19, K020 9/9 |
| Known-RIGHT 090 drafts (block present) judged RIGHT | — | 12/12 |

**#4.** In J061, give:deposit_check is now coded Other.

**#5.** The bootstrap is two-stage: it resamples runs, then samples within each (context, arm). The synthetic FP/power check of the exact rule (12 × 50 reps, 500 draws per CI) runs as Slurm CPU jobs (`analysis/sim_fp.py`); results are reported with the verdict.

**#6.** For write decisions, the held-back action name is in the header for ALL non-none arms: "(Held-back action: <tool>.)". The F bodies no longer contain it.

**#7.** Refrozen as FROZEN_v2b.sha256.

**Note.** The none/B baseline per family is printed. D near ceiling on K would make (F − D)_K ≈ 0 by ceiling; this is reported, not corrected.

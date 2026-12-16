# PREREG v6 — does a lesson writer that may keep POLICY specifics fix the decision? (12-15, written before any v6 executor output)

## 1. Question
v5: lessons written automatically from the real debugger view did not help (AutoS/AutoX − BA ≈ 0; Hand − BA +.63). After the analysis
the lessons were read: generic confirm/verify procedure; the missing piece (merchant exclusion, step order, liability tier) was mostly
absent, and the writer prompt (like the v9 debugger statement rule) banned specific names/amounts. Hypothesis H6: the writing RULE is the
bottleneck — if the writer is asked to keep policy-level specifics, its lessons carry the piece and fix the decision.
Claim level: writer-prompt effect at the next decision (oracle timing, replay), not end-to-end task success.

## 2. Change (lessons_v6.py vs lessons_v5.py, diff = one prompt sentence)
v5: "Do not mention customer names, account or transaction IDs, or amounts specific to these runs."
v6: "Be specific about the bank's POLICY: name the exact policy facts that decide the right action (for example which merchants, products
or categories a rule includes or excludes, exact policy thresholds, tiers or limits, the order in which steps must be done, or what value
a form field must hold). A lesson that only says "check", "verify" or "confirm" is not useful. Do not mention customer names, account or
transaction IDs, dates, or amounts of these customers' own transactions."
Same inputs (k = 2 runs, transcript 150k, verifier_summary.render + ahe_view), same 24 keys, same model (claude-haiku-5-5, thinking off).
The listed example kinds come from v2b–v4 (types of missing pieces that worked) — disclosed: they are generic kinds, no task content.
The pass/fail CONTRAST variant the user also asked for is NOT feasible: 5 of the 6 source tasks have 0 passing runs (inventory_v5.json).

## 3. Design (make_jobs_v6.py -> run/jobs_v6.jsonl, 504 jobs; same 28 contexts, header, engine as v5)
Arms (k = 6; samples 0–2 lesson half a, 3–5 half b): BA6 = neutral filler length-matched to the SpecX lesson (concurrent control);
SpecS = v6 lesson from the same task, other pool; SpecX = v6 lesson from the paired task (020↔027, 085↔086, 054↔061), other pool.
v5 arms (B, BA, Hand, AutoS, AutoX) are reused from run/results_v5.jsonl, not rerun. Executor = local Qwen 27B on job 254201.
Engine frozen (FROZEN_v5_engine.sha256). Lessons + jobs frozen in FROZEN_v6_lessons.sha256.

## 4. Outcomes and judges — exactly as v5 (analyze_v5.outcome; judge.py for K020 with one re-run of unparsed, judge_v3.py J061/J054,
judge_v4.py J086); new label files run/judge_v6_{k,j3,j4}.json. Blind hand check of 20 judged v6 messages (stratified), need >= 18/20,
else primary descriptive only.

## 5. Analysis (analysis/analyze_v6.py; frozen before the run)
- Family inclusion: v5 Hand − B CI low > 0 AND Other <= 25% in v5 B, v5 BA and v6 BA6 (control arms only). Changed from v5 (which also
  required Hand Other <= 25% and so dropped K020 at 37%): Hand is not part of the v6 contrast; K020 is the cleanest test of "names allowed".
- PRIMARY 1 (SpecX − BA6), PRIMARY 2 (SpecS − BA6): mean over included families; verdict = analyze_v5.verdict: HELPS if mean >= .20,
  CI low > 0, >= 2 included families with point >= .10, mean without J054 CI low > 0, sensitivity (Other = not fixed) >= .10;
  DOES NOT HELP if CI high < .10; else UNDECIDED. 90% CI, two-stage bootstrap 4000, seed 1215.
- Secondary: SpecS − AutoS and SpecX − AutoX (cross-run vs v5; drift check BA6 − BA), SpecS − SpecX, recovered share vs v5 Hand − BA,
  per family, per lesson half.
- Mechanism (descriptive): share of v5 and v6 lessons containing the missing piece, regex fixed in analyze_v6.PIECE.

## 6. Decidability
Same design, contexts, k, bootstrap and rule as v5, so analysis/sim_v5.py applies (run/simv5_*.log, 100 reps): true effect 0 → HELPS 0%,
DNH 74%; +.20 → HELPS 40%; +.40 → HELPS 100%; J054-only → HELPS 3%. Inclusion of K020 adds a family (power slightly higher).
Fake-data run (run/smoke_fake_analysis_v6.txt): pipeline and verdicts as constructed.

## 7. Interpretation fixed in advance
- P1 HELPS: allowing policy specifics is enough to make automatic lessons work across a near-paired task → change the v9 statement rule.
- P2 HELPS only: works for the task seen, not across pairs → specifics help but are task-bound (transfer is the next bottleneck).
- Neither, and mechanism shows the piece is still missing: the writer cannot FIND the piece from this view (input bottleneck: failure-only
  runs, max_steps without grader detail) — the rule is not the only problem.
- Neither, but the piece is present: lessons carry it yet the executor does not use it (delivery / length / dilution).

## 8. Deviations and disclosures
- The smoke test printed the mechanism counts of the REAL v6 lessons (regex hits per task: 020 0/4, 027 1/4, 054 4/4, 061 1/4, 085 1/4,
  086 0/4) before the run. Lessons and jobs were already frozen; no lesson text was read; nothing was changed after seeing the counts.
- Cost: lessons <= $0.70 (conservative), judge ~$0.2. Executor $0.

## 9. Amendments after REVIEW_v6 (GO, no BLOCKING) and a second read of the night note — written during the v6 run, before any v6 output was read
- S1 mechanism: PRIMARY mechanism measure = blind Haiku coding of every v5/v6 lesson (analysis/mech_code_v6.py, one YES/NO question per task
  written from the Hand notes); the regexes in analyze_v6.PIECE were fixed (054 'CLI' case-sensitive + order; 061 'Before closing…, open…';
  $50.00 / no-$ forms) and are reported as a secondary metric. The early regex counts in §8 used the old buggy regexes.
- S2: the prompt's example kinds map onto the four families and were induced from these tasks' hand notes -> a P1 HELPS is an optimistic
  upper bound for "allow specifics"; changing the v9 rule needs a check on tasks not used to induce the kinds.
- S3: SpecS may copy an answer revealed by the grader text -> P2 HELPS alone supports same-task memory only, not specificity / held-out.
- S4: robustness line with the v5 inclusion rule (K020 out); if it disagrees with the primary, report "depends on K020".
- S5: UNDECIDED (likely if the true effect is ~+.20; §6 power 40%) = "no evidence either way at this size", no claim. P1 HELPS without P2
  HELPS = treat as noise / lesson-specific (report per family and per half), no claim of transfer.
- S6: cross-run secondaries (Spec − Auto, recovered share) are NOT interpretable if drift BA6 − BA has |point| >= .10 or a CI excluding 0.
- NOTEs: the mean-fix* table pools samples (the effects average contexts); sensitivity over included families only; no multiplicity
  correction across the two primaries (as v5). §1–§8 were saved after the smoke run (only §8's disclosure was added after seeing counts).
- Finding (verified, bench_t3.py:296-319): the writer's transcript cuts every KB_search result to 300 chars (other tool results to
  1500, agent text to 800). Counts: the key clause was in the raw search results in 39/48 source runs but survived the cut in 0/48.
  v5 AND v6 share this input. So a v6 null is NOT evidence about the rule alone. Correction of my v5 note: the v5 prompt did NOT ban
  merchant/product names (only customer names, IDs, run amounts); the "no-names rule removed the clause" explanation was wrong.
  Follow-up (separate prereg): v7-A = v6 + full text of the retrieved KB results; v7-B = v7-A + writer-side policy search.
- REVIEW_v7a S1: the v7-A smoke (09:50) also printed the fixed-regex piece counts of the real v6 lessons, while v6 was running (no v6
  output read). mech_code_v6.py was briefly edited (added 'v7a') and restored to the frozen content.

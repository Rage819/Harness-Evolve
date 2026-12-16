# PREREG v5 — do AUTOMATICALLY written lessons help, on the same task and on a paired other task? (12-15 ~07:35, Claude)

12-15: the method must be automated, so this version tests automatically written lessons instead of more hand-written notes.
Executor = local Qwen3.8-27B (job 254201, $0). Haiku: lesson writing (done, <= $0.45 conservative pricing) + message judging (< $0.10).

## 1. Question
v2b–v4 used notes I wrote by hand from the gold (upper bounds, oracle timing). The real pipeline must write the lesson itself from
training runs, and test tasks are unseen, so a lesson only matters if it carries over to a different task. Questions:
- P1: does a lesson written automatically from a PAIRED OTHER task (same mechanism) help at the decision point? (= the test situation)
- P2: does a lesson written automatically from the SAME task's other runs help? (writing quality without the transfer step)
Timing is still oracle (the note is delivered at the recorded decision point); retrieval / when-to-fire is NOT tested here.

## 2. Contexts (unchanged from v2b)
K020 (9 ctx; tasks 020 ×6, 027 ×3), J086 (11; 085 ×3, 086 ×8), J061 (5), J054 (3) — 28 contexts, DIAG runs, two run pools
(E1v2-h0-diag, orion-consist-E1v2h0). Run inventory (run/inventory_v5.json): 020/027/061/085/086 have 8 runs each, all failed;
054 has 8 runs, 5 passed.

## 3. Lessons (REVISED after REVIEW_v5 #1, #3; lessons_v5.py -> run/lessons_v5.json, hashed in FROZEN_v5_lessons.sha256 at once)
Draft 1 (12 lessons, 20k transcript cap, raw verifier tail without the failure summary) was read by me and then DISCARDED because its
input was not what the real debugger sees (kept as run/lessons_v5_draft1.json, unused). Final: 24 Haiku calls (claude-haiku-5-5,
thinking off), one per (task, pool, half); each reads k = 2 runs (as the real debugger, protocol k = 2): the transcript
(bench_t3.transcript, default cap 150k) and the grader text exactly as the v9 loop shows it (main-split2 verifier_summary.render splices
the failure summary, then ahe_view keeps the last 4000 chars / 60 lines; max_steps runs carry no gold detail). Prompt unchanged: ONE
lesson (<= 120 words, When / Do / Why) for OTHER tasks with a similar situation; no names, IDs or run-specific amounts. The
genericity this asks for matches the v9 debugger's own statement rule ("at the level of a reusable type: no task-specific values,
identifiers, amounts, dates, or names of people / products"), so P2 measures the v9-style lesson on the same task, not an unconstrained
task-level note (REVIEW_v5 #4). The final lessons were NOT read before the analysis (only length / format checked: 857–1070 chars, all
start with "When:"). Cost <= $0.69 at conservative pricing. Remaining differences from the real debugger (REVIEW_v5 #11): one Haiku call
instead of the adb agent (25 tool iterations); passing runs of 054 also get their grader text; both pools come from the same h0.

## 4. Arms, k = 6 -> 840 jobs (make_jobs_v5.py -> run/jobs_v5.jsonl)
- B: neutral filler, length-matched to Hand.
- BA (REVIEW_v5 #5): neutral filler, length-matched to the AutoX lesson of the sample — the control for both Auto arms (AutoS lessons
  differ from AutoX in length by < ~200 chars).
- Hand: best hand note, fixed in advance: K020 = D (verbatim clause, v2b); J061 / J054 = v3 R; J086 = v4 R (chosen before v4's result).
- AutoS: lesson from the SAME task, written from the OTHER pool's runs (the context's own run is never in the writer's input).
- AutoX: lesson from the PAIRED task (020<->027, 085<->086, 054<->061), OTHER pool.
- Samples 0-2 of a context get lesson half a, samples 3-5 half b (2 lessons per cell; lesson-level variance is only partly reflected
  in the CI — the claim is about THESE 24 lessons).
Header: K020 reply header; J families write header + held-back action (as v2b–v4). Engine: run_replay_v3.py (gate=None).

## 5. Outcome and analysis (analysis/analyze_v5.py; fake-data check run/smoke_fake_v5_check.out: 0 mismatches, hand = code)
- K020: reply judged by analysis/judge.py (v2b K020 rubric): RIGHT Correct, WRONG Wrong, NONE Other.
- J061 / J054: analyze_v3.outcome with analysis/judge_v3.py labels. J086: analyze_v4.outcome with analysis/judge_v4.py labels (NONE Other).
- transfer = Wrong everywhere; empty message / cap / other write = Other.
fix* = P(Correct or DefRight | decided). Family effect = mean over contexts of (arm - B); PRIMARY = mean of the 4 family effects.
90% CI two-stage bootstrap (runs within family, then samples within cell), 4000 draws, seed 1215.
- Family inclusion (REVIEW_v5 #2, R2-2): a family enters the primary only if Hand - B has CI low > 0 AND Other <= 25% in each of B, BA
  and Hand (Other caused by the Auto arms does not exclude a family; it enters through the sensitivity). Families out are reported
  descriptively (effects vs B and vs BA). Fewer than 2 included families -> the verdict cannot be HELPS (R2-1).
- PRIMARY 1 (AutoX - BA), PRIMARY 2 (AutoS - BA), each = mean over included families. HELPS if mean >= 0.20, CI low > 0, >= 2 included
  families with point >= 0.10, (if J054 is included) the mean without J054 has CI low > 0, and the sensitivity mean (Other counted as
  not fixed; over all families with Hand - B CI low > 0) >= 0.10; DOES NOT HELP if CI high < 0.10; else UNDECIDED.
- Secondary: (Auto - B), (BA - B), (AutoS - AutoX), positive control (Hand - BA), recovered share (Auto - BA)/(Hand - BA) if the control
  CI low > 0, per-family effects, per lesson half.
- Codings that differ from v2b (disclosed, REVIEW_v5 #9): K020 transfer = Wrong (v2b: Other); K020 judge NONE = Other (v2b: Defer).
  judge.py does not re-judge its 'NONE?' (unparsed) labels: before the analysis, such keys are deleted and judge.py re-run once.
Judge checks: J/K judges were validated before (v2b 38/40, v3 19/20, v4 dev 9/9); here I hand-label 20 random judged messages blind
to arm (stratified by family where available); need >= 18/20, else the primary is descriptive only.

## 6. Decidability (analysis/sim_v5.py, exact revised rule incl. inclusion step, 100 reps per scenario, bootstrap 300; run/simv5_*.log)
B = BA per family K020 .06 / J086 .33 / J061 .05 / J054 0; Hand .9/.9/.6/.7; context offset U(-.15,.15); Other 10%:
| scenario (true Auto - BA) | HELPS | UNDECIDED | DOES NOT HELP |
|---|---|---|---|
| 0 in all families | 0% | 26% | 74% |
| +.10 in all | 0% | 94% | 6% |
| +.20 in all | 40% | 60% | 0% |
| +.40 in all | 100% | 0% | 0% |
| +.80 in J054 only | 3% | 90% | 7% |
| +.20 in all, K020 Other 35% (K020 excluded) | 36% | 64% | 0% |
The design separates large effects from none; +.10–.20 is mostly UNDECIDED (REVIEW_v5 #12).

## 7. Interpretation fixed in advance (REVISED after REVIEW_v5 #8)
Scope: 28 contexts of 6 DIAGNOSTIC tasks (tau3-split/split.json "diagnostic", not the sealed 32 test tasks; NOT evolution/train tasks);
next decision; oracle timing; these 24 lessons. Pairs are not equally "new": 020<->027 are nearly the same scenario (same card, same
exclusion clause, same Hand note); 085<->086 share the liability rule; 054<->061 share only the class "one request blocks another".
- P1 HELPS: lessons written automatically from the debugger's view of a paired task help at the decision point -> the automated writing
  step is viable at least for near pairs; the next bottleneck is when to fire. Per-pair results say how far it reaches.
- P2 HELPS, P1 not: the writer produces useful lessons for the task it saw, but they do not carry to the paired task.
- Neither HELPS: lessons written from this view (mostly failure-only tasks, truncated runs without grader detail, a rule against
  task-specific values) do not supply the missing piece; whether better input (pass/fail contrast, DB diff) or a different statement
  rule would fix that is NOT decided here.

## 8. Disclosures
- Draft-1 lessons were generated and read before this plan was finalised, then discarded for the input mismatch (REVIEW_v5 #1); the final
  24 lessons were generated once after the fix and not read.
- Task status checked (REVIEW_v5 #8): the 6 tasks are "diagnostic" in tau3-split/split.json (the split of the τ³ test-eval prereg
  12-11); main-split2/split.json (12-05) lists them under "test" but is superseded; the sealed test set (32) is untouched.
- v4 (J086 hand notes) is still running while this plan is written; its result is not used here (Hand for J086 = v4 R, fixed now).
- Main output -> run/results_v5.jsonl (new); after the run assert 840 rows, unique job_ids; FROZEN_v5 hashes before launch.
- REVIEW_v5 Round 2 (NO-GO only for R2-1): fixed R2-1 (always pass family points; < 2 included families cannot be HELPS) and R2-2
  (Other gate on B/BA/Hand only; sensitivity over Hand-pass families); docstrings updated. Done right after launch (07:52; jobs/lessons/
  engine unchanged, FROZEN_v5_lessons/engine), before any v5 output was read. Sim note: sensitivity downgrade not simulated.

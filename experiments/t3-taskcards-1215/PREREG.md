# PREREG t3-taskcards-1215 — three review items on ALL training tasks (12-15)
Scope: 65 TRAIN|DIAG tasks of τ³ banking (evolution 30 + diagnostic 35; split.json). Test 32 never loaded (per-task files by whitelist;
run directories filtered by task id before opening). Cost cap: Haiku $1.5 (policy entries only); everything else $0, Slurm CPU.

## A. Per-task causal cards: query Q, harness H, execution record h, outcome Y  (DONE, deterministic, $0)
- A1 sandbox (sandbox.py): gold writes executed in the real tau2 env; pairwise reorder/drop -> code-level order dependencies (NEG: X
  done first makes Y fail; POS: Y fails without X). Result: 64/65 tasks gold replays cleanly; task_083 gold itself is invalid (missing
  required argument) -> benchmark data bug, reported. 20/65 tasks have >= 1 order dependency; 7 distinct NEG pairs.
- A2 cards (build_cards.py -> run/cards.json): Q (user scenario + required docs), gold writes + deps, pass counts per harness pool
  (h0 pools + v9 rounds 00–05), census failure labels / first divergence / governing clause, and an order-violation count
  (run executed X successfully before Y, and Y never succeeded afterwards).
- Reported descriptively (no decision rule): violating runs pass 0/11 vs non-violating 32/117. NOT a causal claim: in most violating runs
  Y was never called at all, so 'missed Y' explains the failure equally well (REVIEW). Only the env edge itself (X first -> Y errors) is
  code-verified, by the sandbox.
- Not claimed: per-task harness effect (2 runs per v9 round per task -> undecidable; stated as such).

## B. Explicit memory entries m = (E_m, D_m, trigger γ_m, scope S_m)  (memory_build.py, analysis/check_memory.py)
- Code entries: deterministic from the 7 NEG pairs; E verified by sandbox (evidence_level 'code-verified').
- Policy entries: Haiku writes 1 entry per task with a census decision (46 tasks), input = census notes + gold write names + the task's
  required KB docs (≤16 docs × 2500 chars). Must cite doc id + verbatim quote. evidence_level 'L1 (observational census)', except
  tasks with replay evidence (061/054 L2-local; listed, not re-tested here).
- Checks (deterministic): V1 quote verbatim in cited doc and doc ∈ source task's required docs; V2 no customer specifics (gold argument
  strings) in the entry text; V3 trigger tool exists.
- Decision: B PASSES if V1∧V2∧V3 hold for ≥ 80% of policy entries; FAILS if < 60%. Plus my hand check of 10 random valid entries
  (E true per doc, D consistent with gold): report k/10; ≤ 6/10 => entries not usable as stated.
- Not tested here: whether D_m HELPS when injected (needs GPU replay; listed as hypothesis with the planned test: next-decision replay
  arms with leave-task-out retrieval).

## C. Similarity between (Q, execution record h up to the decision point, pending action ã) and memory entries  (analysis/similarity.py)
- Runs: 340 h0 runs (round_00 + 2 diag h0 pools). Decision point = first state-changing call. Leave-task-out: a run of task t sees only
  entries whose source tasks exclude t.
- Similarity functions: S_Q (BM25 query only), S_QH (BM25 query + record text + tool names + retrieved doc ids), S_struct_h (overlap of
  entry keys {trigger tool, also_needs, doc id} with record {tools unlocked/called, doc ids retrieved}), S_struct_a (+ pending action ã).
- Ground truth (task data only): APP(t,m) = code: both tools in t's gold writes; policy: trigger tool in gold writes AND doc id in t's
  required docs. NEED(r,m) = APP and run r failed with census first-divergence tool = m's trigger tool / also_needs.
- Metrics: per-run AUC and hit@3, mean over runs, 90% two-stage bootstrap CI (tasks, runs; 4000; seed 1215). Also *_within_tool: only
  candidates sharing the trigger tool of a relevant entry (specificity beyond "which tool"). Paired AUC differences S_QH−S_Q,
  S_struct_h−S_QH, S_struct_a−S_struct_h.
- Directional hypotheses (qualitative; decision = CI side):
  C1 the query alone already retrieves applicable memory: S_Q AUC(APP) CI low > .5.
  C2 the execution record adds information: AUC S_QH − S_Q CI low > 0 (or best record-based function − S_Q).
  C3 specificity: within-tool AUC of the best function CI low > .5; if not, similarity only recognises the tool, not the condition.
  Each reported as supported / not supported / undecidable (CI spans the threshold).
- Caveat stated up front: APP uses gold tools and required docs; record-based functions see the tools the agent unlocked, which
  correlate with gold tools by construction of a good run — so C1/C2 on APP measure "can we recognise the relevant situation", not
  "does retrieval improve outcomes" (the latter = GPU replay, hypothesis).
- Smoke test of similarity.py used FAKE entries only (smoke/); no real entry was scored before this prereg.

## Amendments after REVIEW.md (NO-GO; all fixed before any real entry was built or scored)
- B1 (circularity): decisions use only the pre-specified S_Q and S_QH. C2 = AUC(S_QH) − AUC(S_Q) CI low > 0. C3 = within-tool AUC of
  S_QH CI low > .5. S_QH_text (record text only, no tool names / doc ids) secondary. S_struct_* are descriptive upper references
  only (they share keys with APP), never used for a verdict. C1 unchanged (S_Q AUC on APP CI low > .5).
- B2 (V2 false positives): only gold argument values (strings or numbers, len >= 3) that occur in NO KB document are treated as customer
  specifics. Added V4: trigger tool ∈ source task's gold writes ∪ census first-divergence tools.
- B3 (code entries invisible): an entry is visible to task t iff its source tasks minus {t} is non-empty.
- NEED requires a non-empty first-divergence tool. Decision point: first call to one of the 36 state-changing tools (step-2 list);
  for a customer-side write the record stops before the agent's last message preceding that call; runs without a decision point (89)
  are excluded from C. 251 runs remain.
- Aggregation: per-task mean over its runs, then mean over tasks; bootstrap over tasks (runs resampled within task). hit@3 = expected
  value under random tie-breaking; random baseline hypergeometric.
- Sensitivity: leave-template-family-out (>= 1 shared gold write tool and required-doc Jaccard >= .3).
- B content check: an independent agent blind-checks 15 random valid policy entries against the cited doc and the source task's gold
  (E supported by the quote / doc? D consistent with gold? trigger sensible?). Usable if >= 12/15; <= 9/15 => entries not usable as stated.
- memory_build: API errors caught, incremental save; census-cited docs placed first, up to 24 docs × 2000 chars.
- Smoke tests on FAKE entries only (smoke/).
- check_memory: deterministic format repair — 'trigger'/'scope' nested inside D/E by a brace slip are lifted to top level (content unchanged); counted and reported.
- similarity.py: format coercion — a plain-string D/scope is wrapped as {'statement'|'applies_when': text} (crash found on first real run, before any output).

## D. Optimisation step driven by the C result (12-15: optimise from tested results, not from the draft formulas)
C showed raw execution-record text HURTS retrieval (S_QH − S_Q −.056 [−.085, −.027]). analysis/sim_opt.py tests 6 pre-listed ways of
using the record (customer text only, agent text only as control, condition-field matching, pending-action gating, not_when penalty)
against V0 = S_Q. Tasks split 50/50 (seed 1215, stratified by split) into DEV and CONFIRM. Variant chosen on DEV by NEED AUC (tie: APP).
CONFIRM, read once: best − V0 on NEED and APP (task-mean, 90% CI). Decision: "record use improved" if the NEED diff CI low > 0;
"no gain from these record uses" if CI high < .02; else undecided. $0, deterministic. No variant added after seeing DEV numbers.
- REVIEW_D fixes (before running): continuation lines assigned to the last speaker; V5 never selectable (its key = NEED's key; reported
  descriptively); dev/confirm run and task counts printed; verdict printed automatically; CONFIRM NEED tasks < 10 => undecided.

## E. Memory entries v2, driven by the v1 blind check (7/15 usable; prereg threshold <= 9/15 => v1 entries NOT usable as stated)
v1 failure types: D wrong in its own source task (5/15), trigger on a tool the failing agent never calls (5/15), E adds rules not in the
cited doc (3/15). memory_build_v2.py fixes exactly these: writer sees full correct actions + situation; trigger.type reply|tool (tool only
if the agent itself called it wrongly in census runs); E restricted to the quote; a separate Haiku verifier checks D against the source
task's correct actions and E against the doc, one revision with the verifier's reason, entries failing twice are kept but flagged.
Same deterministic checks V1–V3 (V4 for type=tool: tool ∈ agent_tools). Cost cap $1.5.
Evaluation = a NEW independent agent blind-checks 15 random v2 entries (seed 1216, sampled among entries passing deterministic checks
AND the verifier), same three criteria as v1 (trigger_ok for type=reply judged on whether the cue marks the right moment).
Decision: improved if usable >= 12/15; not improved if <= 9/15; between = partial. The verifier pass rate itself is NOT evidence (same model).
Similarity for v2 entries: APP uses about_tool (census divergence tool) in place of trigger tool; rerun of similarity.py on v2 entries is
descriptive (method unchanged).
- REVIEW_E fixes (before running): gold arguments shown with placeholders (<ID>/<AMOUNT>/<DATE>/<EMAIL>/<PHONE>; policy-valued fields
  liability/fee/limit/rate/tier keep values); reads unwrapped from call_discoverable_* before filtering; D must be a conditional rule
  ("if <policy condition>, do X; otherwise Y") and the verifier adds q3 "hard-codes this task's outcome?"; the passing attempt is kept;
  API errors counted; task order shuffled (seed 1215) so the cap does not cut systematically; fake tool names dropped from agent_tools;
  q2 compares E.statement with E.quote.
- Blind check sample: 15 random v2 entries among ALL entries that pass the deterministic checks (verifier result NOT used for sampling);
  verifier pass rate reported. Added criterion transfer_ok: for each sampled entry the checker also opens one sibling TRAIN|DIAG task
  with the same about_tool (random, seed 1216) and judges whether following D there would be right or correctly not applied.
  Decision unchanged (usable = E_ok ∧ D_ok ∧ trigger_ok; >= 12/15 improved, <= 9/15 not); transfer_ok reported as k/15.

## F. Memory entries v3, driven by the v2 blind check (10/15 usable; all 5 failures in D) — 12-15
v2 D failure types: prohibitions/exclusions not in the doc (#1, #10), one task's specifics generalised (#4), wrong else-branch (#8),
two unrelated rules merged (#9); plus J061-type constraints that live only in tool code (replay: never fixed by doc lessons).
memory_build_v3.py (= v2 + exactly these changes): D.support = verbatim support for every clause (doc / tool code / correct-action
line); 'otherwise' and prohibitions only with support; ONE rule per entry; writer sees up to 2 SHOWN sibling tasks (TRAIN|DIAG tasks whose
correct actions use the same about_tool; seed '1217|tid'; one sibling HELD OUT and never shown) and the source code of the source task's
correct write tools; E may cite 'code:<tool>'. Verifier adds q4 (contradicts a shown sibling?) — one revision only, not evidence.
Same model/cap (Haiku, $1.5), same task order (seed 1215).
Deterministic checks (analysis/check_memory.py): V1 extended to code citations; new V5 = every support string verbatim in the source
task's docs / its write tools' code / the correct-action lines of source + shown siblings. Regression: v2 file -> same 33/46 valid.
Evaluation = a NEW independent agent blind-checks 15 random v3 entries among those passing V1–V5 (seed 1218), SAME criteria and SAME
instructions as BLINDCHECK2 (E_ok, D_ok, trigger_ok; usable = all three), transfer_ok judged on the HELD-OUT sibling (never shown to the
writer); entries without a held-out sibling get transfer NA. Decision: improved if usable >= 12/15; not improved if <= 9/15; else partial.
Secondary: valid count (v2: 33/46); share of entries citing code; transfer_ok k/n on held-out siblings (v2: 10/12, but v2 siblings were
not held out from anything — comparable only in direction).
- REVIEW_F fixes (before running): code in the prompt declared an EXTRA change (not from BLINDCHECK2; motivated by J061 replays) —
  code-citing and doc-citing entries reported separately; tool code without docstring, 6000 chars per tool (S2: the balance/error checks
  were cut before); V5: v3 entries without support fail (S3), each support >= 5 words and >= 1 support from a doc or code (S4); curly
  quotes normalised (S5); V2 covers shown siblings' customer specifics (S6); PV3 replacement asserted (S7); smoke 5 FAKE cases pass as
  expected (smoke/fake_v3_checked.json); v2 regression still 33/46 valid.
- Blind-check decision (REVIEW_F, against filtering artefacts): IMPROVED only if usable >= 12/15 AND valid x usable/15 > 22 (v2: 33 x 10/15
  = 22, i.e. more expected usable entries overall); NOT improved if usable <= 9/15; else partial. transfer_ok additionally labelled with
  whether D's condition holds in the held-out sibling (applies / correctly not applied). Note: with true usable rate = v2's 2/3, P(>= 12/15)
  ≈ .21 — a single 12/15 is weak evidence and is reported as such.
- RESULT F (12-15): v3 valid 15/46 (v2 33/46; V1 quote not verbatim 22, V5 unsupported 23, unparsed 5, code-citing 0/4 valid); blind check
  (run/BLINDCHECK3.md) usable 4/15 -> NOT improved (<= 9/15); transfer_ok 11/12 on HELD-OUT siblings. Calibration: same checker
  instructions re-applied to the v2 sample (run/BLINDCHECK2_RECAL.md): usable 8/15 (orig 10/15), transfer 10/12. Same-criteria v3 vs v2:
  4/15 vs 8/15 and 15 vs 33 valid -> v3 is not better, direction worse. Failure types persist (v3: prohibition 4, specific 4, else 2, merge 1;
  v2 recal: 2, 2, 1, 2): more information + support requirement did NOT remove free-generation errors.

## G. Memory entries v4 — EXTRACTIVE D (12-15)
Why: v3 not improved (same-criteria blind check v3 4/15 vs v2 8/15); free-written D keeps the same four errors; asking for verbatim
support produced fabricated quotes. Replays v3/v4: J errors are fixed by ACTION-LEVEL content (R-F +.56 [.41,.71]; J086 +.33; R-Rd = 0).
memory_build_v4.py: the program cuts the source task's cited docs, its correct write tools' code (if/Error/must lines) and its other
required docs into numbered sentences (cap 240, in that order); Haiku only selects 1-3 sentence ids + an action slot (tool ∈ correct
writes; field/value with value verbatim in the selected sentences; 'before' ∈ correct writes) + trigger + scope; the program assembles
E (= first selected sentence) and D ("Rule: <sentences verbatim>. Action: <tool ...>"). Shown/held-out siblings as v3. No verifier.
Cap $1.0, same task order. Smoke (FAKE outputs): assembly passes a correct selection, rejects a value not in the rule and a made-up tool.
Validity = V1–V4 as before + V6 (no structural problem). Blind check: NEW agent, SAME instructions as BLINDCHECK3/BLINDCHECK2_RECAL
(seed 1219, 15 random valid entries; transfer on held-out sibling).
Decision vs the same-criteria v2 baseline (8/15, 33 valid): IMPROVED if usable >= 12/15 AND valid x usable/15 > 17.6;
NOT improved if usable <= 8/15; else partial. (Pre-specified: with true rate 8/15, P(>= 12/15) ≈ .06.)
- REVIEW_G fixes (before running): B1 no truncation (cap 2000 > max 660 candidates), order cited docs -> other required docs -> code;
  cap $1.5. B2 action slot checked against the source task's correct actions (order of tool/before, argument name exists, policy value
  agrees unless the gold value is a placeholder). B3 string ids coerced, "null"/"None" strings = null. Tasks without correct writes
  excluded (3) and reported. Smoke (FAKE): correct selection OK; wrong value, wrong order, made-up tool all rejected.
- Blind check (REVIEW_G suggestion, adopted): ONE new checker scores 15 random valid v4 entries (seed 1219) MIXED and shuffled with the
  15 v2 entries of BLINDCHECK2 (labels hidden, same instructions); decision uses this same-checker comparison: IMPROVED if v4 >= 12/15
  AND v4 - v2 >= 3 AND valid_v4 x usable_v4/15 > 33 x usable_v2/15; NOT improved if v4 <= v2; else partial.
- RESULT G (12-15): v4 valid 16/43 (value not in selected sentences 15, trigger tool 10, order/before 8). Mixed same-checker blind check
  (run/BLINDCHECK4MIX.md, key run/blindcheck4mix_KEY.json; format differs, so not fully blind): usable v4 4/15 vs v2 6/15 -> NOT improved.
  Failure types by version: v4 = irrelevant rule sentence 5, task-specific action 5, other 1 (0 prohibition / else / merge);
  v2 = prohibition 3, merge 3, else 1, specific 1, irrelevant 1. Extraction removed the wording errors but not the two core ones:
  picking the governing rule, and an action that is only right for the source task.

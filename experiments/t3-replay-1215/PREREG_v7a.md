# PREREG v7-A — does restoring the retrieved policy text to the lesson writer make its lessons work? (12-15, before any v7-A output)

## 1. Question and why
A check found (verified, causal-evolve-v9/bench_t3.py:296-319) that the writer's transcript cuts every KB_search result to 300 chars; the
key clause was in the raw search results in 39/48 source runs but survived in 0/48 (count from that check). v5 and v6 writers both used that cut.
H7A: lessons fail because the evidence is lost before writing; with the full retrieved text the writer's lessons carry the piece and fix
the decision. User OK ("ok", 12-15 ~09:45). Claim level: L2-local (next decision, oracle timing), not task success.

## 2. Change (lessons_v7a.py vs lessons_v6.py): input only
Same prompt as v6 (policy specifics asked for), same model, keys, k = 2 runs, grader view. The transcript shows every KB document the
executor retrieved IN FULL (bench_t3.kb_text without per-document cap), first occurrence per run; repeats point back
("(document <id> shown above)"). Selection is automatic (exactly what the executor retrieved; no hand-picked clauses). Per-run cap 250k
chars (mean 170k vs 30k before; some runs hit the cap and get a middle cut — disclosed). Writer input 70k–186k tokens per call.
Lessons generated 09:40, hashed at once (FROZEN_v7a_lessons.sha256), not read. Cost <= $3.05 conservative.
Note: 020/027 — per that check the 9 replayed K020 contexts never retrieved the exclusion, but 7/16 source runs did; K020 is kept, and the
key secondary is also reported without K020.

## 3. Design (make_jobs_v7a.py -> run/jobs_v7a.jsonl, 504 jobs; same 28 contexts / headers / engine as v5–v6)
BA7 (filler, length of the SpecX7 lesson; concurrent control), SpecS7 (same task, other pool), SpecX7 (paired task, other pool); k = 6,
samples 0–2 half a, 3–5 half b. v5 (B, BA, Hand, AutoS, AutoX) and v6 (BA6, SpecS, SpecX) results reused.
v7-A may run concurrently with the tail of v6 on the same vLLM server (job 254201).

## 4. Outcomes / judges: as v5–v6 (analyze_v5.outcome; judge.py K020 with one re-run of unparsed; judge_v3.py; judge_v4.py); labels
run/judge_v7a_{k,j3,j4}.json; blind hand check of 20 v7-A messages (>= 18/20, else descriptive only).

## 5. Analysis (analysis/analyze_v7a.py, frozen before the run)
- Inclusion: v5 Hand − B CI low > 0 AND Other <= 25% in B, BA, BA6, BA7.
- PRIMARY 1 (SpecX7 − BA7), PRIMARY 2 (SpecS7 − BA7): analyze_v5.verdict (HELPS: mean >= .20, CI low > 0, >= 2 included families
  >= .10, without-J054 CI low > 0, sensitivity Other = not fixed >= .10; DOES NOT HELP: CI high < .10; else UNDECIDED).
  Robustness line with K020 out ("depends on K020" if it disagrees).
- KEY SECONDARY (the v7-A vs v6 question): D_S = (SpecS7 − BA7) − (SpecS − BA6), D_X = (SpecX7 − BA7) − (SpecX − BA6), each arm against
  its own concurrent control (removes run drift); over included families and over the families without K020. Not a verdict; CI reported.
  Drift BA7 − BA6 reported.
- Strict view, per family: P(Correct) and P(DefRight) over ALL samples (not only decidable ones), for BA7 / SpecS7 / SpecX7 / Hand.
- Mechanism: Haiku coding (analysis/mech_code_v6.py, extended to v7a; same questions) = primary; fixed regexes secondary.
- Per family, per lesson half.

## 6. Decidability: same design, k, contexts, bootstrap and rule as v5/v6 -> analysis/sim_v5.py applies (true 0: HELPS 0%, DNH 74%;
+.20: HELPS 40%; +.40: HELPS 100%). Fake-data run: run/smoke_fake_analysis_v7a.txt (pipeline + verdicts as constructed).

## 7. Interpretation fixed in advance
- P1 or P2 HELPS and D > 0 with mechanism coding showing the piece in v7-A lessons (more than v6): evidence loss in the writer input was a
  real bottleneck -> fix the transcript cut in the v9 debugger input (and check whether the real v9 debugger has the same cut).
- P2 HELPS only: same-task memory works once evidence is kept; transfer to the paired task is the next bottleneck. The writer may copy
  grader-revealed answers -> P2 alone does not support held-out claims.
- Neither HELPS, piece now present in lessons: the executor does not use it in this lesson form/length (delivery) — v2b–v4 hand notes
  were short and targeted.
- Neither HELPS, piece still absent: the writer cannot find/extract it even from full text (extraction bottleneck) -> v7-B (writer-side
  policy search) or more targeted selection.
- UNDECIDED: no evidence either way at this size (power ~40% at +.20).
- Caveat inherited from v6 (REVIEW_v6 S2): the prompt's example kinds were induced from these tasks' hand notes -> optimistic bound.

## 8. Amendments after REVIEW_v7a (GO), written right after launch, before any v7-A or v6 output was read
- S1 disclosure: the fake-data smoke (09:50) printed the regex "piece" counts of the REAL v5/v6/v7a lessons (analyze_v7a.py mechanism
  block), 26 s before this prereg and FROZEN_v7a_analysis were saved; §7 was written after that print. Lessons and jobs were frozen before.
  Future smokes use fake lessons.
- S2: mech_code_v6.py restored to its frozen v6 content; the v7-A coder is analysis/mech_code_v7a.py (same questions, adds v7a) ->
  run/mech_code_v7a.json, read by analyze_v7a.py.
- S3: analyze_v7a prints the v6 completion count; if v6 < 504, the key secondary (difference of differences) is descriptive only.
- N1 (truncated runs, dedupe before cut), N4 (label wording fixed), N5 (input also got longer: a null D needs the mechanism coding to
  separate "evidence missing" from "evidence present but not used"), N6 (lessons exceed 120 words in both v6 and v7-A) noted.

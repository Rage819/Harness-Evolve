# PREREG t3-loopbreak-1215 — does a harness change that breaks knowledge-base search loops change the execution record and the outcome?
(12-15; causal edge H -> execution record -> Y for mechanism P = 15% of h0 failures. TRAIN|DIAG only.)

## Question / claim level
Harness-level intervention, executor fixed (Qwen3.8-27B, local vLLM), env fixed. Claim: in tasks where h0 fails by KB-search loops,
withdrawing a looping KB_search call once and telling the agent the KB has nothing new (i) shortens loops / reduces max_steps endings
(mediator) and (ii) raises the pass rate. Direction-level, these 7 tasks only.

## Design
- Tasks: the 7 TRAIN|DIAG tasks with >= 2 h0 failures labelled P (mechanism census, t3-causal-1214): 063 (P 8), 059 (5), 056 (3),
  057 (3), 067 (2), 080 (2), 066 (2). h0 recorded pass: 0/8, 2/8, 4/8, 3/8, 0/2, 2/8, 0/2.
- Arms (k = 8 each, paired tau3 seed per task = 2215 + task number): H0 = tau3-ladder ws v47de9a54f791 (byte copy);
  LOOP = H0 + mw/loopbreak_t3.py (after_model: if the model calls KB_search while the last 4 KB results contained no unseen doc id,
  withdraw that call once, add a fixed note, force_continue; <= 3 vetoes per run; no model calls).
- Detector calibration on recorded h0 runs ($0, offline_streak.py): streak >= 4 occurs in 34/38 max_steps runs, 20/122 passed runs,
  14/180 other failures.
- User simulator = benchmark default (Haiku), ~$0.002/run, 112 runs ≈ $0.25, CAP $1.0 (drive2.py, shared claim).
## Outcome and decision (analyze.py, frozen before the run)
PRIMARY LOOP − H0 pass rate, mean of per-task differences, 90% bootstrap CI over tasks (4000, seed 1215). HELPS if CI low > 0; DOES NOT
HELP if CI high < .05; else UNDECIDED. MEDIATOR: max_steps share LOOP − H0 (expected negative if the mechanism is right). Reported:
runs with >= 1 veto, per-task table. Mechanism reading: mediator drops but pass does not -> loops are a symptom (agent lacks a way
forward), not the cause.
## Decidability (sim_decide.py, run/sim_decide.txt)
k = 8, 7 tasks, P0 as above: P(HELPS) = .46 / .86 / .98 for d = .1 / .2 / .3; false positive at d = 0: .07. Decisive for d >= .2.
## Smoke
1 task × each arm × k = 1 before the main run: loopbreak.jsonl init present, detector/veto events logged when triggered, H0 unchanged.

## Amendments after REVIEW.md (NO-GO; fixed before running)
- Decidability: PRIMARY 1 = execution record (max_steps share, LOOP − H0): CHANGES RECORD if CI high < 0; NO CHANGE if CI low > −.10.
  PRIMARY 2 = pass: HELPS if CI low > 0; DOES NOT HELP if CI high < +.10; else UNDECIDED. k = 12 per arm (168 runs ≈ $0.35, CAP $1.0).
  Sim (run/sim_decide.txt): record d = .2 -> P(CHANGES) .96, d = 0 -> P(NO CHANGE) .65 (FP .09); pass d = .2 -> .91, d = .1 -> .52,
  d = 0 -> P(DOES NOT HELP) .65 (FP .10).
- Detector reads only TOOL messages; up to 3 withdrawals per run (wording fixed); analyze excludes error terminations; drive2 CAP default 1.0.
- Claim limited to the intervention PACKAGE (withdraw + note); no placebo note arm, so pause/note effects are not separated.
- Smoke: task_063, both arms, k = 2, before the main run (run/smoke, not analysed).
- Launch only when a GPU job is free of t3-memreplay drivers (no oversubscription).

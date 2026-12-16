# PREREG t3-memreplay-1215 — full-episode replay: does injecting retrieved causal memory fix τ³ banking failures?
(12-15. TRAIN|DIAG tasks only; test sealed.)

## Question
When the agent gets the 2 memory entries retrieved from the customer's first message (entries written from OTHER tasks), does
the task pass more often than with 2 random entries in the same note format?

## Design
- Tasks: the 36 TRAIN|DIAG tasks with h0 pass rate < 1 and >= 1 applicable entry from another task (t3-taskcards APP rule);
  task_083 excluded (its gold is invalid in the sandbox). List in rows_g0/g1.tsv.
- Memory: entries.json = 7 code entries (sandbox-verified) + 33 policy v2 entries passing deterministic checks (blind check of v2:
  10/15 usable, all E and trigger correct, D problems in 5/15 — run as is, this is the current method).
- Arms (same harness h0 = tau3-ladder ws v47de9a54f791, byte-identical copy; ws_mem / ws_rand add ONE middleware mw/memnote_t3.py):
  MEM  k=6: note with the BM25 top-2 entries for the customer's first message, leave-task-out (entries from this task never shown)
  RAND k=6: note with 2 random eligible entries (seeded by task), same header/format
  H0   k=2: no note (concurrent drift reference)
  Note = one user-role message inserted right after the customer's first message, kept for the episode.
- Executor Qwen3.8-27B (local vLLM, 2 GPU jobs 254741/254742, tasks split by parity, all arms of a task on the same GPU),
  user simulator = benchmark default (Haiku via AHE τ³ config he-tau3-loop-s730), paired tau3 seed per task (1215 + task number).
- Offline check: retrieval top-2 contains an applicable entry in 53% of h0 first messages vs random 10%.

## Outcome and decision (analyze.py, frozen before the run)
Pass = tau2 reward >= 1 (benchmark DB check). PRIMARY = MEM − RAND, mean over tasks of per-task pass rates, 90% CI bootstrap over
tasks (runs resampled within task per arm), 4000, seed 1215. HELPS if CI low > 0; DOES NOT HELP if CI high < .05; else UNDECIDED.
Secondary: MEM − H0, RAND − H0 (k=2 → descriptive); MEM − RAND on retrieval-hit vs miss tasks (mechanism: help should be on hit tasks).
Delivery check: runs of MEM/RAND without a 'deliver' event are counted and reported; if > 10% the primary is reported as invalid.

## Decidability (sim_decide.py, see run/sim_decide.txt)
## Cost / time
User simulator ≈ $0.0044 per run (mean of 400 recorded runs); 36 × 14 = 504 runs ≈ $2.2; hard cap CAP=$4 (drive.py, checked before
each row). ~3–4 h on 2 GPUs (16 sessions each).
## Smoke (before the main run)
1 task × each arm × k=1 on one GPU: check memnote.jsonl deliver event, the note appears in the agent's messages, H0 unchanged; smoke
runs are moved out of run/rows and not analysed.

## Amendments after REVIEW.md (NO-GO; fixed before the main run)
- B1: strict leave-task-out in the middleware (an entry is never shown to a task listed among its source tasks; affects the code
  entries C01–C07). Candidate set recomputed under the strict rule: still the same 36 tasks.
- B2: decidability (sim_decide2.py, run/sim_decide.txt; bootstrap over tasks as in analyze.py): k=6, 36 tasks, effect on the 53% of
  tasks where retrieval hits: P(HELPS) = .57 / .82 / .91 for d = .10 / .15 / .20; d = 0 -> P(HELPS) = .07 (false positive),
  P(DOES NOT HELP) = .62. Decisive for d >= .15 (the decision-point replays gave +.22 for transferred lessons).
- analyze.py: bootstrap over tasks only (task-level differences); .partial-* row dirs excluded; runs without reward_info or with an
  error termination are excluded and counted; verdict = INVALID if the note is missing in > 10% of MEM or RAND runs.
- drive.py: config loaded once; STOP file checked before every row.
- Smoke (task_061, k=1 per arm, run/smoke, not analysed): deliver events present (MEM: P2_task_070, P2_task_067; RAND: C06, C07),
  the note appears exactly once in all 25 model calls of the MEM run (kept across turns, no duplicates), H0 has no note;
  user cost ≈ $0.0027 per run.

## Amendment 12-15 ~14:15 — reallocation; outcome NOT looked at before this change
A switch-over bug overloaded GPUs 254741/254742 (up to 48 sessions on 16 slots, runs 3x slower). Their driver steps were cancelled;
finished simulations of their unfinished rows were kept (salvage.py -> <row>/salvaged.json, 39 runs), unfinished runs dropped, and the
missing runs (149) re-run with seed + 100 (rows_rem.tsv, drive3.py -> <row>/jobs_r). All arms were affected alike (36 rows: h0/mem/rand
mixed). Drivers now: 254741/254742 (16 slots) drive2 PAR4 + drive3 PAR4; 254848/254849 (vLLM max-num-seqs 32) drive2 PAR8 + drive3 PAR8;
254756/254757 unchanged. analyze.py reads jobs/, jobs_r/ and salvaged.json (counted and reported). Decision rule unchanged.

## RESULT (12-15 17:35, frozen analyze.py; drivers stopped when the session ended at 106/108 rows: task_102 mem/rand unfinished -> 35 tasks)
MEM 210 / RAND 210 / H0 70 runs; note delivered in 100% of MEM/RAND runs; 2 h0 infra exclusions; 39 salvaged runs.
PRIMARY MEM − RAND = −0.062 [−0.114, −0.014] -> DOES NOT HELP (direction: slight harm). Retrieval-hit tasks (19) −0.070 [−0.140, −0.009];
miss tasks (16) −0.052 [−0.135, +0.021]. MEM − H0 −0.043 [−0.114, +0.029]; RAND − H0 +0.019 [−0.038, +0.076].

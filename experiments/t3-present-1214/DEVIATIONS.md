# Deviations from PREREG v2 (frozen 37f6d6b2…)

1. **2026-12-14 ~16:55, executor server.** User decision: the SWE v9 job 252288 is no longer needed, so the main run uses its allocation instead of a new GPU job (253672 cancelled while pending).
   - The SWE loop processes were frozen with SIGSTOP (job and vLLM kept alive). The vLLM was not restarted.
   - Main run = `run_overlap.sh`: the MODE=main body of run.sbatch, launched with `srun --overlap --jobid 252288`.
   - Executor server: same weights (Qwen3.8-27B), same profile qwen38-27b-bf16-tp1 (identical vLLM args). The only difference is max_num_seqs = 32 instead of 16. Our client concurrency stays 16.
   - Expected effect on outputs: none. Batching limits do not change sampling.
   - Job 252288 will be cancelled after the run (decided 12-14).

2. **2026-12-14 ~17:02, concurrency (user: faster).** The first overlap launch was stopped during its Qwen smoke (~2.5 min in, no main runs yet).
   - Relaunched as `run_overlap2.sh`: the same smoke gate, then main2 and main1 run **in parallel**, 16 + 16 = 32 concurrent sessions (= the server's max_num_seqs).
   - Arm assignment is keyed by trial seed, so it is unchanged.
   - Per-session latency is higher; outputs are not expected to change.

3. **2026-12-14 ~17:38, back to 16 sessions.** The parallel launch (#2) overflowed the vLLM KV cache: 1.23M tokens for ~30 long sessions; prefix-cache hit rate 7%; generation ~60 tok/s in total.
   - After ~33 min, **0 of 172 trials** had completed. The step was stopped, and the partial outputs were moved to `run/aborted_ovl2/` without being analysed.
   - Relaunched as `run_overlap3.sh`: 16 sessions (as in the frozen run.sbatch); core task 090 (main1) first, then main2.
   - Same seeds, so the arm assignment is unchanged. No trial was selected or dropped on outcome, because none had finished.

4. **2026-12-14 ~18:35, run 2 (main2: 079/080/086/092/091) skipped.** The draft misquote rate on 090 is low (7/37 ≈ 19% by 18:15, pre-treatment only), so the harm/generalisation set has little value unless F is useful on 090. The GPU is given to the 075 experiment (`experiments/t3-present075-1214`).
   - main1 (090 × 112) runs to completion.
   - main2 is stopped the moment it starts (`t3-present075-1214/handoff.sh`); no main2 trial can complete. Any partial output is moved to `run/aborted_main2/`.
   - The harm rule (§4) is therefore not evaluated. It is deferred, to be rerun only if 090 F − B turns out useful.

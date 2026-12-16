# Deviations (t3-present075-1214)

1. **Runs inside job 252288 (OVERLAP mode), not a fresh GPU job.** Decided 12-14. vLLM on port 42485 (same model id/root/max_model_len checked by run.sbatch). Launched by handoff.sh at 20:16 after 090 main1 finished; 090 main2 stopped at start (090 DEVIATIONS #4). Qwen smoke gate passed (smoke_check OK). Job time limit ~00:03 12-15; if runs are cut, §6.0 missing-run rule applies.

## #2 (12-15 00:03) 057 part cut by the job time limit

Job 252288 reached its time limit at 00:03, so main2 (task_057 transfer/harm check, descriptive per PREREG §6.4) stopped at 3/16 complete.

- §6.4 is descriptive only, so no verdict depends on it.
- 057 is reported as "not run (time limit)".
- The primary 075 result (main1, 60/60) is unaffected.

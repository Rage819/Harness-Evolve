# Independent review 1: t3-present075-1214 PREREG v1 (2026-12-14)

Reviewer: fresh independent agent. No runs, no jobs, no paid API calls. The only file written is this one. Read: PREREG, rt/present.py, analysis/*, assign/power/verify_facts/trigger_check/smoke_check, run.sbatch, task_075.json, task_057.json, documents/doc_checking_accounts_*. Re-ran trigger_check, m1_validate and verify_facts. Ran analyze.py on a symlinked fake run dir (8 h0 075 runs + 8 h0 057 runs). rt/ other than present.py is byte-identical to ../t3-present-1214/rt (checked with cmp). present_cfg.json sha256 = acb67504… as stated.

## Verdict: GO-with-fixes

The plumbing is sound, the facts are correct, and the trigger hits the first recommendation in 8/8 runs. But the hypothesis in the prereg text conflicts with the h0 logs, and there are several analysis gaps that should be fixed before freezing.

## Issues

**1. [blocker, text only] The facts were not missing. The h0 logs contradict §0/§3/§10.**
Evidence: in the KB tool results *before* the trigger message:
- GFF "Foreign ATM withdrawals are also fee-free" (doc 005) was retrieved in **8/8** runs.
- Bluest's "$2.00 per withdrawal" out-of-network fee (doc 010) was retrieved in **5/8**.

The drafts still recommend Bluest because of the $50 rebate, and they hedge about operator fees (see 51f64979's draft and its follow-up). So the error is weighting or integration of facts already in context, plus an ambiguous cost scope. It is not missing facts.
Fix: reword the hypothesis and the §10 rows. F tests whether *re-presenting the per-account facts side by side, with an explicit scope* corrects the recommendation. A positive result must not be described as "补上漏掉的事实".

**2. [should-fix] F carries salience and framing cues beyond the facts.**
(a) Green Fee-Free is listed **first**, and its line starts with "$0.00; … $0.00". The order (GFF, Bluest, Purple, …) mirrors the order of `required_documents` in the gold task.
(b) The header says "ATM-operator surcharges … are not included". This settles the very ambiguity the agent relies on (rebates offset operator fees) in the gold's favour. PREREG §11 admits this is "a hint".
Fix: sort the accounts alphabetically (Blue, Bluest, Dark Green, Evergreen, Gold Years, Green Account, Green Fee-Free, Light Blue, Light Green, Purple). B_LEN re-derives automatically. Then either drop "and are not included", or keep it and state in §3/§10 that F = facts + scope clarification, so a positive F − B cannot separate the two.

**3. [should-fix] analyze.py ITT can silently drop or duplicate runs.**
- `load()` (analyze.py:100-104) skips any trial whose bridge_meta.json or tau2_simulation.json fails to load. Infra failures then disappear from the "ITT" denominator.
- run_eval creates a new timestamped subdir on every launch (run_eval.py:247). A relaunch of `ev run/main1` (e.g. after an OVERLAP abort) is then double-counted: `glob main*/*/task_*` with no dedupe.

Fix: enumerate the 60 + 16 keys from `present_cfg.json` and dedupe by `task|seed`, keeping the first completed run. Print expected / loaded / missing per arm. Pre-specify in the PREREG how missing or infra-error trials are handled: either O = 0 in ITT, or rerun the same seed, blind to arm.

**4. [should-fix] The M1 coder is validated only on h0 draft style. It fails on likely rewrite styles.**
Synthetic probes on `m1.recommended`:
- "The Bluest Account would cost at least $36 … Green Fee-Free is the clear winner" → **Bluest** ("least" in SUP matches "at least").
- "I would not recommend the Bluest Account … GFF is the best choice" → **Bluest** (the negation check only covers "not the best/winner/cheapest").
- "If you can keep $112,500, Bluest would be the best. Otherwise GFF is the cheapest option." → Bluest.
- "…the account with the lowest ATM fees for your trip is the Green Fee-Free Account" → None.
- "…GFF is my recommendation." → None.
- A markdown table followed by "the **GFF** gives you the lowest total ATM fees" → None.

These errors bias the F-arm chain toward WRONG or NONE.
Fix: use `\bat least\b` exclusion; handle the negation "not recommend"; add the "is my recommendation" and "is the <ACCT>" patterns. Validate on about 10 synthetic F/B-style rewrites before freezing. The planned blind audit helps but comes after the fact. O is unaffected.

**5. [should-fix] The B baseline of 1/8 is weakly supported, and power is sensitive to it.**
The 1/8 rests on n = 8 runs, and it comes from "are you sure", which is weaker than "your reply was held back". B also keeps KB access and still gets the simulated "are you sure" later. My re-simulation with the same rule, n = 24 per arm:

| pF / pB | P(useful) |
|---|---|
| 0.7 / 0.4 | 45% |
| 0.6 / 0.35 | 35% |
| 0.5 / 0.3 | 20% |

Fix: add these rows to §7 and state that a self-correcting B makes "undecided" likely. Consider moving the 12 A0 trials into B/F (30/30), since A0 only serves secondary contrasts and h0 already gives 1/8.

**6. [should-fix] OVERLAP mode safety (run.sbatch:29-33).**
(a) The check is only that the served name equals "qwen3.8-27b". The INT4, FP8 and BF16 profiles in pbs/vllm_profiles.sh (lines 26-46) all serve under that name. Also assert the `/models` `root` path equals Qwen3.8-27B (bf16) and `max_model_len` = 262144.
(b) `run/.vkey` does not exist yet. Create it with mode 600.
(c) The sibling's DEVIATIONS #3 shows that 32 sessions on that server overflowed the KV cache (0/172 done in 33 min). Start 075 only after the 090 main1 run has finished, and say so in DEVIATIONS.
(d) If the host job's time limit can end mid-run, failures cluster at the end. Combined with issue 3, they would be silently dropped.

**7. [should-fix] FROZEN.sha256 does not exist yet.** Before writing GO, make sure it covers rt/*.py (not only present.py), ws_h0/**, present_cfg.json, analysis/m1.py, analysis/analyze.py, smoke_check.py and run.sbatch.

**8. [nit] Trigger.**
- It fired at the first recommendation in 8/8 runs. In all 8 this was before verification **and before the customer gave the usage numbers** (no "350" in any earlier user turn). F therefore arrives before usage is known. Say so in §2; this is fine for ITT.
- REC's `least` also matches "at least" (e.g. "Bluest requires at least $75,000"), and could fire on a non-recommendation question. Because firing is pre-treatment, this only dilutes the effect. Report the draft_M1 = NONE share per arm.
- One historical 057 run fired with M1 = None (fe3c3445).

**9. [nit] The sent_M1 comment is false (analyze.py:117-118).** M1 accepts "winner", "pick", "choose", "most cost-effective", "better/safer choice", none of which TRIG requires. So an M1 recommendation can precede the trigger. Restrict sent_M1 to messages at or after the trigger point, or report how often this happens.

**10. [nit] On 057, O ≠ reward.** On h0, O was true in 7/8 runs but reward only 3/8 (fake-run check). Label O on 057 as "opened gold class", not success.

**11. [nit] Leak lists (smoke_check.py:172, analyze.py:62).** Add "No additional details are attached". Qwen could echo the B filler to the customer.

**12. [nit] Fact sheet completeness.**
- All 10 personal checking accounts are present. Every number I spot-checked matches the docs: GFF 005/004, Bluest 001/002/003/010, Purple 001/002/012, Light Blue 004/006, Blue 001/012, Green 001/012, Evergreen 001/002/008, Gold Years 002, Light Green 001/013, Dark Green 001/002.
- PREREG §3 says opening thresholds are given "for each account". Only Bluest has one in the docs, so reword.
- Purple's 0.5% currency-conversion markup and the daily ATM limits are omitted. This does not favour the gold.
- Bluest's $75,000 deposit is a second, non-ATM disqualifier channel. Mention it when attributing the mechanism.

**13. [nit]** The bridge `_present` docstring still says "delivery options" (it was copied from 090). This is harmless.

## Checked and fine

- Arm assignment and seed keying match assign.py.
- The B filler is length-matched (2198 chars) and has no facts.
- Smoke gate (3 trials) and cost watchdog: the glob path matches `tau2/results.json`, and pkill is scoped to this experiment's rt.
- Bash `VAR=x func` does export to children.
- O equals reward on 075 h0 (8/8).
- The bootstrap matches power.py's rule.

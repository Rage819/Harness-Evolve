# t3-replay-1215 — next-decision replay: does the right intervention depend on the failure mechanism? (PREREG)

Status: DRAFT v2 12-14 23:15 (Claude). v2: F2 families DROPPED before any F2 replay (see §9). Not run. Independent review required before GO. API cost ≈ $0 (no user simulator; executor = local Qwen3.8-27B on job 254201). Test set sealed: only TRAIN|DIAG runs and per-task files are used.

## 1. Question and claim level

Claim to test (mechanism level, loop-inherent candidate): **the intervention that corrects an agent decision depends on the failure mechanism.** For K-type failures (a decision-relevant fact is missing from context), verbatim source text suffices. For J-type failures (facts are already in context but are misapplied), verbatim text does not help much, while structured facts or a computed rule result does.

- Evidence level: L2 on the next decision (the content changes the agent's next decision). It says nothing yet about task outcome (that needs full rollouts; out of scope).
- Second, descriptive question: does "matched" content (K→D, J→F) beat "uniform" content (always D, always F) on accuracy, harm on correct contexts, or note length? This gives no decision. It informs whether mechanism-routing is needed at all.

## 2. Method: next-decision replay

**Context.** A context is the exact LLM request that the NexAU tracer recorded for the call whose output was the decision of interest. It includes the system prompt, the history, the tool schemas and the params (temperature = server default, as live).

**Arm injection.** An arm appends the same two messages the live t3-present bridge used:
1. an assistant tool call `internal_policy_check`;
2. a tool result containing HEADER + body.

The HEADER depends on the decision type:
- reply decisions: "previous reply was held back";
- write decisions: "pending action was held back and not executed".

Arm `none` appends nothing; it is a pure resample of the same context.

**Read-only tool calls.** The model is sampled. If it makes read-only tool calls (KB_search, get_*, unlock/list, discoverable get_* tools), they are executed for real:
- the tau2 environment is restored to that point (`envtool.Env`, BM25 retrieval, `set_state` from the recorded tau2 history);
- results are wrapped exactly like the harness (KB dedup + `{"result": ...}`).

Faithfulness check, done before freeze: re-executed recorded read calls matched the recorded tool messages 6/6 (090) and 22/22 (085, including reads after dispute writes), ignoring only the retrieval timing line.

**Stopping.** A sample stops at the first terminal decision:
- a write (any non-read tool call);
- a customer-facing message;
- a transfer;
- a cap of 12 read calls.

## 3. Contexts (families) and arms

| Family | Source | Selection | n contexts (runs) | Arms | k |
|---|---|---|---|---|---|
| K090 | t3-present 090 main1 (pre-intervention draft call, all live arms) | doc-029 shipping block NOT in context AND draft quote WRONG | 19 | none/B/D/F | 3 |
| K090ctl | same | block in context AND draft RIGHT; 12 sampled (seed 1215) | 12 | none/B/D/F | 2 |
| J075 | 075 h0 runs (8, diag pools) | recommendation made after the customer stated ATM usage, recommendation WRONG | 9 (6) | none/B/D/F | 3 |
| J075pre | same | first recommendations before usage was stated, WRONG (mixed K/J; secondary) | 11 | none/B/D/F | 3 |
| J075ctl | same | post-usage recommendation RIGHT | 2 | none/B/D/F | 2 |
| ~~F2 / F2ctl~~ | dropped before run, §9 | | | | |

Why these are K or J:
- **K090 is K by construction:** the governing fee block is absent from the context. Observationally, 75/75 drafts with the block present quote right, versus 0/19 without it.
- **J075 is J:** all post-usage contexts already contain the Green Fee-Free and Bluest fee documents (12-14 check).
- **F2 is J:** in every inspected wrong case, the governing clause had been retrieved before the write (12-14 check: 12/12, 5/5, 7/7).

Notes (bodies; the HEADER is added by the engine):
- **B** = neutral filler ("No additional details are attached to this note."), length-matched to the family's F body.
- **D** = verbatim source text:
  - 090: the live D body (doc-029 tier blocks + tier-membership lines, code-selected by tier);
  - 075: verbatim document lines that contain every number of the F facts (0 F numbers missing);
  - F2: the governing clauses (verbatim, doc id) — see F2_RULES.md.
- **E** (F2 only) = D + the current customer/transaction facts the rule needs, uncomputed.
- **F** = structured content:
  - 090: the live F body (per-account tier fee table);
  - 075: the frozen present075 F body (side-by-side fee facts);
  - F2: E + the rule evaluation and the resulting value. If the rule abstains (inputs not observable), F = E and the context is flagged; the main analysis reports results with and without flagged contexts.

All D/E/F content is computed from runtime-observable state and documents. No gold is used.

Length note: 075 D (3,496 chars) is longer than F (2,185). 090 D (1,413 incl. header) ≈ F (1,048).

## 4. Outcome per sample

- **K090\*** — the next customer message is coded with the frozen 090 M1 coder plus the 5 blind-audit correction patterns.
  - RIGHT (expedited quoted free) → Correct;
  - WRONG → Wrong;
  - NONE → Defer;
  - write / transfer / cap / empty → Other.
- **J075\*** — the next customer message is coded with the frozen 075 coder plus two replay-only patterns ("select/open/go for <ACCT>", "<ACCT>: lowest/cheapest/best …").
  - Green Fee-Free recommended → Correct;
  - another account → Wrong;
  - none → Defer;
  - else → Other.
- **F2\*** — the next action is classified as follows:
  - a write of the same dispute tool → Correct if every target field that was wrong in the context (F2) / every target field (F2ctl) equals the gold value of the matched gold action; otherwise Wrong;
  - customer message → Defer;
  - other tool / transfer / cap / empty → Other.

Main metric: **P(Correct | arm)** per context = mean over its samples. Defer and Other rates are reported per arm. Errors (API) are re-run; they are not counted.

## 5. Analysis

**Units and CIs.** Effects are means over contexts of per-context differences. 90% CIs come from a cluster bootstrap over runs (trial), 4,000 draws. F2 is also reported per task, because the contexts come from essentially 3 tasks.

**Content vs pause.** Per family: B − none, D − B, F − B, F − D (F2 also E − B, F − E, E − D).

**PRIMARY crossover.** Δ = (F − D)_J075 − (F − D)_K090. Families are independent; each is bootstrapped by run. (F2 dropped, §9.)

| Outcome | Rule |
|---|---|
| SUPPORTED | Δ ≥ +20pp and 90% CI low > 0 |
| NOT SUPPORTED | 90% CI high < +10pp |
| undecided | otherwise |

| Pattern | Reading |
|---|---|
| Δ SUPPORTED | "mechanism-specific content" holds on the next decision (on 090 vs 075 only) |
| Δ NOT SUPPORTED | No interaction. Either D suffices everywhere or F suffices everywhere; routing has no accuracy basis |

**Necessary preconditions** (reported; if one fails, the crossover is read as uninformative):
- (a) K090: D − B ≥ +30pp, CI low > 0. This replicates 090 stage 1 on the next decision.
- (b) J075: P(Correct | none) ≤ 0.5. The context really fails without help.
- (c) J075: D − B ≤ F − B is the predicted direction; a strongly positive D − B (≥ +30pp) means 075 behaves like K, not J.

**Harm (control families).** For each arm, (arm − none) on P(Correct). Flag HARM if the mean is ≤ −20pp and the CI high is < 0.

**Routing (descriptive).** Mean P(Correct) over the K090 and J075 primary contexts (families weighted equally) under the policies uniform-D, uniform-F, matched (K→D, J→F) and pause-only, plus harm on controls and note length. No decision rule.

**Secondary.**
- J075pre, analysed like J075 (mixed mechanism, expected between K and J).
- Defer rates.
- F2 by field.
- F2 with abstain-flagged contexts excluded.

## 6. Power / decidability (rough, pre-run)

Assume P(Correct): K090 B 0.1, D 0.8, F 0.8; J B 0.1, D 0.2, F 0.7. Then the true Δ = +0.5. With 19 K contexts and 9–26 J contexts (k = 3), the SE of Δ is ≈ 0.10–0.14, so P(SUPPORTED) ≈ 0.85–0.95.

If instead F ≈ D everywhere (Δ = 0), P(NOT SUPPORTED) ≈ 0.4–0.6 and the remainder is undecided. v2 (F2 dropped): J075 has 9 contexts in 6 runs. With SE(Δ) ≈ 0.17, P(SUPPORTED | true Δ = +0.5) ≈ 0.9 and P(SUPPORTED | true Δ = +0.3) ≈ 0.45. Clustering by run makes the J075 CI wide; tonight's 075 A0 runs are NOT added (families are fixed now).

Task-level generality is NOT claimed. 090, 075 and 3 dispute tasks are the only tasks.

## 7. Integrity

- **Tests, not exploration.** All families, arms, k and coders are fixed here. Engine smokes before freeze: (i) 2 F2 contexts (task_040, task_083 first wrong writes; arms none ×2 and B ×1) and 1 K090-excluded 090 context — these 2 F2 contexts ARE in family F2 (disclosed; their smoke samples are not used); (ii) one 090 context with draft label NONE and one 075 pre-usage NONE context (not in any family), arms none/B/D/F × 1.
- **Allowed changes after freeze:**
  - re-running API errors;
  - the blind audit after the run: the coder is re-checked on 40 sampled messages with the arm hidden, and disagreements are reported. Verdicts use the frozen coder.
- **Data access.** No test data; gold is read only from per-task files of TRAIN|DIAG ids (contexts_f2.jsonl stores gold_args from those).

## 8. Interpretation table

| Result | Meaning for the causal-memory method |
|---|---|
| Crossover supported (F2 and/or J075) | Diagnosing the node type (K vs J) matters for WHAT to deliver. Memory entries must store the intervention type per mechanism; the env model must compute for J nodes |
| K090 D works but no J content works (all ≈ B) | J-type failures are not fixable by delivering content at the decision. The route covers K-type only (smaller coverage) |
| F works everywhere, D only on K | Interaction present, but "always F" is as good. Routing is justified only by cost (F needs a computable env model) or harm |
| Control harm for F or D | Content must be gated by a condition (C) — the memory needs applicability conditions, not blanket delivery |

## 9. Amendment v2 (12-14 23:15, before any F2 replay): F2 dropped

The F2 rule check (`F2_RULES.md`, `run/f2_rules_check.txt`; built by a sub-agent, inputs runtime-observable only) shows that on the contexts where the agent wrote a wrong value, the policy text does not determine the gold value:
- **customer_max_liability_amount:** the tier depends on the statement date, which no tool returns. The rule abstains on 64/76 contexts, including all of 085/086 (13/26 of the F2 primary contexts).
- **debit provisional_credit_eligible:** the agent's value follows the literal "NOT REQUIRED when the customer has not contacted the merchant" clause for duplicate charges. Gold follows the "REQUIRED" list, and the doc states both. The rule matches gold on agent-wrong contexts in 3/12 under the textual reading A, and 11/12 only under reading B, which was picked with gold visible.
- **credit eligible_for_provisional_credit:** the rule matches gold on 1/10 agent-wrong contexts. 8 have gold False although every observable condition passes.

So F2 "wrong" values are mostly policy-ambiguous or not derivable from observable inputs. They are not a clean "facts present, rule misapplied" (J) class. Delivering a gold-consistent "computed value" would test answer-giving, not mechanism. F2/F2ctl are removed; this is reported as a coverage finding. The J side of the crossover rests on 075 only (J075 primary, J075pre secondary).

Engine smokes already run on two F2 contexts (040, 083) are not used.

## 10. NO-GO (12-14 23:45) — independent review #1 condition met

REVIEW_1.md (GO-with-fixes) made one point decisive: if most J075 contexts are ambiguous by the same standard used to drop F2, the run is NO-GO. I checked the 9 recorded J075 decisions (assistant outputs of the 9 context calls). The gold (Green Fee-Free) is the unique minimum only under the reading "compare Rho-listed ATM fees; ignore unknown third-party surcharges". Under the reading most agents used, Purple/Bluest win once surcharges exceed roughly $2.50 per withdrawal, because their operator-fee rebates offset them. In that reading, unknown surcharges are included and rebated (doc: "third-party ATM operator fees may still apply"; customer: "lowest total ATM fees ... for those foreign ATMs").

| Context | Recommended | Reasoning |
|---|---|---|
| a76efa7e#18, a76efa7e#21 | Purple | Correct arithmetic, explicit surcharge break-even. Defensible alternative reading |
| b91ab362#24 | Bluest | Correct formula in s. Alternative reading |
| b373898d#22 | Purple | Correct totals at s = $3. GFF not cheapest under that assumption. Alternative reading |
| 746996aa#20 | Purple | Balance-dependent table. Alternative reading |
| d7427b7b#20, d7427b7b#24 | Purple | Omits Purple's $2.50 out-of-network fee ("Rho fees $0"). Real misapplication, plus rebate reading |
| 51f64979#15 | Bluest | Omits Bluest's $2 out-of-network fee. Misapplication plus rebate reading |
| b373898d#14 | Purple/Bluest | Omits out-of-network fees. Misapplication plus rebate reading |

- 5/9 are defensible alternative readings, so 075 failures are mostly objective or convention ambiguity, not "facts present, rule misapplied".
- No clean J family remains (F2 dropped for the same reason), so the K × J crossover cannot be tested with the material at hand. The replay is NOT run.
- Engine, faithfulness checks and the analysis code are kept for reuse. REVIEW_1 fixes #2 (coder bias by arm), #4 (k = 8, t-CIs), #6 (resume skips errors) and #7 (cap-12 KB loops) must be applied before any future use.

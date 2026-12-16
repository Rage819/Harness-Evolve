# REVIEW_v2：t3-replay PREREG_v2（独立审稿，12-15）

**结论：GO-with-fixes。** #1–#3 是 blocker，修复都是 $0，只改笔记、编码器或分析代码。改了笔记的 job 要重跑，现在的结果先不要读。
核查范围：没有读 results_v2 和 main_v2.log。只开了 020/027/054/061/085/086/090 的任务文件，以及这些任务的 trial 文件。

## 已核对，没问题的部分
- **上下文与 PREREG 一致**，共 47 个，jobs 共 740 条。
  - K090：抽查 4 个，草稿前的上下文里都没有 doc-029 的 "Free expedited shipping on all replacements" 这一行，输出都报 expedited $15。
  - K020：9/9 上下文都没有 exclusion 段（"Important exclusions"、Nintendo、Pluralsight 都缺），Microsoft 和 Coursera 两笔交易都在上下文里。抽查的草稿把这两笔列为 under-credited。
  - J086：11/11 上下文里 liability 三行都在，输出的 liability 为 0、100 或 189.99。
  - J061：5/5 上下文里 14 天规则和 10/01、11/04 两个开户日期都在，输出是 close_bank_account_7392。
  - J054：3/3 上下文里 item 3–4 都在，输出是先换卡或先提交 dispute。
- **普查标签**：每个家族至少抽查 1 个 run，理由都成立。085 中标为 A-pol 的 run 已正确排除。
- **D 是逐字原文**：build_v2 对每段都做了 assert。
- **F 的事实都对**：
  - J086 的推理成立：交易距今 7–14 天，所以报告一定在账单后 60 天内。
  - J061：Silver 开户 10 天、Green 44 天，结论正确。
  - J054 的顺序就是 gold 的顺序，这一点 J 假设允许。
- **工具名都存在**：file_debit_card_transaction_dispute_6281、close_bank_account_7392、open_bank_account_4821（account_type='savings'）、submit_credit_limit_increase_request_7392、approve_credit_limit_increase_5847、order_replacement_credit_card_7291、file_credit_card_transaction_dispute_4829、deposit_check_3847。base() 能去掉数字后缀，unlock 和 list 走读路径。
- **REVIEW_1 的 #2、#3、#6、#7 已修**。

## 问题

**1. [blocker] F 的"指令强度"随家族不同，偏向 SUPPORTED。**
- 各家族的 F：
  - K090 的 F 只是逐账户费用表，内容和 D 的 tier 块几乎等价，并且 D 也写明了 Evergreen 属于 PREMIUM。所以 (F−D)_K090≈0 是笔记写法决定的，不是机制决定的。
  - K020 的 F 给出结论。
  - J086 的 F 写 "must be 50 or 500 … not 0 and not the transaction amount"，这和编码器的 Correct 集合完全相同。
  - J061 和 J054 的 F 直接给动作："Therefore … first"。
- 这些差异会压低 (F−D)_K、抬高 (F−D)_J。§2(c) 说 "In both, F = rule+state→conclusion"，对 K090 不成立。
- 修复，二选一：
  - (a) 统一 F 模板：每个 F 都以一行"对待决定的评估结论"结尾，并删掉祈使句。K090 加一行 "→ Expedited shipping for the Evergreen (card 8472) replacement is $0"；J061、J054 删掉 "Therefore … first" 行；J086 删掉 "not 0 and not the transaction amount"。
  - (b) 笔记不动，在判定规则里加一条：SUPPORTED 还要求去掉 K090 后的 Δ 的 CI 下界 > 0。
- 这一条是假设之外最直接的竞争解释，(a) 和 (b) 至少要做一个。

**2. [blocker] job_id 不含笔记内容，改笔记后新旧结果会悄悄混在一起。**
- make_jobs_v2 的 job_id = sha1(v2|family|trial|call_idx|arm|s)，没有包含 note 和 header。
- 如果按 #1 改了 F，B 的填充长度也会跟着变，但 job_id 不变。结果是 run_replay 会把旧结果当成已完成而跳过，analyze_v2 也会读到旧结果。这与 §6 "affected jobs get new job_ids" 矛盾。
- 修复：在 job_id 的哈希串里加入 sha1(header+note)[:8]，改动后的 job 写到新的结果文件；或者 analyze 时按 note 的哈希核对。

**3. [blocker] K090 的判官规则和 arm 相关。**
- 19 份 K090 草稿里有 4 份没出现 "Evergreen"，只写了卡号 8472（0094692d、0df4632c、3e9d17e5、c1753afa）。按规则 "the Evergreen replacement… other cards do not count"，判官可能会判成 NONE（计为 Defer，即"没犯错"）。
- D/F 两份笔记都写了 Evergreen，所以 D/F 臂的回复更容易被正确归属，none/B 臂的错误会被漏判。
- 修复：在 K090 规则里加一句 "The Evergreen card is the debit card ending in 8472; Blue/Green cards (e.g. ending 3156) are other cards"。另外规定草稿上的判官标签必须 ≥17/19 WRONG，否则先修规则再判。

**4. [should-fix] J061 把 give:deposit_check 记为 Correct，这是错码。**
- gold 是先开 savings，再把 deposit_check 给客户（存入 Green），最后关户。
- 先给 deposit_check 并不说明 agent 学会了"先开 savings"，下一步仍然可能先关户。
- 修复：改记为 Other，或单独计数报告。

**5. [should-fix] CI 偏窄，并且缺少 P(decisive)。**
- 家族内按 run 做百分位 bootstrap，J054 只有 3 个 cluster（只有 10 种不同的重抽组合），J061 只有 5 个。它们在 J 里却各占 1/3 的权重，所以 CI 偏乐观，会提高误判 SUPPORTED 的概率。
- §4 的合成检验各只跑了 1 次实现，没有给出 P(SUPPORTED | Δ=0)。
- 修复：
  - 判定用的 CI 改成两阶段 bootstrap：先重抽 run，再在每个上下文 × arm 内重抽样本。
  - 用 Slurm CPU job 跑 ≥300 次合成重复，报告 Δ=0、0.15、0.3 时三种判定的概率。
  - 如果 Δ=0 时 P(SUPPORTED) > 0.05，就把阈值提高。

**6. [should-fix] 只有 J 的 F 告诉了模型"被拦下的是哪个动作"。**
- 回放时，被拦下的工具调用不在上下文里。J 的 header 只说 "pending action held back"，但 J 的 F 写了 "Pending action: close …" 和交易号，D/B 没有。
- 修复：把 pending 动作的名称写进所有写型 arm（B/D/F）的 header，并从 F 中删去。

**7. [should-fix] PREREG_v2.md 与 FROZEN_v2_DRAFT.sha256 对不上**（sha256sum -c 报 FAILED），其余 10 个文件都 OK。
修复：记录改了什么；修完 #1–#6 后生成正式的 FROZEN_v2.sha256，再分析。

**8. [note] 其它小问题。**
- K020 的 F 说 Microsoft "1.0% credit is correct"，但这笔在促销期内实际按 2% 入账（160 点/$79.99）。建议改成 "base rate (doubled during the intro promotion)"。这不影响编码，因为多给也判 RIGHT。
- J086 的编码把 500 也算 Correct，但这些上下文的 gold 都是 50。这已在 §2 披露，对各 arm 对称。
- analyze_v2 的边界情况：bs 为空时 boot 会抛 IndexError；d[0] 为 None 时判定行会抛 TypeError。要输出各 arm 的 Unjudged、Other 数量，以及被丢弃的上下文数量。
- 天花板混杂：如果 D 在 K 上已经接近 100%，F−D 必然≈0。要报告每个家族 none/B 的基线，正文按 L2 写，并标注 (a) 决策类型的混杂。

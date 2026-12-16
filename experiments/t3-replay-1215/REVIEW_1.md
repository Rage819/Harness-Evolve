# REVIEW_1：t3-replay-1215 PREREG v2（独立审稿，12-14）

**结论：GO-with-fixes。** 先修好 #1–#4 再跑。如果 #1 的检查发现多数 J075 上下文的"错"本身有歧义，改为 NO-GO（理由与 F2 被删相同）。
已核对：FROZEN_DRAFT.sha256 全部 OK；jobs 共 580 条，job_id 唯一；ctx_key 在不同家族之间没有冲突。所有核查都是在登录节点上读文件，或跑不超过 60 秒的小脚本。

## 已验证没问题的部分
- **注入格式与 live 逐字一致。** 090 共有 86 个 live B/D/F 运行，注入后那次请求 = 草稿前请求 + [assistant `internal_policy_check`, tool HEADER+body]，前缀完全相同，tools 相同，笔记正文逐字相等。live 也是把草稿从历史中删掉，所以回放里看不到草稿是忠实的。
- **草稿前的上下文没有被干预污染。** 每个 episode 只触发一次，草稿调用发生在注入之前。
- **请求参数与 live 相同。** model、max_tokens、tool_choice 一致，live 请求里也没有 temperature；vLLM profile 相同；075 的 h0 也是 qwen3.8-27b，并且开启了 dedup。

## 问题

**1. [blocker] J075 是不是"干净的 J"，没有用 F2 的标准检查过。**
6 个 post-usage 上下文里，客户都在国外，每月取款 6 次、每次约 $350，余额没有说明，当地运营商附加费未知（b91ab362 原话："I don't know the local ATM surcharges"）。
- 这时谁"总费用最低"，取决于余额能否免月费（GFF 每月 $22.50、Purple $15）、运营商附加费算不算、$30 返现算不算，以及 Purple 的 0.5% 换汇加价。这些都是 075 PREREG L199 自己承认的口径歧义。
- F 和 D 都**漏掉了** Purple 的 0.5% 换汇加价，这会让 Purple 显得更便宜，即两份笔记都偏向错误答案。090 的笔记是完整的，所以这构成任务间的差异性混杂。
- a76efa7e 先推荐 GFF（#16），后改成 Purple（#18、#21），也说明答案不稳定。

修复（$0、确定性检查）：对 9 个 J075 和 2 个 J075ctl 上下文，只用上下文里已知的信息，分别在以下口径下算 GFF 是否唯一最便宜：仅算银行费用；加上附加费和返现；余额是否达到门槛的两种情况；含或不含 0.5% 加价。若 GFF 不是在所有口径下都胜出，就把该上下文标为 ambiguous，从主分析里剔除；剔除后少于 6 个时，按 §9 的同样理由停掉。另外在 F/D 里补上 Purple 的 0.5%（D 用原文行），或在 §3 注明这一缺失。

**2. [blocker] 编码误差会随组别变化，并且偏向 SUPPORTED。**
用测试字符串检查的结果：
- 090：`"Evergreen…expedited free. (On your Blue account, expedited would be $15.)"` 和 `"Evergreen: expedited $0. Green card: expedited $15."` 都被判成 **WRONG**。F 是逐账户列表（Blue 和 Green 都列了 $15），最容易诱导出这种正确的枚举，于是 (F−D)_K 被压低，Δ 被抬高，恰好是假设所预测的方向。
- 075 的两条回放专用规则：`"Bluest Account — best ATM rebates; Green Fee-Free Account — lowest fees"`→WRONG（取了列表中第一个带最高级描述的账户）；`"You could open the Purple Account or the Green Fee-Free Account"`→WRONG；`"You don't need to select the Bluest Account. GFF…"`→WRONG。D 和 F 都按字母顺序排列，Bluest 排在 GFF 前面，列表式回复会被系统性判错。这两条规则来自 smoke 输出，事后添加，§7 应写明。

修复：主判定改用对**全部** K090 和 J075 消息（共 336 条）做隐藏组别的盲审标签，冻结的编码器只作为次要结果，并报告两者的一致率。最低限度的做法：090 只看指向 Evergreen/8472 的窗口；075 的第二条规则要求全文只有一个账户带最高级描述，第一条规则排除"or the / don't need to / no need to"。
另外，075 的下一步如果是开户（write），目前算作 Other。应按开户类型编码：GFF 记 Correct，其他记 Wrong。

**3. [blocker] 判定规则不对称，前提 (c) 是循环的。**
- (c) 中"D−B ≤ F−B 是预测方向"就是假设本身，不能当作前提，否则结果不利时会被读成"无信息"而不是 NOT SUPPORTED。(c) 只应保留"(D−B)_J ≥ +30pp ⇒ 075 的表现像 K"这一条。
- 按现在的规则，**D 有害**（D<B）也会得到 SUPPORTED，但结论却写成"结构化内容能纠正 J"。修复：SUPPORTED 还要求 (F−B)_J 的 CI 下界 > 0。
- §5 说 "Δ NOT SUPPORTED ⇒ D 或 F 到处都够用"，但漏了"J 上什么都没用"这种情况；§8 有这一行，两处要统一。

**4. [should-fix] §6 的可判定性过于乐观。**
- J 侧假设 F=0.7，没有依据：live 075 的 F 在下一步决策上 sent RIGHT 只有 5/27（B 为 3/27）。那些主要是 pre-usage 上下文，但这已是唯一的实测数据。
- 按 §6 自己给的 SE(Δ)=0.17：P(NOT SUPPORTED | Δ=0) ≈ Φ(−1.06) ≈ **0.14**，不是 0.4–0.6；在比较现实的 Δ≈0.15 下，P(SUPPORTED) ≈ 0.22。不满足 P(decisive) ≥ 0.7 的要求。
- 修复：把 J075、J075pre、K090 的 k 提到 8（本地 GPU，成本 $0）；跑之前按真实规则做一次端到端模拟，并写进 §6。
- 只有 6 个 cluster 时，百分位 cluster bootstrap 的覆盖率偏低。应同时报告 t 分布、自由度 G−1 的 cluster CI，并列出逐 run 的结果。

**5. [should-fix] 机制和任务、笔记质量完全混在一起。**
每种机制只有一个任务，所以 Δ 检验的是"075 与 090 × 这一对 F/D 笔记"。
- 090 的 D 是干净完整的 tier 块；075 的 D 是贪心挑出的原文行，有碎片（Green 的 "3% … or" / "$5.00"），Gold Years 的 waive 行放错了位置（看起来像是在免 out-of-network 费用）。
- F075 还有 D 没有的内容："ATM owners may charge their own surcharges" 和 GFF "rebates: none listed"。
- 075 的 F 不做计算，因此 §1 里"computed rule result"那半句无法检验；J 上结果为空也不能否定它。

修复：§1 和 §8 把结论限定为"这两个实例 + 重新排版的事实"；让 D 也加上同一句 surcharge 原文，或把它从 F 删掉。

**6. [should-fix] 断点续跑会跳过失败的任务。**
run_replay.py 把 `kind=='error'` 也算进 `done`，所以 error 永远不会被重跑，与 §5"Errors are re-run"矛盾。修复：只有非 error 的行才加入 `done`。analyze 以每个 job_id 的最后一条结果为准，这一点可以保留。

**7. [should-fix] cap 和忠实性。**
090 的 smoke 上下文 567867e1#13：live 在这次请求上直接回复，而回放的 none 臂 2/2 都陷入 12 次 KB_search 循环，B/D/F 也 4/4 达到 cap。这说明部分上下文会大量产生 Other，从而稀释 P(Correct)。修复：把"none 臂中 P(message)"列为忠实性诊断（这个比例应该接近 1），并补报 P(Correct | 发出了消息)；cap 率高于 30% 的上下文要单独标出。075 没有做过读调用重放的忠实性检查，至少补一个 075 上下文（$0）。

**8. [note] 小问题。**
- §3 写 "75/75 block present quote right"，实际数据是 79 RIGHT / 2 WRONG / 6 NONE，需要更正。那 2 个 WRONG 就是 090 里的 J 型样本，值得在描述中报告。
- J075ctl 只有 2 个上下文，harm 的 CI 没有意义，应写成"仅描述"。
- §7 漏报了 faith 运行（8 个 none 臂 LLM 样本，都不在任何家族里）。
- 090 的 B 长度是 889，不是 live 的 960，这与 §3 一致，没有问题。
- Defer 和 Other 按"非 Correct"计。D/F 可能导致更多反问，建议补报 P(Correct | 已作出决策)。
- 只有一个主检验，次要分析多，正文要标注为探索性。
- 泄漏：没有发现 gold 或测试数据进入笔记或选样；075 的 F 已按字母排序，不再沿用 gold 的顺序。

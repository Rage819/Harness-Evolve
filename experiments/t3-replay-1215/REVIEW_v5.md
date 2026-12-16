# REVIEW_v5 — 独立审查 PREREG_v5（12-15，独立 reviewer agent）

只读了文件。为了核对写 lesson 时的输入，读了 lesson 所用 runs 的 transcript 长度和 verifier 文件（都是 diagnostic 池，不是 sealed 的 32 个 test 任务）。没有提交任何计算任务，也没有改动 REVIEW 以外的文件。

已核对、没有问题的部分：
- 泄漏：336 个 Auto job 全部满足两点：context 自己那条 run 不在 writer 的输入里；lesson 来自另一个池（脚本逐条核对，0 违规）。
- Hand 的 28 条 note 与 v2b D / v3 R / v4 R 逐字相同。
- 每个 Hand 都有长度相同的 B（560–677 字符）。
- 每个家族的 header 与 v2b–v4 一致。
- 672 个 job，job_id 唯一。
- grader 文本里含 gold 动作；真实 debugger 看到的也是同一渠道，所以按真实流程算不构成泄漏。

---

1. **BLOCKING — writer 的输入并不是「真实 debugger 看到的东西」（§3、lessons_v5.py:32-33）。** 有两处偏差，都让 Auto lesson 系统性地比真实流程差：
   - (a) **少了 failure_summary。** 在真实的 v9/AHE 流程里，verifier 输出先经过 `main-split2/verifier_summary.apply_tree` 处理（ahe_debug.py:22,254；verifier_summary.py 头注释写明 "ON for every arm's evolve loop"），文件末尾会追加「FAILED gold action …」清单。pool 里的 runs 没有这个键（抽查 3 个，均为 0）。所以 `ahe_debugger_view` 拿到的是原始 JSON 的最后 60 行，只含最后 2–3 个 gold action 条目。举例：task_061 的 summary 会列出 `open_bank_account(savings) … close_bank_account` 的顺序，原始尾部看不到这个顺序。
   - (b) **transcript 的 20k 截断把关键写操作切掉了。** 未截断的 transcript 长 17k–49k 字符。用中间截断后，关键写调用的出现处多数落在被删掉的中段：085/086 的 dispute 调用 4–8 处中有 4–8 处被删；027 diag 是 18/18、21/24、25/25；061 diag 5/6、7/8、5/7。真实 debugger（adb）读完整 trace，v9 的 `transcript` 默认 cap 是 150k。
   
   → §3 写的「exactly what the v9/AHE debugger sees」不成立，§7 的「Neither → writing step is the bottleneck」也无从判断。
   **修复：**
   - 用 `VS.render(text)[0]` 先补上 summary，再按 4000 字符 / 60 行截取；cap 改为 150_000（或不截）。
   - 重新生成 12 条 lesson（保守估价约 $1）。生成后立即哈希冻结，跑完分析之前不读。正好也顺带消除「先读 lesson 再定计划」的问题。
   - 现有 12 条要么作为已披露的次要 arm 保留，要么丢弃。
   - 把 §3 的描述改成与实际一致。

2. **BLOCKING — 判定规则不完整，HELPS 可能只由一个小家族撑起来（PREREG §5、analyze_v5.py:36-45,56-59）。**
   - (a) 4 个家族等权，而 J054 只有 3 个 context、3 条 trial。作者读 lesson 时已经知道，054 的两条 lesson 都写了「先做 credit limit increase」（AutoS 等于给出答案）。如果只有 J054 是 +0.8、其余为 0，均值就是 +0.20，很可能判 HELPS。
   - (b) 「Other > 25% 的格子不可解释」这个标记算出来了，但不进入判定（第 56 行只打印）。
   - (c) 某个家族 Hand−B 失败时（J086 的 v4 结果还没出），该家族的 Auto 无法解释，却仍占主结果的 1/4。
   
   **修复（只改分析代码，成本 $0）：** HELPS 另加三个条件：
   - 至少 2 个家族的点估计 ≥ .10；
   - 去掉 J054 后的均值 CI 下界 > 0；
   - 主结果只在 Hand−B CI 下界 > 0 且未被标记的家族上计算（全家族版本作为次要结果报告）。若两者结论不同，判 UNDECIDED。

3. **SHOULD-FIX — lesson 层面的方差没有计入，Auto 实际是在「抽签」（make_jobs_v5.py:26、lessons_v5.py:48）。**
   - 每个 (task, pool) 只生成一条 lesson。同一家族里 AutoS 和 AutoX 其实是同 2 条 lesson 互换。
   - J061 的 5 个 context 中，4 个的 AutoS 是 061-orion 那条讲 closure fee 的 lesson（与机制无关），只有 1 个拿到「offer savings first」。
   - bootstrap 只重抽 run 和样本，不重抽 lesson，所以 CI 只是「在这 12 条 lesson 条件下」的 CI。
   
   **修复：** 每个 (task, pool) 生成 3 条 lesson（36 次调用，约 $1–1.5 保守估价），k=6 分给 3 条 lesson、每条 2 个样本，bootstrap 时加一层 lesson 重抽。或者把 §7 的结论限定为「这 12 条 lesson」。

4. **SHOULD-FIX — prompt 把 lesson 推向泛化，并禁止写金额（lessons_v5.py:21-26）。**
   - 「help on OTHER tasks … no amounts specific to these runs」会把 J086 的关键内容（50/500 两档责任金额）和 K020 的关键内容（Microsoft/Coursera 属于排除商户）挤掉。实际结果：085/086 的 lesson 只剩「verify every field」，020/027 的 lesson 在讲 consent 和谁来提交。
   - 因此 P2 并不是「去掉迁移步骤后的写作质量」，而是「为迁移而写的 lesson 用回本任务」。
   
   **修复：** 给 P2 单独写 task 级 prompt（允许写 policy 金额和商户），或者把 §1/§7 中 P2 的含义改写成上面的说法。

5. **SHOULD-FIX — 长度不可比。**
   - Auto lesson 825–1090 字符，B/Hand 560–677 字符（长 1.3–1.7 倍）。
   - v2b 里仅 filler 相对 none 就有 +0.06 到 +0.23 的效果（J086 +0.18，J061 +0.23），说明「有 note / note 多长」本身会影响结果。
   
   **修复：** 加一个 B_A arm（filler 长度对齐每个 context 上 AutoS/AutoX 的平均长度，+168 job，本地 $0），P1/P2 改成相对 B_A；或者在 §5/§7 写明 Auto−B 包含长度效应。

6. **SHOULD-FIX — K020 的 Other 比例和「以已决定样本为条件」的选择偏差（analyze_v5.py:18-21；PREREG §5）。**
   - v2b 的 K020 在 NONE 还算 Defer 的情况下，Other（非消息决策）就已占 17–36%（D=13/36）。v5 把 NONE 也算作 Other，比例只会更高，K020 的 Hand 和 Auto 格子很可能被标记。
   - 020-orion 的 lesson 写「file each dispute yourself」，027 的 lesson 写「give the customer the exact dispute steps」。这会把 reply 决策推成 write，write 被记为 Other 并排除。fix* 于是只在 arm 诱导出的子集上计算。
   - 另外，「延后」在不同家族的编码不对称：K020/J086 里 NONE 被排除，J061/J054 里延后记为 DefOther（算失败）。而 Auto lesson 主要就是「先确认再写」。
   
   **修复：** 预先登记一个敏感性指标：P(Correct 或 DefRight | 全部样本)，即 Other 记为未修复，用于 P1/P2。主指标与它方向不一致时判 UNDECIDED。同时按 arm 报告 K020 的写入目标分布。

7. **SHOULD-FIX — 模拟不够贴近真实（sim_v5.py:9-16、§6）。**
   - 效应在各家族间同质；Other 固定 10%（K020 实际约 20–40%）。
   - 没有模拟「异质零效应」（一个家族 +x、另一个 −x）。
   - 没有 d=.10 场景，无法检查 DOES NOT HELP（CI 上界 < .10）是否校准。J054 只有 3 个 cluster，percentile bootstrap 往往偏窄。
   
   **修复：** 增加四个场景：
   - K020 Other=35%；
   - 只有 J054 有效应 +.8（均值 .2），看在第 2 条修复之后 P(HELPS) 是多少；
   - d=.10，要求 P(DOES NOT HELP) ≤ 10%；
   - 异质零效应，要求 P(HELPS) ≤ 5%。

8. **SHOULD-FIX — §7 措辞过度。**
   - (a) 「配对的另一个任务」不等于「同类的新任务」：
     - 020/027 是同一张卡、同样 26 笔交易的同一场景，Hand D/F 逐字相同，几乎是同一个任务；
     - 085/086 用同一个工具、同一条责任规则；
     - 054↔061 的机制实例不同（dispute 阻塞 CLI vs 开户年限），只同属「顺序」这一大类。
     
     P1 HELPS 只能说明「共享场景/工具的配对任务上，lesson 能迁移」，不能说「automated route is viable」。
   - (b) 「Neither → writing step is the bottleneck; better input first」受第 1、4 条和 Qwen 执行器能力的混杂，最多只能说「这一版 writer 输入 + prompt 不够」。
   - (c) 「P2 HELPS、P1 不 → 必须写成机制层面」与设计矛盾：prompt 本来就要求机制层面。
   - (d) §7 说「6 train tasks」，实际是 diagnostic（dev）任务。按 tau3_test_eval_prereg_2026-12-11 它们未 sealed，但 main-split2/split.json 把它们列在 tau3 "test"（test_from diagnostic）下，需要确认哪份定义有效，并改正措辞。

9. **NOTE — analyze_v5 正确性核对结果。**
   - monkeypatch 的顺序没问题：import analyze_v4 时会把 A.ARMS 设成 v4 的 arm，随后第 14 行重新赋值。boot 读的是 A.ARMS，所以 4 个 arm 都会被重抽。V.ARMS 停留在 v4 的值，但 v5 不用它。
   - J086 经过 `W.outcome(j,o,L)`：target=None、strict_txn=False，不读 TGT，没有问题。
   - 三份 label 合并时 key 是 sha1(family|content)，不同家族的 label 文件不会相撞。
   - transfer 一律记为 Wrong，与 §5 一致。但 v2b 的 K020 把 transfer 记为 Other，这一差异需要在 §5 注明。
   - judge.py 不会重判 'NONE?…'（未解析的 label），它们会以 Unjudged 被排除；应改用 judge_v3 的重判逻辑，或报告数量。
   - mean_eff 在某家族为 None 时会悄悄把主结果变成 3 家族均值，应打印出来。
   - smoke check 只核对了编码和 AutoX 的绝对均值，没有核对「减 B、再在家族间平均」这一步。建议手算一个主结果点估计来核对。

10. **NOTE — 冻结。** 现在还没有 FROZEN_v5。建议哈希：lessons_v5.json、inventory_v5.json、jobs_v5.jsonl、lessons_v5.py、make_jobs_v5.py、analyze_v2/v3/v4/v5.py、judge.py、judge_v3.py、judge_v4.py、sim_v5.py。analyze_v5 依赖 analyze_v4，而 v4 的分析如果之后再改，v5 的结果会悄悄跟着变。

11. **NOTE — 与真实 debugger 的其他次要差异（请披露）。**
   - AHE 只给失败的 rollout 附 verifier 文本；这里 054 通过的 run 也附了。
   - 每次调用 4 条 run，真实流程是 k=2。
   - 这里是单次调用，真实流程是 adb 带工具的 25 轮 agent。
   - orion-consist 是同一个 h0 的一致性重跑，两个池并非独立的 harness。

12. **NOTE — 可判定范围。** 真实效应为 +.20 时，64.5% 的概率判为 UNDECIDED。这个实验实际上只能判定较大的效应（≥ .4）或零效应。§7 应写明：UNDECIDED 是最可能的结果之一。

VERDICT: NO-GO (fix items 1, 2)

## Round 2

只读复查，没有跑任何计算。run/lessons_v5.json 只看了 key、长度、n_pass、in_tokens 和 runs，lesson 正文未读。

**已核实：**
- 24 个 key（task|pool|half），runs 两两一组；054 各半的 n_pass 为 2/1/1/1；in_tokens 19k–40k，与未截断的 transcript 吻合（最长约 49k 字符，低于 150k，所以没有截断）。
- `VS.ahe_view(VS.render(raw)[0])` 与 v9 的读取路径一致。
- 840 个 job：每个 arm 168 个；Auto 的 half 与 sample 对应；context 自己的 run 和同池 run 都没有进入 lesson，0 违规；BA 与 AutoX 等长，0 不匹配。
- FROZEN_v5_lessons / FROZEN_v5_analysis_draft 的哈希全部 OK。
- §6 表格与 run/simv5_*.log 的合计逐格一致：null 0/26/74，d10 0/94/6，d20 40/60/0，d40 100/0/0，j054only 3/90/7，k020oth 36/64/0。
- smoke 结果：编码 0 不匹配；「先减 BA、再在家族间平均」手算与代码一致（.179）。

**Round 1 两个 BLOCKING 的状态：**
- #1 已解决。
- #2 基本解决（Hand 门槛、≥2 个家族、去掉 J054、敏感性降级都已加入），但还剩下面的 R2-1。

R2-1. **BLOCKING — 只有 1 个家族入选时，HELPS 的附加条件全部失效（analysis/analyze_v5.py:70，及 verdict 第 57 行）。**
   `verdict(t, pts if len(inc) > 1 else None, wo)`：len(inc)==1 时 fam_pts=None，「≥2 个家族」的检查被跳过；同时 wo=None，「去掉 J054」的检查也被跳过。于是 inc=['J054'] 时，HELPS 可以只由 J054 一个家族给出，这正是 #2 要堵的情况。sim 里入选家族始终 ≥2，所以没有暴露出来。真实数据中 K020（Other 高）和 J086（v4 R 尚未知）都可能出局，这条路径并非不可能。
   **修复：** 始终传入 pts；len(inc) < 2 时 HELPS 不可达，只能判 UNDECIDED 或 DOES NOT HELP。改完重新哈希。

R2-2. **SHOULD-FIX（建议与 R2-1 一起改）— 入选检查里用到了 Auto arm 自己的 Other 比例（analyze_v5.py:48-50）。**
   Other 门槛同时检查 AutoS/AutoX，所以一个家族会因为 Auto 把行为推成 Other（例如 K020 回复变成写操作）而被剔除。而敏感性指标只在入选家族上计算，这种影响因此不会进入任何判定，结果偏向有利于 Auto 的方向。
   **修复：** Other 门槛只检查 B、BA（和 Hand）；Auto 造成的 Other 交给敏感性指标处理，敏感性在所有 Hand−B 通过的家族上计算。

R2-3. **NOTE — 分析代码的小问题。**
   - 文件头 docstring 还是旧规则（AutoX−B、旧阈值），应更新。
   - 第 98 行的 S6 是死代码。
   - L_ALL 这个全局变量没有问题：它在 load() 里赋值，只在 __main__ 中、load 之后使用。
   - 未入选的家族只打印了相对 B 的效应，建议也打印相对 BA 的效应，与「描述性报告」对应。

R2-4. **NOTE — 模拟与对照。**
   - sim 没有执行敏感性降级。sim 中的 Other 与 arm 无关，所以不影响数字，但 §6 写的「exact rule」稍有出入，应注明。
   - sim 假设 J086 的 Hand 为 .9；如果 v4 R 较弱，J086 会出局，可判定性会下降到接近 k020oth 场景（3 个家族，+.20 时 HELPS 36%）。
   - BA 只与 AutoX 等长，但也用作 AutoS 的对照。两者长度差在约 200 字符以内，可以接受，在 §4 注明即可。

R2-5. **NOTE — 文字。**
   - §7/§8 的修订充分：近配对的说明、diagnostic 状态、「Neither」的措辞都已改好。
   - §4 已写明结论针对「这 24 条 lesson」。

VERDICT: NO-GO (fix R2-1; R2-2 recommended in the same edit — after that and a re-hash, GO without another full review)

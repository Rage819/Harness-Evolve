# REVIEW_v3：t3-replay PREREG_v3（独立审稿，12-15）

**结论：NO-GO，要先修 #1–#3。** 三处都只需改分析或判定规则（$0），不需要改 jobs，也不需要重新生成上下文。
核查范围：PREREG_v3、replay.py、replay_gate.py、run_replay_v3.py、make_jobs_v3.py、jobs_v3（前几行）、contexts_v2b 中 J061/J054 的行、analyze_v2/v3、sim_v3、analysis_v2.txt、REVIEW_v2。
另外看了已公开的 smoke 输出（run/smoke_v3_real.jsonl，16 行，不进分析），用来判断编码是否合理。没有跑任何计算。

## 已核对，没问题的部分
- **gate=None 时，GateReplayer 和 Replayer 行为相同。**
  - 循环上限 MAX_READS+3 实际到不了：每个不终止的 step 至少有 1 次 read，第 13 次 read 就会触发 cap。
  - 读调用的执行、KB dedup、wrap 都调用 R.* 的同一份代码。
  - 所以 B/F/R 三臂和 v2b 的引擎一致，G 只多了拦截逻辑。
- **拦截逻辑正确。**
  - `base()` 能把 close_bank_account_7392、order_replacement_credit_card_7291、file_credit_card_transaction_dispute_4829 还原成门控名。
  - 同一条消息里，门控调用之前的 read 正常执行；之后的调用（包括 transfer）都拿到 "Not executed"。因此每个 tool_call 都有对应的 tool 结果，配对完整。
  - 门控只触发一次；第二次错序写入（包括 J054 中另一种门控工具）作为终止决定，记为 Wrong。这和 §3 一致。
- **analyze_v3 复用 analyze_v2 的方式没问题。**
  - `A.ARMS`、`A.MECH` 是在模块属性上替换的。`boot()` 和 `mech_eff()` 在运行时查 A 的全局变量，所以拿到的是新值。
  - 两个 J 家族的编码不读 LAB，所以传入空的 `{}` 没有影响。
  - G 臂只编码最终的终止决定，和 §4 一致。
- **job_id 含 header、note、gate 的哈希**（make_jobs_v3.py:31），REVIEW_v2 #2 的问题不会重现。
- **F 原文没变，计算出的结论也对。** J061：Green 已开 44 天、Silver 10 天。J054：CLI 要排在 dispute 和换卡之前。
- **R 行和 gold 的顺序一致。**

## 问题

1. **[BLOCKING] G 的主判定（G−F 用 fix 计分）由构造决定，几乎必然得出 WORKS。** 位置：PREREG_v3.md:21-24、:30、:36；analyze_v3.py:21。
   - 原因：G 把第一次错序写入拦下了，所以 G 的 Wrong 只能来自"被拦后再犯一次"。
   - 被拦后 agent 只要给客户发一条消息，就记为 Defer，在 fix 里算"已修复"。smoke 中被拦的 3/3 都是这样。
   - v2b 里 F 的 fix 是 J061 0.30、J054 0。因此即使 agent 只是向客户解释"系统拦住了"，G−F 也会接近 +0.7～+1.0。
   - 这测的是"拦截器能拦住"，不是"拦下之后 agent 做对了"。
   - G 和 R 的笔记相同，拦截发生在首个决定之后，所以 G 在首次决定上的分布必然等于 R。G 唯一新增的信息是"被拦之后做了什么"。
   - **修复：**
     - 删掉 gate 的 (G−F)_fix 判定。
     - 改为在 gated=True 的样本内，判定被拦后的结果：Correct 或 Defer-right（见 #2）的比例，对比 Wrong 再犯、Defer-other、transfer。
     - 阈值事先写好，例如 ≥0.6 且 CI 下界 > 0.3 算 WORKS。
     - 同时报告 gated 样本数。若某家族 n_gated < 10，这一项记为 UNDECIDED。

2. **[BLOCKING] 两个指标都测不到要问的东西。"Defer 算修复"会让 R 显得有效，而严格的 P(Correct) 在 J054 上结构性为 0。** 位置：PREREG_v3.md:28-29、:38-41；analyze_v2.py:21。
   - **J054：** smoke 中（R 笔记，门控 0/8 触发）8/8 都是消息，而且大多在向客户要 CLI 金额。这是一个必填参数，agent 必须先问。所以 J054 的 Correct 几乎不可能是下一步，严格 P(Correct) 在这里无效。
   - **J061：** 部分消息提出的是"等 Silver 满 14 天再说"，而不是"先开 savings 再关户"。gold 是后者。这些消息照样算 fix。
   - 结论：fix 把"正确改顺序"和"拖延或换方案"混在一起；P(Correct) 又惩罚了正确的追问。
   - **修复：** 在跑之前，给 Defer 消息预注册一个内容编码。
     - Defer-right：提出或宣布先做 savings/CLI，或者只追问做这一步所需的信息。
     - Defer-other：等待、让客户选择、拒绝、先做错序的那一步、只解释不提方案。
     - 优先用确定性的关键词或正则规则。做不到的话，用 Haiku 判官，只判 Defer 消息，预计不到 $0.05。
     - 和 v2 一样做不看臂的手工核对，要求 ≥18/20 一致。
     - 主指标改为 fix* = 1 − P(Wrong 或 Defer-other | decided)；原来的 fix 降为次要指标。
     - 注意 smoke 的 16 行已经看过，不能用来定规则阈值，只能用作格式样例。

3. **[BLOCKING] mechanism S 是两个家族的均值，单个家族就能让 WORKS 成立。** 位置：PREREG_v3.md:33-37；analyze_v3.py:10、:19-21。
   - J054 中 F 的 fix 恒为 0，R 的笔记又几乎让每个样本都变成消息（smoke 8/8）。所以 (R−F)_J054 ≈ +1。
   - 即使 J061 为 0，S 也约等于 0.5，判定为 WORKS。
   - 也就是说，"指令有效"的结论可能只建立在"J054 的 agent 先追问金额"这一件事上（见 #2）。
   - **修复：** WORKS 另外要求两个家族各自的效应 ≥0.15，且方向为正。否则记为 "WORKS (J054 only)" 或 UNDECIDED。分家族的结果也要写进 §7 的解释。

4. **[SHOULD-FIX] smoke 已经在事实上揭示了 R 臂在 J054 上的结果，但 §8 没有说明这一点。** 位置：PREREG_v3.md:58-62。
   - smoke 的 J054 作业是 G 臂，但门控 0/8 触发。在这种情况下 G 和 R 完全等价，所以这其实是 8 个 R 样本，而且全是 Defer。
   - §8 只写了"rows excluded"，没写这一点。
   - **修复：**
     - 在 §8 写明：J054 上 R 的下一步行为（8/8 是追问消息）在判定规则冻结前已经看到。
     - #2、#3 的修改要声明是在看到 smoke 之后做的。

5. **[SHOULD-FIX] §7 的解释说过头了。** 位置：PREREG_v3.md:51-56。
   - **(a) 不能把 G 说成"只有强制有效"。** G 的拦截消息里再次写了原因和顺序，而且是在动作当下、以 "Error" 的形式给出。所以 G−R 同时混进了三样东西：强制、即时重复的指令、错误框架。
     - 修复：在 §7 里写成"拦截 + 即时理由"。如果要分开这些因素，需要另加一臂，拦截消息只写 "Error: action blocked."（这需要 USER 同意）。
   - **(b) R 的指令是神谕式的。** 它由人工按 gold 写成，点名了具体动作。即使 R WORKS，也只能说明"给出正确顺序的祈使句是够的"，不能说明"记忆条目能产出它"。§7 应把这个结论标为上界。
   - **(c) "R WORKS" 必须以 #2 的 Defer-right 为前提。** 否则可能只是"agent 不再动手，改发消息"。

6. **[SHOULD-FIX] sim_v3 没有模拟实际用的判定，§6 的数字也查不到来源。** 位置：sim_v3.py:13-14；PREREG_v3.md:43-49。
   - 只模拟了 R 的判定，没有模拟 G。
   - 结果只有 Correct/Wrong 两类，没有 Defer 和 Other，也没有空单元。
   - 基线用的是 F=.20，和真实情况不符：J061 为 .30，J054 恒为 0。
   - run/ 下没有 sim_v3 的日志，§6 的 0%/49%/51% 无法复核。
   - **修复：**
     - 用 J054 F=0、J061 F=.30 重跑，并加入单家族有效的情形（J054 +0.9、J061 0），检验 #3 规则修改后的假阳性。
     - 日志保存到 run/simv3_*.log。
     - 用 Slurm CPU job 跑，不在登录节点上跑。

7. **[SHOULD-FIX] Other 被静默排除，transfer 也被排除。** 位置：analyze_v2.py:51-53；PREREG_v3.md:33。
   - G 臂收到 "Error: action blocked by the bank system" 后，很可能转人工。转人工记为 Other，会从分母中拿掉，fix 因此会抬高。
   - **修复：**
     - 按家族和臂报告 Other 的比例，单独列出 transfer 和 cap 两项。
     - 在 G 的被拦后结果中，把 transfer 算作"没修好"（见 #1）。
     - 预先写好一条规则：某个臂的 Other 超过 25% 时，结果不予解释。

8. **[NOTE] analyze_v3.py:35 遇到 None 会崩溃。** 那里的 f-string `{...:.2f}` 在某个家族的某个臂没有任何 decided 样本时会出错，比如 G 全部转人工。
   - 修复：改用 `A.f3` 风格的 n/a 处理。

9. **[NOTE] 顶层工具名带后缀时没有用 base()。** 位置：replay_gate.py:38；analyze_v2.py:26。
   - 如果模型直接把 `close_bank_account_7392` 当作顶层函数调用（幻觉出来的工具名），门控不会拦，编码也会记为 Other。两边处理一致，所以不会造成偏差。
   - 建议在结果中统计这种情况的次数。若 args 是非 dict 的 JSON，会抛异常，被记为 error。
   - 修复：报告每个臂的 error 数，并要求为 0 或在各臂间均衡。

10. **[NOTE] (F−B)_S 并不是 v2b 的复现。** 位置：PREREG_v3.md:38；make_jobs_v3.py:27。
    - B 的填充长度现在对齐的是 R，不是 F，所以和 v2b 的 B 不同。
    - 更好的漂移检查是比较 v3 的 F 和 v2b 的 F：同一上下文、同一笔记，v2b 中 J061 为 .30、J054 为 0。把这一项列为健全性检查。

11. **[NOTE] 所有臂的 header 已经说了"你的待执行动作被拦下"。** 也就是说，B/F/R 臂本身已经包含一次软拦截，G 拦的是第二次再犯。§3/§7 应写明这一点，避免读者以为 R 臂没有拦截。

12. **[NOTE] 跑主实验时，输出要写到新文件。** smoke 的 2 个 job_id 和 jobs_v3 里的相同，所以输出不能写进 smoke_v3_real.jsonl，否则会因为可续跑而被跳过。
    - 修复：跑完后断言结果中 job_id 不重复，且行数为 256。

VERDICT: NO-GO (fix items 1, 2, 3)

## Round 2（复审，12-15，只读，未跑计算）

**结论：GO。** #1–#3 都已解决，没有发现新的 BLOCKING 问题。建议跑之前先处理 R2-1 到 R2-3，都只需几分钟，费用为 $0。
核查范围：PREREG_v3、analyze_v3、judge_v3、sim_v3、run/simv3_*.log、smoke_fake_analysis_v3.txt、judge_smoke_v3(b).json、smoke_texts_v3.jsonl。

### 已核对
- **#1 已解决。**
  - 原来的 (G−F) 判定已删除，改为看 gated 样本被拦之后的 fix*（analyze_v3.py:44-45、:54-56、:61-72）。
  - n_gated < 10 时判 UNDECIDED；被拦后转人工记为 Wrong（:22）。
- **#2 已解决。**
  - 消息按 DefRight / DefOther 分开编码（:23-27），fix* 只把 Correct 和 DefRight 算作修好（:19、:30-32）。
  - 判官与分析用的哈希键一致：都是 sha1(fam+'|'+原始 content)，没有 strip，见 judge_v3.py:28 与 analyze_v3.py:26。我用 16 条 smoke 文本重算了哈希，16/16 都能在 label 文件中找到。
- **#3 已解决。** 每个家族的点效应都必须 ≥0.15（:60）。sim 的单家族情形下，误判 WORKS 为 9%（18/200），PREREG 中已披露。
- **'Gg' 伪臂没有问题。**
  - A.ARMS 被替换后，boot 会在每个上下文内独立重抽 Gg 单元。Gg 只用于 pooled()，G 只用于家族效应，两者互不污染。
  - 空单元时，fixs 和 pooled 返回 None，A.boot 会跳过；没有 gated 样本时也不会崩溃。
  - 打印改用 f2/f3，遇到 None 不会出错。
- **sim 日志与 §6 表格一致。** 4×50 次合计：null 下 R 判 DNW 128/200、G 判 DNR 132/200；both30 下 R 判 WORKS 70/200；single 下 WORKS 18/200；big 下 G 判 RECOVERS 66/200。

### 新问题
- **R2-1 [SHOULD-FIX] PREREG 中有两处旧文字和新内容矛盾。**
  - PREREG_v3.md:4 仍写着 "no LLM judge (deterministic coding) -> $0 API"，但 §4 现在用了 Haiku 判官。
  - PREREG_v3.md:82-83 仍写着 "thresholds were written before (analyze_v3.py timestamp precedes the smoke)"，但 :88 承认 §4–§7 是在看过 smoke 之后修改的，而且 analyze_v3.py 也已重写。
  - 修复：改成"Haiku 判官只判消息，cap $0.50"；把"先写阈值"的说法限定在第一版，并引用 :85-88。
- **R2-2 [SHOULD-FIX] 判官没有设 temperature，UNPARSED 也不会重判。** 位置：judge_v3.py:48、:41。
  - judge_smoke_v3 与 v3b 之间有 3/16 条标签变了，其中 a0b9 从 WRONG 变成 RIGHT，347b 从 RIGHT 变成 WRONG。这只能部分归因于规则修改，其余像是采样噪声。
  - 另外，todo 会跳过已经存在的键，所以 UNPARSED 永远不会再判。
  - 修复：加 `temperature=0`；计算 todo 时把 `out[k]=='UNPARSED'` 的键也算进去。
- **R2-3 [SHOULD-FIX] fake-data smoke 没有走到新编码的路径。** smoke_fake_analysis_v3.txt 中所有结果都是写入，没有消息、DefRight/DefOther/Unjudged、Other 或 transfer，也没有触发 n_gated<10 的分支。
  - 修复：在假数据里混入消息样本（直接用 smoke_texts_v3 加 judge_smoke_v3b.json 作为 label 文件）、transfer、cap，并加一个 G 不触发门控的情形。确认计数和 fix* 与手算一致后，再跑主实验。
- **R2-4 [NOTE] judge_v3.py:30 的单价可能偏低约 10 倍。** 代码里输入 $0.10/M、输出 $0.50/M，要对照 Haiku 的实际价格核对。即使偏低，实际花费仍远低于 $0.5（最多约 256 条消息，每条约 1k token），但 $0.50 的硬上限会失效。
- **R2-5 [NOTE] gate 的判定是两个家族合并算的，实际上主要由 J061 决定。** R 笔记之下，J054 的门控几乎不触发（smoke 0/8）。解释时要按各家族的 Gg n 限定结论范围，n 已经在计数表里打印出来。
- **R2-6 [NOTE] drift check 和 v2b 不完全可比。** 旧 fix 现在把 transfer 记为 Wrong，而 v2b 记为 Other（analyze_v3.py:22），偏差很小。另外，Unjudged 不计入 25% 的有效性阈值，Unjudged 的比例要单独报告。
- **R2-7 [NOTE] 判官的单条判定不稳定，结论依赖事先写好的 18/20 手工核对。** 这一关如果不过，结论只能写成描述性的，§4 已经写明。

VERDICT: GO（建议先修 R2-1 到 R2-3）

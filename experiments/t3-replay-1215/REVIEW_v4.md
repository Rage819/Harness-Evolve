# REVIEW_v4：t3-replay PREREG_v4（独立审稿，12-15）

**结论：NO-GO，要先修 #1、#2。** 两项都可以只改文字和分析（$0），不用重新生成上下文。如果选择加一臂，只多 88 个本地 job。
核查范围：PREREG_v4、make_jobs_v4、jobs_v4（前 2 行）、judge_v4、analyze_v4、analyze_v3/v2 中被复用的函数、sim_v4 和 run/simv4_*.log、smoke_fake_analysis_v4.txt、smoke_fake_v4_check.py 及其假数据，背景材料是 PREREG_v3、REVIEW_v3、analysis_v3.txt、contexts_v2b 的 J086 行。
另外只读了 v2b 的 J086 结果（results_v2.jsonl，属于 TRAIN/DIAG，§8 已声明看过），用来核对基线。没有跑任何计算，没有打开测试集。

## 已核对，没问题的部分
- **monkeypatch 没有泄漏。**
  - v4 路径上，只有 `A.boot` 在运行时读取模块全局变量 `ARMS`（analyze_v2.py:73）。analyze_v4.py:12 把它改成了 ['B','F','R']。
  - `V.FAMS`、`A.MECH`、`V.ARMS` 只被 `V.mech`、`V.pooled`、`V.primary` 使用，v4 不调用这些函数，所以设不设都没有影响。
  - 'Gg' 只在 arm=='G' 时生成（analyze_v3.py:44），v4 没有 G 臂，所以也不会出现。
  - `eff()` 在 primary 和 per-task 中的参数顺序都正确。`ct=[]` 时返回 None，打印为 n/a。`verdict` 能处理 None。
- **数值编码。**
  - '500.0'、500、'500'、'5e2' 都记为 Correct（analyze_v2.py:29-31 的 `float()`）。
  - '$500'、'500 USD'、None、缺字段、arguments 不是合法 JSON，都记为 Wrong。这与 §4 的"不可解析记为 Wrong"一致（另见 #8）。
- **哈希键一致。** judge 用 `sha1(fam|原始 content)`，analyze_v3.outcome 用的是同一个键。UNPARSED 会重判，单价按保守值计算。
- **job_id 带 "v4|" 前缀，并包含 header 和 note 的哈希。** 不会和 v3 撞号。11 个 trial 各对应 1 个上下文，264 个 job。
- **sim 日志与 §6 表格一致。** 4×50 次合计：
  - null：DNW 21/200 = 10.5%
  - +.15：WORKS 91/200 = 45.5%
  - +.30：WORKS 192/200 = 96%
  - sim 调用的是真实的 `W.primary` 和 `W.verdict`，所以模拟的是实际判定规则。

## 问题

1. **[BLOCKING] fix* 把 500 算作对，但这 11 个上下文的 gold 都是 50。v2b 中 F 的"提升"几乎全部来自写 500，R 很可能只是把更多样本推向 500。** 位置：PREREG_v4.md:7-10、:25-28、:52-56。
   - gold 都是 50：REVIEW_v2.md:68、F2_RULES.md:116（唯一 gold 为 500 的交易 btxn_5690… 不在这 11 个上下文里）。
   - v2b J086 写入值的分布（results_v2）：
     - B：写 50 的 13/44，写 500 的 4/44。
     - F：写 50 的 4/40，写 500 的 22/40。
     - 也就是说，按 gold 看，F 让写对的比例从 0.30 降到 0.10。§1 说"F already helped (.39→.68)"，只在"值落在 {50,500} 内"这个意义上成立。
   - R 写的是 "one of these tier amounts (50 or 500)"，F 的推理又写着 "otherwise $500"。所以一个 WORKS 结果最可能的含义是：原来写 189.99 的样本改写成 500，而任务照样失败。
   - 这样一来，§7 的 "memory entries for J should be written as actions" 会推荐一种不提高通过率的写法。
   - **修复（$0）：**
     - 预注册一个次要指标：每臂的 P(写 50 | decided) 和 P(写 500 | decided)，以及 (R−F) 在 P(50) 上的效应和 CI。
     - §1 写明：按 gold 计，F 在 v2b 中降低了写对的比例（0.30→0.10）。
     - §7 改为：WORKS 只表示"写入值进入了可接受集合"，不表示任务被修好。如果 R−F 在 P(50) 上 ≤0，结论要写成"R 增加的是可接受但仍然错误的值"，并删去"J 的记忆条目应写成动作"这句推荐。
     - 注意：按 F2_RULES.md:113-117，从可观测信息推不出 50 还是 500。因此 {50,500} 作为"可达上限"的编码可以保留，但不能把它当作修好了任务。

2. **[BLOCKING] R 不是"同构造、不加新事实"。它加入了字段语义，因此 R−F 不能说明"结论→动作"这个缺口具有普遍性。** 位置：PREREG_v4.md:17-21、:53-54；make_jobs_v4.py:10。
   - F 的余量全部集中在 4 个上下文：task_086 的 4e98e669、898c3aa6、c40e18a1、caca80aa。这 4 个上下文中，v2b 的 B 和 F 都是 4/4 写 189.99，即交易金额。
   - 写 189.99 很可能就是"按 F 的结论行动"的结果。tool schema 说 "maximum dollar amount … based on Regulation E reporting timing rules **and the disputed amount**"（F2_RULES.md:15），所以 min($500 档, $189.99) = 189.99 和 F 的结论是相容的。
   - R 的 "set to one of these tier amounts" 恰好排除了这种读法。它其实就是 v2 F 中那句 "must be 50 or 500 - one of the policy tier amounts, not 0 and not the transaction amount" 换了个说法（build_v2.py:108）。REVIEW_v2.md:28-32 正是因为这句话"等于编码器的 Correct 集合"才把它删掉。
   - 对比 v3：v3 的 R 只把 F 中已有的冲突结论写成先后顺序，没有新增语义。v4 的 R 同时新增了两样东西：(a) 祈使形式，(b) "字段取档位本身，而不是 min(档位, 金额)"这一条语义。
   - **修复，二选一：**
     - (a) 加一臂 Rd = F + 陈述句 "- The customer_max_liability_amount field takes the tier amount itself (50 or 500), not the disputed amount."。信息量与 R 相同，但不是祈使句；同样 k=8，增加 88 个 job，$0。然后把 "R−Rd" 作为"动作形式"这一结论的主判定，把 "Rd−F" 作为语义贡献报告。
     - (b) 不加臂，改写 §3 和 §7：删去 "adds no new fact / same construction"，改为"加一行把档位绑定到字段并写成动作"。§7 删去"不限于顺序冲突"的推论，WORKS 只能说明"这一行有用"，不能区分是哪个因素起作用。

3. **[SHOULD-FIX] 编码不检查 transaction_id。v2b 中约 27% 的 J086 写入针对的不是 note 里的那笔交易。** 位置：analyze_v2.py:27-31；PREREG_v4.md:25-26。
   - v2b 中，每臂各有 12 次写入（B 12/44，F 12/40）落在别的交易上：
     - c519bdb5（note 写的是 a917）：实际写 c671
     - c40e18a1（note 写的是 179f）：实际写 a917，有一次写成幻觉 id "btxn_31"
     - dda98d0f（note 写的是 a917）：实际写 49f13fb7ddf6
   - 原因：header 说待执行动作被拦下了，agent 常常转去处理队列里的下一笔争议。
   - 这种写入被当成"J086 决定"计分。但 note 的结论（60 天内，所以是 50 或 500）是针对另一笔交易算出来的。49f13…、a44c… 的日期没有核实，{50,500} 对它们不一定成立。
   - 另外，R 写的 "file **the** dispute" 可能改变 agent 选择哪一笔交易，这和数值效应混在了一起。
   - **修复：**
     - 每个写入额外记录 txn_match，即 transaction_id 是否等于 note 中的 btxn，按臂报告比例。
     - 预注册一个敏感性分析：主判定只算 txn_match 的写入，其他写入记为 Other；或者反过来，保留现编码作为主判定、把只算匹配写入作为敏感性分析。两种做法都行，但必须在跑之前选定。
     - 跑之前从 TRAIN 的 DB 核实这些"别的交易"的日期是否都在 60 天内。幻觉 id 预先规定记为 Wrong。

4. **[SHOULD-FIX] sim 的基线形状和真实数据不符。** 位置：sim_v4.py:12；PREREG_v4.md:43-48。
   - sim 设 F=.65，每个上下文加 U(±.25) 的偏移。实际 v2b 中 F 是两极分布：7 个上下文在 3/4 到 4/4 之间，4 个是 0/4，而且是确定性的 189.99。
   - 所以真实的 R−F 只可能来自这 4 个 run，涉及 2 笔不同的交易（a917 和 179f 的交易日期）。要达到 0.15，需要这 4 个上下文平均翻转约 41%。
   - 两极分布下，单元格内的方差接近 0，跨 run 的方差变大，CI 的形状会和 sim 不同。
   - 另外，null 的 4 份日志中 DNW 分别是 10/2/8/1（每份 50 次），彼此差异偏大（χ²≈11，df=3）。要么增加次数，要么报告合并后的数字和区间。
   - **修复：** 用 v2b 各上下文的真实 F 比例重跑 sim，只在 4 个地板上下文上加效应 g，使均值分别为 0、.15、.30。在 Slurm CPU 上跑，日志写到 run/simv4b_*.log，并用新数字替换 §6 的表。

5. **[SHOULD-FIX] 判官评分规则会误判"另一笔争议"的消息，也没有中性标签。§4 说"没有真实 J086 消息"，这不准确。** 位置：judge_v4.py:7-15；PREREG_v4.md:27-31。
   - task_085/086 的对话里有不止一笔争议，例如 QuickCash ATM 短款 $100。v2b 的 F 消息中就有 "QuickCash ATM dispute has been filed … Disputed amount: $100.00 … Provisional credit: $100.00"。
   - 判官只看消息，不知道哪一笔是待处理的。它可能把 "$100" 当成"说出了别的 liability"而判 WRONG。
   - 只汇报状态、不涉及待处理争议的消息，RIGHT 和 WRONG 都对不上，判官只能随便选一个。
   - v2b 中有 9 条真实的 J086 消息（none 1、D 4、F 4），可以拿来做评分规则的开发集。
   - **修复：**
     - 在规则中写明："争议金额、临时退款这类数字，如果没有说成客户的最大责任，不算 liability"。
     - 增加第三个标签 NONE，用于既没提待处理争议的 liability、也没追问、也没放弃的消息，编码为 Other。
     - 用这 9 条 v2b 消息测试规则并记录一致率。这些消息不进入分析。

6. **[SHOULD-FIX] §7 说过头了。** 位置：PREREG_v4.md:53-57。
   - WORKS 的结论被推广到"J 的记忆条目"。但证据只有 1 个家族、≤4 个起作用的 run、2 笔交易，而且受 #1 和 #2 的混淆。
   - UNDECIDED 分支写着 "may need … the exact value"，但确切值（50）从可观测信息推不出来（F2_RULES.md:113-117）。写进记忆等于拟合 gold。
   - **修复：** 把结论范围限定为 "J086 的下一步决定、可接受集合、手写的一行"。删掉 exact value 的建议，或者明确写出"它需要 gold 才能得到，不可用"。

7. **[SHOULD-FIX] drift check 两边的口径不一样。** 位置：analyze_v4.py:36；PREREG_v4.md:39。
   - 打印出的 v2b 数字（B .39、F .68）是 old fix：消息算修好，transfer 记为 Other。v4 只计算了 fix* 和 strict。
   - 另外，B 的填充长度现在对齐的是 R，不是 v2b 的 B（见 REVIEW_v3 #10）。
   - **修复：** 照 analyze_v3.py:89 的做法计算 old fix，并让 transfer 记为 Other，与 v2b 一致。只拿 F 做漂移比较。

8. **[NOTE] 边界情况的编码没有在假数据中测过。** 位置：analyze_v2.py:24-31；run/smoke_fake_v4.jsonl。
   - 假数据只覆盖了 call_discoverable_agent_tool 加上干净的数字或数字字符串。没有覆盖这些情况：'$500'、None 或缺字段、arguments 是 dict 或不合法的 JSON、liability 写在顶层 args 里、顶层直接调用带后缀的工具名（不经过 base() 处理，会记为 Other）。
   - **修复：** 预先规定这些情况的处理，例如 '$500' 是否记为 Wrong。每臂报告"不可解析"的数量，并把这些情况加进假数据。

9. **[NOTE] 描述表不好读。** 位置：analyze_v4.py:44-53。
   - `str()` 会把 500、'500'、'500.0' 拆成三项。非争议工具的写入会显示成 'None'，和"字段缺失"混在一起。
   - **修复：** 先用 float 归一化。按 (工具, 数值, txn_match) 计数。

10. **[NOTE] 运行前的记录还不完整。**
    - PREREG 没写结果文件名。应当写到新文件 run/results_v4.jsonl，跑完后断言共 264 行，job_id 不重复。
    - 运行前写 FROZEN_v4.sha256，覆盖 make_jobs_v4、jobs_v4、judge_v4、analyze_v4、sim_v4。
    - §5 说 "0 coding mismatches"，但 smoke_fake_v4_check.py 的输出没有存档。请保存到 run/ 下。
    - judge_v4.py:2 的 usage 还写着 judge_v3.py，属于笔误。

11. **[NOTE] .15 的门槛本身合理，但需要补充两点说明。**
    - 真实效应正好是 .15 时，判为 WORKS 的概率约 46%，这是门槛按点估计设定的必然结果。
    - DNW 的条件是 CI 上界 < .05，在 null 下只有约 10% 会判成 DNW，§6 已经承认这一点。
    - 结合 #4：余量只有约 4/11 ≈ .36，上限是 F 的天花板，而不是 1。

VERDICT: NO-GO (fix items 1, 2)

## Round 2（复审，12-15，只读，未跑计算）

**结论：GO。** #1、#2 都已解决，没有新的 BLOCKING。建议启动前先处理 R2-1 到 R2-3，都只需改文字或少量代码，费用为 $0 或 <$0.01。
核查范围：PREREG_v4（修订版）、make_jobs_v4、analyze_v4（重写版）、judge_v4、sim_v4、run/simv4_*.log、v2b_j086_ctx_base.json、v2b_j086_msgs.jsonl、judge_v2b086_msgs.json、smoke_fake_v4_check.py/.out、smoke_fake_analysis_v4.txt。

### 已核对
- **#1 已解决。**
  - §1 写明了 gold=50，以及 F 让 P(50) 从 13/44 降到 4/40。
  - §7 把"修好"限定为"写入值落在可接受集合内，不是 gold 值，也不是任务成功"。
  - analyze_v4.py:84-87 报告了各臂的 P(50) 和 P(500)，以及 R−F 在两者上的 CI。
- **#2 已解决。**
  - Rd（make_jobs_v4.py:12、:20）信息量和 R 相同，是陈述句。R 与 Rd 的差别是祈使形式，加上 "file the dispute" 这个行动指令，这正是要检验的"结论→动作"。
  - §3 写明 R−F 是"形式 + 字段语义"，并指出 v3 也有同样的混淆。
  - 一共 352 个 job：4 臂 × 11 个上下文 × k=8。
- **全局变量和调用顺序都没问题。**
  - analyze_v4.py:15 在 import 时设定 `A.ARMS` 为 B/F/Rd/R，所以 sim 和 V2 表的 bootstrap 都会重抽 Rd 单元。:84 再设一次是多余的，无害。
  - `outcome` 包装里的 NONE 分支只处理消息，strict_txn 分支只处理 dispute 写入，两者不会同时命中，先后顺序无关。
  - TGT 的正则 `transaction (\S+?):` 匹配到的是 F 第一行的 btxn（"Transaction date" 是大写 T，不会误匹配）。
  - sim 不依赖 TGT。smoke check 会自己填 `W.TGT`。在 __main__ 中，TGT 先填好再调用 `build`。
- **sim 日志与 §6 一致。** 4×50 次合计：
  - null：DNW 113/200 = 56.5%，UNDECIDED 87/200 = 43.5%
  - +.15：WORKS 93/200 = 46.5%
  - +.30：WORKS 200/200
  - 日志中的 headroom 为 .318，与 ctx_base 吻合：6 个上下文为 1.0，2 个为 .75，3 个为 0。
- **假数据检查通过。** 编码不一致 0 条；4 个臂的 fix* 手算与代码一致。假数据已覆盖 '$500'、None、坏 JSON、顶层后缀名、off-target、NONE、UNPARSED。

### 新问题
- **R2-1 [SHOULD-FIX] 追问账单日期这类最好的行为，现在被记为 NONE，也就是 Other，从分母中剔除。这与 v3 的口径不同。** 位置：judge_v4.py:16；PREREG_v4.md:36-40。
  - v2b 的 9 条消息中，有 4 条是在问"账单日期是哪天"。这是唯一可能得到 gold 值 50 的路径。
  - v3 把"追问所需信息"算作 DefRight。v4 改为剔除，所以如果 R/Rd 引出更多追问，这些样本会从分母中消失。追问多时，还可能触发"Other > 25%"的规则。
  - **修复：**
    - 用确定性规则（消息中含 "statement date" 或 "statement" 加 "date"）统计各臂的"追问账单日期"份额。
    - 预注册一个敏感性分析：把这类消息记为 DefRight，即 v3 口径，再计算两个主判定。

- **R2-2 [SHOULD-FIX] 评分规则开发集一致率 7/9（78%），低于主检查 90% 的门槛，规则也没有据此修改。** 位置：PREREG_v4.md:41-43；judge_v4.py:13-16。
  - 两处分歧：
    - "不知道日期的话我就用 $500" 是有条件的 $500 提议，应判 RIGHT，判官给了 NONE。
    - 一条只罗列三档政策、没给出本争议金额的消息，应判 NONE，判官给了 WRONG。
  - 另外，judge_v4.py（07:05）晚于 judge_v2b086_msgs.json（07:01），开发集标签可能出自旧版规则。
  - **修复：**
    - RIGHT 中加入"有条件地提议 $50 或 $500 也算"。
    - NONE 中加入"只罗列政策档位、没有给本争议定值"。
    - 用最终版规则在这 9 条消息上重判一次（不到 $0.001），把一致率写进 §4。

- **R2-3 [SHOULD-FIX] §7 中"P1 WORKS 且 P2 not → 增益来自内容"这一推论太强。** 位置：PREREG_v4.md:74。
  - "P2 not" 包含 UNDECIDED。UNDECIDED 不等于"形式没有作用"。
  - sim 只模拟了 Rd=F 的情况。如果 Rd 已经吃掉一部分余量，R−Rd 的上限会低于 .15，P2 结构上就很难判 WORKS。
  - **修复：**
    - 只有在 P2 为 DOES NOT WORK，且 (Rd−F) 的点估计 ≥ .15 时，才写"来自内容"。
    - P2 为 UNDECIDED 时，写"形式与内容无法分开"。

- **R2-4 [NOTE] 主编码和数值表对 '$500' 的处理不一致。** 位置：analyze_v4.py:20 与 analyze_v2.py:29。
  - 主编码中，`float('$500')` 失败，记为 Wrong。
  - `val()` 会先去掉 '$'，所以 P(500) 表里记为 500。
  - **修复：** 二选一统一口径，并在 §4 写明。

- **R2-5 [NOTE] `is_dispute` 对顶层后缀名调用了 base()，主编码没有。** 位置：analyze_v4.py:22。
  - 结果是顶层后缀名的调用在 txn 表里算作 dispute，但在主编码中记为 Other。
  - 对主判定没有影响，只影响描述表。

- **R2-6 [NOTE] TGT 只在 __main__ 中填充。** 位置：analyze_v4.py:41-46。
  - 如果别的脚本 import 后直接调用 `build(strict_txn=True)`，敏感性分析会悄悄失效：`target` 为 None，所以一条都不会被改成 Other。
  - **修复：** 在 `build` 里加 `assert TGT or not kw.get('strict_txn')`，或者在模块层面填充 TGT。

- **R2-7 [NOTE] 敏感性分析的 S2 没有打印 Other 份额。** v2b 中约 27% 的写入是 off-target，敏感性分析的某些臂很可能超过 25%。请打印出来，并写明 25% 规则不适用于敏感性分析。

- **R2-8 [NOTE] sim 的基线与主指标口径不同。** 位置：v2b_j086_ctx_base.json。
  - sim 用的是 old fix（消息算好）。在 fix* 口径下，caca80aa 的 3 条消息都是 NONE，F 应该是 0/1，不是 .75。
  - 所以真实余量约为 .36，比 sim 的 .318 略大。不影响 §6 的结论。

- **R2-9 [NOTE] 一个臂没有任何结果时会除零。** 位置：analyze_v4.py:61，`c['Other'] / n`。改用 `n or 1`。

- **R2-10 [NOTE] FROZEN_v4.sha256 还没有生成。** 按 §8，启动前要写好，并把最终版的 judge_v4 一起纳入。

VERDICT: GO（建议启动前先修 R2-1 到 R2-3）

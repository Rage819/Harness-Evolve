# REVIEW v6（独立审阅，2026-12-15，只读；未打开 lessons_v6.json 的 lesson 正文，也未接触测试集）

## 已核实（无问题）
- 冻结哈希：`sha256sum -c` 对 FROZEN_v6_lessons / FROZEN_v6_analysis / FROZEN_v5_engine 全部 OK。analyze_v6.py 的 mtime（09:28:04）早于
  smoke 输出（09:32:39），说明正则和入选规则不是在看到计数之后写的；PREREG_v6.md（09:33:11）是在 smoke 之后改的（见 N4）。
- run/jobs_v6.jsonl：504 个 job，arm 为 BA/SpecS/SpecX 各 168 个；家族分布 J086 198、K020 162、J061 90、J054 54；28 个 context 与 v5 完全一致，
  每个 context 的 header_text 也与 v5 一致（差异 0）。
- 笔记来源：SpecS 的 note 等于 `L[tid|另一池|half]`，SpecX 的 note 等于 `L[PAIR[tid]|另一池|half]`，不匹配数为 0。lesson 的 `runs` 全部来自
  另一池、对应的 task，context 自己的那条 run 一次也没有被用到（0/336）。samples 0–2 用 half a，3–5 用 half b，全部正确。
- BA：是 filler 的前缀，长度与同一样本的 SpecX lesson 相同（135 个差 0 字符，33 个因 rstrip 差 1 字符）。
- job_id：v6 内部唯一，与 v5 的 job_id 交集为 0（v6 的哈希串带 "v6|" 前缀）。analyze_v6.load 中的 BA→BA6 改名只作用于 v6 那一组
  （analyze_v6.py:29、37），v5 的 BA 保持原名，jobs 字典里没有发生覆盖。
- bootstrap 的 arm 列表：analyze_v6.py:13 在 `import analyze_v5`（它会把 A.ARMS 设成 v5 的列表）之后才设 `A.ARMS = ARMS`（8 个 arm，
  含 BA6）。A.boot 在调用时读取 A.ARMS，所以 BA6/SpecS/SpecX 都会被重抽样。
- judge.py、judge_v3.py、judge_v4.py 只按 family 和消息文本打标，与 arm 无关，所以新的 arm 名不会产生 Unjudged。
- runner 续跑时会重跑 error 行（run_replay_v3.py:18）。
- lesson 长度：v6 为 751–1045 字符，v5 为 857–1070 字符，量级相同（v6 略短），因此与 v5 的跨 run 比较不受长度混淆。两版 lesson 的词数都超过了
  "<=120 words" 的要求（v6 为 124–167 词），属于同一种偏离。

## BLOCKING
无。

## SHOULD-FIX（都可以在 run 期间或读结果之前完成，不需要碰 executor；做完后重新 hash 并在 §8 注明）

S1. **机制正则有确定的 bug，而 §7 的两个"Neither"分支要靠它来判断（analyze_v6.py:14-17；PREREG_v6.md:48-50）。** 我用合成句子测过：
   - task_054：`CLI` 没有加词边界，又在 re.I 下匹配，因此 "declined … before"、"client first" 都会命中；而且这条正则不分方向，
     "file the dispute before the credit limit increase"（错误顺序）也会命中。smoke 中 054 的 4/4 很可能被高估。
   - task_061：漏掉了 "Before closing the checking account, open the savings account."（正确顺序）。
   - task_085/086：`[^.]` 被小数点截断，"$50.00 … $500.00" 不命中；不带 $ 的写法（"50 … or 500"）也不命中。
   - task_020/027：只认 microsoft|coursera，用类别描述的写法（如 "software / online-learning merchants are excluded"）会漏掉。
   **修复：** §7 的分支判断改用一个现在就登记的人工（或 Haiku）盲编码：48 条 lesson（v5+v6），按每个任务一句话的 rubric 判断
   "piece 存在且方向正确"，编码时不看 arm 结果。现有正则保留为第二指标，原样报告（因为它已经被看过，不改）。另外可以附一个修正版正则：
   `\bCLI\b`、方向限定、`\$?\s?50(\.00)?\b`，并明确标注为"看过计数之后的修正"。

S2. **§7 的解释把效应归因于"允许写具体内容"，但 v6 改的不止这一处（PREREG_v6.md:5-7、12-17、46；lessons_v6.py:28-31）。** v6 的 prompt 同时做了三件事：
   (a) 解除具体内容的禁令；(b) 给出例子类型清单：商户包含或排除、阈值/档位、步骤顺序、表单字段值；(c) 加了 "check/verify 没用" 这一句。
   (b) 的四类正好一一对应四个家族的缺失 piece（K020 对应排除商户，J086 对应档位和字段值，J054/J061 对应顺序），而且是从同一批任务的
   v2b–v4 手写 note 中归纳出来的。它没有泄露内容（没有商户名、金额或顺序），但泄露了"该找哪一类事实"，等于在被测任务上做了选择。
   **修复（只改文字）：** H6 和 P1 改写为"要求具体 policy 并提示这些类型的 writer prompt"。P1 HELPS 只能算 v9 规则改法的乐观上界；
   要改 v9 statement rule，必须先在类型清单没有用过的任务上验证。P1 HELPS 不能单独归因于"names allowed"。

S3. **SpecS（以及 K020/J086 这类近同构配对的 SpecX）可能只是把 grader 透露的 gold 抄了过去（PREREG_v6.md:46-47）。** writer 看到的输入是
   verifier_summary.render 加 ahe_view。v5 禁止写"本 run 特有的金额"，这条路是堵住的；v6 明确要求写出"字段该填什么值"，这条路就打开了。
   这对 loop 是忠实的（debugger 在 train 上确实看得到这些），但对主线（held-out 增益）意味着：P2 HELPS 可能只是"同任务记忆"，不是
   "具体性有用"。**修复：** 在 §7 P2 分支写明这一点。机制编码（S1）里加一列："lesson 中的值或顺序能否只靠 policy 文本推出，还是只能
   来自 grader 文本"。这一列可以事后对 lesson 和 grader 输入做比对，不需要再跑 executor。

S4. **K020 入选规则改了，需要一行稳健性输出（analyze_v6.py:51-56；PREREG_v6.md:31-32）。** 这个改动本身我认为合理，原因有三：Hand 不在 v6
   的对比里；v5 自己的原则（REVIEW_v5 R2-2）就是"处理臂造成的 Other 交给敏感性指标"；即使把 K020 Hand 的 Other 记为未修复
   （34/54 − 3/54 ≈ +.57），阳性对照依然成立。但这个改动是在看过 v5 结果之后做的，K020 的 Hand 效应最大，会把均值往上推。
   **修复：** 预先登记并打印"按 v5 规则入选（K020 OUT）"时的 P1/P2 均值、CI 和判定。两种规则的判定不一致时，结论写成"依赖 K020"。

S5. **§7 没有覆盖最可能出现的结果（PREREG_v6.md:45-50）。** §6 说真实效应为 +.20 时 HELPS 的概率只有 40%，所以 UNDECIDED 很可能出现，
   但 §7 只写了 HELPS 和 "Neither" 两种情况，也没有 "P1 HELPS 而 P2 不 HELPS" 这一格。**修复：** 补上这两格。
   UNDECIDED：只报告估计值和 CI，不改 v9 规则，不追加 k。P1-only：按 lesson 质量的抽样差异处理，不按"迁移优于同任务"解读。

S6. **跨 run 的次要比较需要预先写好降级条件（PREREG_v6.md:36；analyze_v6.py:73-79）。** SpecS − AutoS、SpecX − AutoX 和
   recovered share（分子是 Spec − BA6，分母是 v5 的 Hand − BA）用的是两个不同时间、不同 server 实例的 run。**修复：** 预先写明：
   drift（BA6 − BA）的 CI 不含 0，或 |drift| ≥ .10 时，这些跨 run 次要量标为"不可解释"。

## NOTE
N1. analyze_v6.py:47-49 的 "mean fix* per family x arm" 是把所有样本合在一起算的 fix*，而 v5（analyze_v5.py:88）是 context 均值。所以 smoke 中
    v5 的 K020 BA 显示为 .06，v5 报告里是 .13。这一项只是描述性的，不影响判定，但跨版本对比时会误导。建议改成
    `A.fam_effect(S, f, allc, a, None, score=V.fixs)`，或者把标签改为 "pooled"。
N2. 敏感性指标只在已入选的家族上计算（analyze_v6.py:66），而 v5 R2-2 是在所有 Hand-pass 家族上计算。两者只在某个家族因 BA6 的 Other
    超过 25% 被剔除时才有区别。应在 §5 注明，或者改回 v5 的做法。
N3. 加入 BA6 之后，A.ARMS 变成 8 个，bootstrap 的随机数消耗随之改变，所以入选用的 v5 Hand − B 的 CI 与 v5 报告有轻微差别
    （J086 下限 .36 对 .37）。各家族下限都远大于 0，不会翻转入选结果。如果想完全确定，可以把 v5 Hand − B 的入选结果写死为
    analysis_v5.txt 中的值。
N4. 提前看到的正则计数：lesson、job 和 analyze_v6.py 都在 smoke 之前冻结，所以不可能影响 executor 结果，也不可能影响判定规则。
    PREREG_v6.md 是在 smoke 之后保存的，§8 应写明 smoke 之后改了哪些节（若只加了 §8，就写"只加了 §8"）。剩下的风险只在 §7 的措辞，
    S1 的盲编码可以把它消除。另外，这些计数显示 K020/J086 的 lesson 大多没有命中正则；如果之后 K020/J086 HELPS，那正说明正则存在
    假阴性（S1），而不是 piece 不起作用。
N5. 长度：BA6 只与 SpecX 等长。SpecS 与 SpecX 在单个 context 上的长度差在 ±228 字符以内，按家族平均，J054 为 −150，J061 为 +162，
    K020/J086 接近 0。v5 中 BA − B（不同长度的 filler）约为 −.03，所以长度效应很小，SpecS − BA6 基本不受这个混淆影响。
N6. 两个 primary 之间没有做多重比较校正。这与 v5 一致，只需注明。
N7. 合并标签时以内容哈希为键，v5 和 v6 中相同的消息文本会共用一个标签，传参顺序在后的文件覆盖前面的。影响可以忽略。
N8. 结论层级（oracle 时机、replay、下一步决策）在 §1 已写清。主线看的是 held-out 增益，这个实验最多说明"自动 lesson 能不能携带并传递
    缺失的 piece"，不能直接作为 held-out 的证据。

VERDICT: GO（没有 BLOCKING。S1–S6 只改文字和一个附加分析脚本，可以在 executor 运行的同时完成，但要在读 results_v6 之前重新 hash）

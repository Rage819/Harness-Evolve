# REVIEW v7-A（独立审阅，2026-12-15 ~09:55，只读；未打开 lessons_v7a.json / lessons_v6.json 的 lesson 正文，只看 key、长度、in_tokens；未接触测试集）

## 已核实（无问题）
- 冻结哈希：`sha256sum -c FROZEN_v7a_*.sha256` 全部 OK（PREREG_v7a、lessons_v7a.py、run/lessons_v7a.json、make_jobs_v7a.py、run/jobs_v7a.jsonl、
  analyze_v7a.py、mech_code_v6.py）。
- transcript_full（lessons_v7a.py:34-66）与 bench_t3.transcript（causal-evolve-v9/bench_t3.py:296-319）逐行对比：customer / agent[:800] /
  tool call[:1500] / 非 KB 的 tool result[:1500] / 跳过 system 与 opening / 中段截断格式全部一致。只有两处不同：(1) KB_search 结果用
  `kb_text(c, 10**9)` 且不再 `[:300]`；(2) 同一 run 内重复文档换成 `[id]: (document shown above)`；外加 cap 150k→250k（已在 PREREG §2 披露）。
- 文档切分与 ID 正则：在全部 48 条源 run 上实测（只输出计数，不打印文档）：KB_search 调用中 `kb_text` 切出的文档数与 `" || "` 再切分的数目
  完全一致（split mismatch 0），`(.*?) \[(\S+)\]: ` 匹配 100% 的文档（nomatch 0），没有 `[?]` 这种会被错误去重的 ID（0），文档正文里没有
  `" || "`（0）。只有 2 次 KB 结果是单段（不走切分，整段原样保留，正确）。
- 输入长度：in_tokens 70,352–185,793，全部 < 200k 上下文；24/24 个 key 齐全；v6 平均 lesson 917 字符，v7-A 938 字符（长度几乎相同，
  所以 v7-A vs v6 的差不来自 lesson 长度）。
- run/jobs_v7a.jsonl：504 个 job，BA7/SpecS7/SpecX7 各 168；家族 J086 198、K020 162、J061 90、J054 54；(ctx_key, header_text) 集合与 v6 完全
  相同（28 个）。SpecS7 = 同 task 另一池、SpecX7 = 配对 task 另一池、half 与 sample 对应（0–2→a，3–5→b），不匹配 0；context 自己那条 run
  从未进入 lesson 的 runs（0/336）；BA7 长度 = 对应 SpecX7 lesson 长度（差 >1 字符的 0 个）。job_id 与 v5、v6 交集均为 0。
- analyze_v7a：A.ARMS 在两个 import 之后被设为含 BA7/SpecS7/SpecX7 的全表（analyze_v7a.py:50），boot（analyze_v2.py:61 起）用的是模块级
  ARMS，所以新 arm 会被重抽样；v6 的 BA→BA6 改名只作用于 v6 那组（analyze_v7a.py:56）。dd（:51-53）= (a7−BA7) − (a6−BA6)，两项都在同一
  bootstrap 样本 smp/SS 上算，符号与 PREREG §5 一致。inclusion 加入了 BA7 的 Other（:73），与 PREREG 一致。prim() 与 v6 的判定逻辑一致
  （verdict + without-J054 + sensitivity 降级）。outcome 不依赖 arm 名（analyze_v3/v4 的 outcome 只看 job/结果/标签），新 arm 名不会被误判。
- 250k cap 是否丢掉关键部分：9/48 条 run 被中段截断（task_061 8 条中的 7 条，task_027 2 条）。用粗正则（只输出 True/False）检查关键条款
  （061：“14 days”与 checking 同段；027：Microsoft/Coursera）——9 条截断 run 截断后的文本里条款都还在。粗正则对 054 无效，但 054 的 run
  都没有被截断。

## SHOULD-FIX
- S1（封存泄漏，需披露）：run/smoke_fake_analysis_v7a.txt 的末尾“mechanism: regex”一段是对 **真实** 的 lessons_v5/v6/v7a.json 算的
  （analyze_v7a.py:117-123 直接读 run/lessons_{v5,v6,v7a}.json，不读 smoke 数据），所以 v6 与 v7-A 每个 task 含 piece 的条数已经显示出来
  （v7a 高于 v6）。smoke 输出时间 09:50:49，PREREG_v7a.md 与 FROZEN_v7a_analysis 在 09:51:16 才冻结，即 §7 的解读是在看到这些计数之后定稿的。
  对执行器结果没有影响（lessons、jobs 早已冻结），但违反“不读 lesson 直到分析”的封存，也同样泄露了 v6 的计数（v6 正在跑）。
  修复：在 PREREG_v7a §2（以及 PREREG_v6 §9）加一句披露；以后的 smoke 把 analyze 中读取 lessons 的路径参数化，smoke 时指向假 lessons。
- S2（v6 冻结被破坏，需披露）：analysis/mech_code_v6.py 在 v6 冻结后被改（:141 加入 'v7a'），`sha256sum -c FROZEN_v6_analysis.sha256` 现在
  对 mech_code_v6.py 报 FAILED。修复：二选一——把改动版另存为 analysis/mech_code_v7a.py 并恢复 v6 原文件；或在 PREREG_v6 §9 / PREREG_v7a §5
  写明“只在循环中加了 'v7a'，问题 Q/QT 未改”，并重新生成一个带日期的 v6 冻结文件。
- S3（KEY SECONDARY 的 context 集合要一致）：v6 现在只有 146/504 条结果，v7-A 与 v6 尾部同跑。如果 GPU 在 v6 跑完之前到期，dd 里的 v6 项
  只在部分 context 上算，v7 项在全部 context 上算，两者 context 集合不同（job 按 context 分组后打乱，部分完成 = 部分 context），D 就混入了
  context 差异。修复：分析时先打印 v6 的完成数；若 v6 < 504，D_S / D_X 只在两边都有数据的 context 上计算（或标注“v6 未完成，D 仅描述性”）。
  这不改变冻结规则本身，只是一个前置检查，建议写进 PREREG 的分析说明。

## NOTE
- N1（截断与去重的交互）：被截断的 run 中，若某文档第一次出现在被剪掉的中段，后面出现时只剩 “(document shown above)”，内容就彻底丢了
  （lessons_v7a.py:60 与 :66）。粗检查显示关键条款仍在，所以不影响本次；以后可改为先截断、再去重，或在截断后把丢失的首次出现恢复。
- N2（写作者抄评分答案）：grader view（verifier ahe_view）对 v6 与 v7-A 相同，所以对 D 是常量；但 SpecS7 是同 task，lesson 可能直接带
  评分器给出的正确值（如 J086 的 50）。PREREG §7 已写“P2 单独不支持 held-out 结论”，解读正确。
- N3（lesson 抽样方差不在 CI 里）：bootstrap 重抽 trial 和样本，不重抽 lesson；每个 (task, pool, half) 只有 1 条 lesson。D > 0 也可能来自
  “这一次写得好”。Haiku 机制编码（piece 是否出现）是把 D 归因到“证据恢复”的必要旁证，PREREG §7 已要求两者同时成立，合理。
- N4（标签措辞）：analyze_v7a.py:96 的标签写 “without K020 (clause retrieved in source runs)”，但 PREREG §2 说 K020 的源 run 也有 7/16 检索到
  条款；这里只是措辞，计算正确。建议改成 “without K020 (replayed contexts never retrieved the clause)”。
- N5（v7-A 同时改了两样东西）：输入变成全文的同时，输入也变长 4–6 倍（in_tokens 2–5 倍）。若 D ≤ 0，可能是“证据在但长上下文里没读到”，
  不能直接说“证据丢失不是瓶颈”；机制编码能区分这两种情况（§7 第 4 条已覆盖）。
- N6：lesson 词数 111–163，超过提示中的 120 词上限；v6 同样如此，两版可比，不影响结论。

VERDICT: GO（无 BLOCKING；S1、S2 是披露问题，S3 是分析前的检查，都可以在运行期间补上）

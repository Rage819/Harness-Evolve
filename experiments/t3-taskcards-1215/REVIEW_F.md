# REVIEW_F — memory_build_v3.py + check_memory.py(V5/code) + PREREG §E/§F（独立审查）

范围：只读。未运行 memory_build_v3 / check_memory，未调 API，未提交 Slurm，未打开测试任务、未 json.load tasks.json。
只读的确定性核对（$0）：split.json 的键、run/cards.json、t3-causal-1214/mech_*.json、tools.py、KB 文档的字符统计。

确定性事实：
- cards.json 共 65 个任务 = evolution 30 + diagnostic 35，与 test 无交集，所以兄弟任务只会来自 TRAIN|DIAG。
- 46 个 todo 任务里：about_tool 也在本任务 gold writes 中的有 37 个；兄弟任务数为 0 的 9 个，为 1 的 2 个（展示 0 个、留出 1 个），为 2 的 3 个，>=3 的 32 个。
- 46 个任务的 census 文本（decision/governing/runs/task_note）都不提其他 task id，所以写作者从这条路看不到留出兄弟。
- 写作者和 verifier 的输入 = 本任务的 census、情境、gold、文档、代码，加上**展示的**兄弟（sib[1:3]）。留出的 sib[0] 不进入任何提示词，也不进入 V5 语料（`[tid] + shown`）。兄弟顺序只由 `'1217|tid'` 决定，与结果无关，选法没有循环。
- 与 BLINDCHECK2 的 (源, 兄弟) 对比：v3 留出对里只有 027→028、048→049 与 BC2 相同（BC2 两对都是 YES）。BC2 的失败对 091→086 在 v3 里变成"展示"，不计入迁移。设计层面的信息泄漏很小。
- **工具代码截断**（memory_build_v3.py:20-22，n=2500，从 `def` 开始截，包括 docstring）：
  - file_credit_card_transaction_dispute_4829（41 次出现，最常用）6/6 个 Error 检查都在 2500 字符之后，file_debit_card_transaction_dispute_6281 是 9/9。
  - close_bank_account_7392 的"余额须为 $0 / 提前销户费窗口"检查在 2500 字符之后，而这正是改动(5) 引用的 J061 类约束。
  - order_debit_card 13/23、open_bank_account 4/8 被截掉。
  - 结论：照现在的实现，改动(5) 对主要场景基本不起作用。
- 工具代码里没有类似 id 的字面量，没有客户数据。只有产品/费用表，属于政策。
- KB 里有 177 个 ’、51 个 —、23 对 “”。Haiku 复制时常把它们改成 ASCII，现在的 norm 不处理这些字符。

## 1) 改动与 BLINDCHECK2 的对应
| 改动 | 对应 | 评价 |
|---|---|---|
| D.support + V5 | #1、#10（文档外的禁令/排除） | 对应正确，但 V5 只核对字符串是否真实存在，不核对它和子句的对应关系（见第 3 节） |
| 展示兄弟 + q4 | #4（把单个任务的特例泛化） | 对应。#4 的兄弟 049 本来就"不适用"，作用有限 |
| otherwise 须有支撑 | #8 | 对应 |
| ONE rule | #9 | 对应（没有确定性检查，靠盲检） |
| 代码进提示词 + code: 引用 | **不是 BLINDCHECK2 暴露的问题**（#11 task_061 在 v2 已可用）；来源是 replay | **多余改动**，违反"只针对 BLINDCHECK2"，而且会混淆归因 |

## SHOULD-FIX（花钱前，约 20–30 分钟）
S1. 改动(5) 与规则冲突（PREREG.md:101-105）。二选一：
  (a) 从 v3 移除代码提示和 code: 引用，留到单独一版。推荐 (a)。
  (b) 保留，但在 PREREG 里明确写成"BLINDCHECK2 之外的附加改动"，盲检分开报告 code 引用和 doc 引用两组的 usable。
  无论选哪个，V5 语料里的代码部分都要和写作者看到的内容一致。
S2. 如保留代码，修截断（memory_build_v3.py:20-22, 82-83）：
  - 先去掉 docstring，保留签名和函数体；
  - n 改成 6000，总长上限改成 12000；
  - 或者只保留常量表，以及 `if …: return "Error…"`/`raise` 所在的行和它们的条件行。
  - 改完后在 smoke 里打印 close_bank_account_7392 的代码块，确认含有 `remaining_balance != 0`。
S3. V5 漏洞：v3 条目缺 support 时直接算通过（check_memory.py:74-79 的 `else: v5=True`）。
  - 修法：`if m.get('id','').startswith('P3_') and 'support' not in D: v5=False`。
  - 在格式修复里（check_memory.py:48-50）加上：顶层的 `support` 移入 D。
S4. V5 太松（check_memory.py:77；corpus 在 :37-45）：
  - (a) 最短长度从 12 字符改成 >=5 个词，与提示词里的"5-30 words"一致。
  - (b) 新增 V5b：至少 1 条 support 来自文档或代码（不能只有 gold 行）。现在可以直接抄一条 correct-action 行，比如 `apply_for_credit_card {"card_type": "silver rewards card"}`，这样"硬编码本题结论"也能通过 V1–V5。
  - (c) 如果 D 含 otherwise/never/not/only/unless/except/exclude/refuse，至少要有 1 条文档或代码 support 含限制词（not/only/must/cannot/ineligible/except）。
  - (d) 报告"只靠 gold 行支撑"的条目数。
  - 兄弟的 gold 行进入语料可以保留，但只能用来支撑"动作"。
S5. norm 太严（check_memory.py:18）：只在 V5 里先把 ’‘“”–— 映射成 ASCII 再比较。V1 不改，这样 v2 回归仍是 33/46。
S6. V2 漏检兄弟数据（check_memory.py:61-65）：spec 只取源任务的 gold 参数值，而展示的兄弟情境是原文（含姓名、id）。修法：把 `siblings_shown` 的 gold 参数值也并入 raw。
S7. PV3 的 replace 没有 assert（memory_build_v3.py:41-44）。如果替换静默失败，就不会有 q4，ok() 永远不成立，每个任务都会白跑 2 次。修法：加上 `assert '{sibs}' in PV3 and 'q4' in PV3`。
S8. smoke 只覆盖 2 个假条目（smoke/fake_v3_checked.json）。补 4 个 $0 用例：
  - 支撑来自展示兄弟的 gold 行：应通过；
  - 支撑来自**留出**兄弟的 gold 行：应失败，用来证明留出兄弟不在语料里；
  - v3 条目缺 support：应失败；
  - code: 引用的工具不在 gold writes 里：V1 应失败。

## BLINDCHECK（写进盲检说明和 PREREG §F 判定）
B1. 选择偏差（PREREG.md:109-111）：v2 的样本池是 V1–V4 通过的条目，v3 的样本池还要再过 V5。usable 率上升可能只是过滤造成的。
  - 修法：判定"improved"需要同时满足 usable>=12/15，以及估计可用数 = valid×usable/15 > 22（v2 是 33×10/15）。
  - 报告 V5 的失败原因分布。
  - 样本池只看确定性检查、不看 verifier，这一点是对的。
B2. 迁移判断偏弱：BLINDCHECK2 的 10 个 transfer YES 里约 7 个是"scope 不适用→无害"。
  - 修法：盲检对留出兄弟加一个描述性子标签 applies（D 的条件在兄弟里成立 Y/N）。
  - 另报 transfer_ok 在 applies=Y 时的 k/n。判定不变。
B3. code: 引用的 E_ok 要对照 tools.py 里该函数的代码来判（BC2 说明只写了 doc）。在说明里加一句。另外记录 D 是否针对 census 决策点，防止"已关闭不能再关"这类平凡的代码条目抬高 usable。
B4. 功效提醒：真实 p=0.667（与 v2 相同）时，P(>=12/15)=0.21；p=0.8 时为 0.65。"improved"有约 1/5 的假阳性，结论措辞应保守，并附区间。
B5. 盲检员只看留出兄弟和源任务（都在 TRAIN|DIAG 内）。不告诉它 verifier 结果，也不告诉它哪些兄弟展示过、哪些被替换过。

## 成本
v3 的提示词比 v2 多出约 9k 字符代码和最多 2 个兄弟（各约 2k 字符）。最坏情况 46×2×(写作者+verifier) ≈ $1.5–1.7，可能被 cap 截掉末尾少数任务。按 seed 1215 打乱后截断不是系统性的，但要报告实际建成的条目数。去掉 docstring 可以抵消 S2 增加的长度。

## 结论：NO-GO（修完 S1–S4、S7 即可 GO；S5、S6、S8 与 B1–B5 也建议在运行前写入）
理由：
- 改动(5) 不是 BLINDCHECK2 暴露的问题，而且因为截断，实际上没有生效。
- V5 有"缺 support 就通过"的漏洞，最短长度也太宽松，挡不住抄 gold 行的硬编码。
- 留出兄弟的隔离本身是干净的，迁移判断可以成立。

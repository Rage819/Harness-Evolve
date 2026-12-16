# REVIEW_G：v4 抽取式记忆条目（PREREG §G）运行前独立审查（12-15）

范围：PREREG.md §F/§G、memory_build_v4.py（及其复用的 v2/v3）、analysis/check_memory.py（V6）、run/BLINDCHECK3.md、run/BLINDCHECK2_RECAL.md。
没有运行流水线，没有调用 API，没有提交 Slurm。只读了 split.json 里 evolution/diagnostic 的任务 id，确认 cards.json 的 65 个任务全部属于这两组，没有打开测试任务。
用 $0 的只读脚本复刻了 `sentences/code_sentences/candidates` 的逻辑，统计 46 个 todo 任务的候选句数量（下文的数字都来自这次统计）。

## 一句话结论
抽取式设计只能根除两类错误：E 超出 quote，以及 D 里出现无出处的禁令或 else 分支。"特例泛化"和"多条规则合并"在结构上仍然能出现。"禁令"还可能转移到自由文本的 scope/trigger 里。另外，候选句上限 240 在 27/46 个任务里会把整篇必需文档截掉，其中包括决定性的文档。

## BLOCKING

**B1. 候选句截断丢掉关键文档**（memory_build_v4.py:43-52，cap 在 :52，顺序在 :46）
- 46 个任务中有 27 个超过 240 句，最多 660 句（task_071）。被整篇截掉的文档里有决定性文档，例如：
  - task_088 丢了 general_042（转人工 reason 表），而金标里有转人工；
  - task_056 丢了 silver_plus_saver_002/003/006；
  - task_071 丢了 sky_blue_010、lime_green_001/007、hunter_green_*（促销排序和合格账户）；
  - task_101 丢了 12 篇产品文档（选推荐账户要用到）。
- 有 10/46 个任务的 `cit` 为空（v2 沿用下来的后缀匹配没有命中）。这些任务里代码行排在所有文档前面，最多 97 行，task_080 就是这样，代码行会把文档挤出上限。
- 修法（$0）：
  - (a) 删掉表格分隔行（`^\|?[\s\-:|]+\|?$`，语料中有 116 行）；
  - (b) 每个工具最多保留约 15 行代码，只留 `Error`/raise 行和它直接所属的 if 行；代码段放在所有文档之后，或与 cited 文档并列；
  - (c) 未 cited 的必需文档按与 decision+whys+governing 的词重叠度排序，不要按原始顺序；
  - (d) 把 cap 提到能装下全部候选（约 450–660 句，估算约 $0.8–1.0；如果需要，把 cap 改回 $1.5，与 v2/v3 一致）；
  - (e) 运行前打印每个任务的截断数，以及 governing/decision 点名的文档是否在候选里，写进 smoke 输出。

**B2. 动作槽没有对照本题金标，会把错值当成合法**（:95-99）
- `value` 只要求出现在所选句里。所选句经常同时列出多个产品，例如"Sky Blue, Lime Green, Hunter Green"，这时选错产品也能通过。这正是 v1 的"D 在本题就错"。
- `before` 不检查与金标的先后顺序，也不检查 `before != tool`。
- `field` 不检查是不是该工具的参数名。
- 修法：在 `assemble` 里读源任务的金标动作原始参数：
  - 要求存在一次对 `tool` 的调用，并且 `args[field]` 经 norm 后等于 value；
  - `before` 在金标中必须排在 tool 之后，且不能等于 tool；
  - 不满足的记入 `_struct_problems`。

**B3. 解析健壮性会把可用条目误判为结构失败**（:91, :95-97）
- `rule_ids` 写成字符串（如 `"12"`）会被 `isinstance(i,int)` 全部丢掉。
- `before`/`field`/`tool` 写成字符串 `"null"`/`"None"` 时：`before` 会被当成工具名，判为"不是正确写工具"。
- 修法：
  - ids 用 `int(str(i))` 转换后去重；
  - 把 `'null','none',''` 统一归一成 None 之后再做检查；
  - `V2.parse` 返回非 dict 时按 unparsed 处理（现在 `e.get` 会抛异常，导致该任务丢失、最后的汇总不打印）。

## SHOULD-FIX

S1. **特例泛化没有被结构消除**（:99、:103）
- D 的形式是"Rule: <句子>. Action: open … account_class = Silver Plus Saver"，动作是无条件的。value 来自规则句，但"这个 tool 加这个 value"的组合本身就是本题的结论。BC3 #2、#8、#10 那种"写死某产品"的错误会原样出现。
- 修法：
  - 加一个确定性标记：如果展示的兄弟对同一 tool+field 的金标值不同，就标 `value_varies`，并单独报告；
  - 预注册里写明这一类是预期的残留失败，盲检时单列计数。

S2. **错误可能转移到自由文本**
- `scope.not_when`、`trigger.cue` 仍由模型自由写，可以带入无出处的排除条件或本题细节（BC3 #6 的 cue 带了"搭配信用卡"）。
- 修法：盲检说明里写明 scope 照旧计入 D_ok，与 BC3 一致；另外报告"禁令或排除出现在 scope 里"的条数。

S3. **合并仍然可能**（:91 允许跨文档最多 3 句）
- v2 recal 的 #10、#15 都是跨文档合并。
- 修法：要求所选句来自同一 src（代码句可以与它直接说明的那条文档句配对），或者 id 相距不超过 10；同时报告跨 src 选择的比例。

S4. **代码候选句没有上下文**（:36-42）
- 单独一行 `if get_account_age_days(acc) >= 14:` 看不出它属于 savings 分支；`if balance < required_fee:` 和它的 Error 行也被拆成了两条。
- 修法：给模型展示时加上缩进路径前缀（外层 if → 本行 → 对应 Error），存储和 V1 校验仍然用单行原文。

S5. **表格行**
- 表格行原样保留，可以用（reason code 在行里），但丢了表头。
- 修法：展示时在行前加 `[表头: Reason Code | When to Use]`，存储仍是原文；超过 320 字符的片段现在直接丢弃（9 处），改成按逗号或分号再切。

S6. **3/46 个任务必然判为结构失败**
- task_008、014、046 的 `gold.writes` 为空。转人工和"不写"都不在 writes 里，而 v2 recal 中 008 是可用的。这会系统性地压低 v4 的 valid 数，并排除"转人工 / 停手"这一类决策。
- 修法：tool 的可选集合改成金标动作名（含 transfer_to_human_agents、give_discoverable_user_tool）再加一个 `NO_WRITE`；或者在预注册里写明这 3 个任务不进入分母。

S7. **动作执行者**
- apply_for_credit_card、submit_transaction、deposit_check、submit_cash_back_dispute 是客户自己调用的工具（BC3 #10 已经指出）。
- 修法：assemble 时从金标的 requestor 标成 "Action (customer calls): …"。

S8. **value 匹配过松**（:98）
- 子串匹配会让 "no" 命中 "not"，"yes" 命中 "yesterday"。改成按词边界匹配。

S9. **盲检可比性**（PREREG §G 末段）
- 同一批 v2 条目换一个检查员，结果从 10/15 变成 8/15，检查员漂移约为 2。建议新检查员在同一会话里给 15 条 v4 和 v2 recal 的同 15 条打分，两组打乱顺序、隐去版本号。判定改为同一检查员下的 v4 对 v2（阈值不变），再加报 v4 对 v2 recal 的原 8/15。
- 说明文字必须与 BC3 逐字相同，并补一句："D 只要求决策点那一步与金标一致"。

S10. **杂项**
- check_memory.py:35/86 没有统计和打印 V6 计数，请补上，并报告 `_struct_problems` 的分布。
- v4 的 smoke 输出没有落盘（smoke/ 下只有 v3 的输出），请保存到 smoke/v4_smoke.txt；按 B2/B3 的修改补上假用例（值错、顺序反、字符串 id、"null"）。
- 改完重新计算 FROZEN 哈希。

## 判定规则与阈值
- 与 v2 recal（8/15、valid 33）用的是同一套说明，方向可比。但"无出处禁令"和"E 超出 quote"在 v4 里结构上不会出现，所以 usable 的提升有一部分是格式的机械结果，不全是规则质量变好。报告时需要按失败类型分开写。
- 有效数 × usable/15 > 17.6 这个条件，因为 V1 基本自动通过，很容易满足，实际上几乎不起约束作用。可以接受，但需要注明。
- ≥12/15 的门槛（真实率为 8/15 时 P≈.06）合理；≤8 判为未改进，也合理。

## GO / NO-GO
**NO-GO**：修完 B1–B3 即可 GO，三项都是 $0 的代码修改加重跑 smoke。S1–S3、S6、S9 建议在运行前写入 PREREG §G。

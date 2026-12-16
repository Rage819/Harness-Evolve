# REVIEW_E — memory_build_v2.py + PREREG §E（独立审查，未运行脚本、未调 API、未读 run/mem_* / sim_opt / similarity / tasks.json / 测试任务）

确定性核对（$0，只读 evolution/diagnostic 任务文件与 t3-causal-1214/mech_runs.json）：
- 46 个 todo 任务全在 evolution∪diagnostic 内。
- 这些任务的 gold actions 里有 130 个 `call_discoverable_agent_tool(get_*)` 读操作、183 个 unlock、14 个 give。
- USER_TOOLS 的解析是对的：KnowledgeUserTools 是文件里最后一个 class，与用 `first is not None` 定义"agent 真的调用过"的结果 0 处不同。
- 24/46 个任务的 agent_tools 为空。
- 489 份 required docs 中有 145 份（30%）超过 2000 字符，会被截断。
- 写作者单次输入约 5–6k tokens，最坏情况 184 次调用 ≈ $1.1–1.5，贴近 cap。

## BLOCKING

1. **过拟合，评估也被这个设计自动满足（Goodhart）。** 位置：memory_build_v2.py:36-37、:47、:65-66。
   - 写作者看到带全部参数的完整正确答案，还被要求"在本题里照 D 做就得到完全一样的动作"；验证器 q1 用的是同一个标准。
   - 结果 D 会把本题答案写死（例如"开 Sky Blue"）。盲检的 D_ok 是同一个标准，所以 D_ok 上升几乎是必然的，并不说明条目能迁移到别的任务。
   - 修法：
     - (a) gold 参数里的 id、姓名、日期、金额用正则替换成 `<id>`/`<amount>`，只保留类别型参数（account_class、reason、card_type 等）。
     - (b) PW 的 D 字段强制写成 "IF <对话或工具结果里可观察到的政策条件> THEN <动作>; OTHERWISE <默认>"。不允许脱离条件、直接点名本题的产品或结果。
     - (c) PV 增加 q3："D 是否在没有给出选择条件的情况下写死了本题的结果？"，q3=YES 视为不通过。
     - (d) PREREG §E 盲检增加 transfer_ok：对每条抽中的条目，用种子 1216 从 evolution∪diag 中抽 1 个 about_tool 相同的兄弟任务，要求照 D 做不会产生错误动作，或者 scope.not_when 能把这个兄弟任务排除。usable 必须同时满足 4 项。

2. **gold 里混入了读操作。** 位置：memory_build_v2.py:22。
   - 过滤 `startswith('get_')` 对包装过的 `call_discoverable_agent_tool(get_*)` 不起作用（这种有 130 个）；unlock 已经过滤掉了，但 give 没有过滤。
   - 后果：q1 要求"完全一样的动作"会把读操作也算进去，验证器会误拒，写作者也被推着去写逐步脚本。另外 400 字符截断会切掉写操作内部的参数。
   - 修法：先解包，`n = a['arguments']['agent_tool_name']`，内层参数用 `json.loads(a['arguments']['arguments'])`；再按内层名过滤 get_*。

3. **分母被验证器筛选抬高。** 位置：PREREG §E（"sampled among entries passing … AND the verifier"）。
   - v1 的 7/15 是在全部条目上抽样，v2 只在验证器通过的条目上抽，两者不可比。
   - 修法：在通过确定性检查的全部条目上抽 15 条，盲检时看不到验证器结果；同时报告"可用条目数 ≈ 通过率 × usable"。
   - 另外，docstring 第 4 行写"else the entry is dropped"，PREREG 写"kept but flagged"，两处要统一。

## SHOULD-FIX

- **:95-103 重试逻辑。**
  - 每轮开头没有重置 `ver`：第 2 次解析失败时，第 1 次的 ver 会挂到空条目上。
  - 第 2 次的结果无条件覆盖第 1 次。
  - 修法：每轮开头 `ver=None`；保存两次尝试，优先保留验证器通过的那一次，否则保留最后一个有效版本；`attempts` 记录实际次数。
- **:82-83 异常被静默吞掉。** 8 个线程并发可能触发 429。修法：退避重试 3 次，并把 `_error` 写进条目。
- **:78 cap 打满时的偏差。** todo 是排序后的，cap 打满时结尾的任务会系统性缺失。修法：用种子打乱顺序，并打印空条目数。
- **:91 agent_tools 里有假工具名。** `give:refresh_cache` 出现在 2 个任务的 agent_tools 中，它不是真实工具名。修法：把 `give:` 开头的名字映射为 `give_discoverable_user_tool`，或者直接剔除。
- **:90 文档截断。** 30% 的文档被截到 2000 字符。被引用的文档应给全文（≤6000），未被引用的再截断。另外验证器用的是 [:4000]，与写作者看到的范围不一致。
- **:67 q2 的标准与 PREREG 不一致。** PREREG 说 E 只能复述 quote，q2 却对照整篇文档检查。修法：q2 改为"只说 QUOTE 所说的内容"，并加确定性检查 `quote in doc`。
- **:24 scenario 泄漏用户私有信息。** scenario 是用户模拟器的私有脚本，包含"客户不知道 X"之类 agent 看不到的信息。修法：在 PW 中加一句 "cue/D 只能依据客户说出的话或工具返回的内容"。
- **验证器与写作者是同一个模型。** 它只能当过滤器用，PREREG 已经写明它的通过率不算证据。盲检员必须是另一个模型/agent，并且看不到 verifier 字段。
- **trigger_ok（reply 类型）太容易通过。** 改成 type=reply 几乎必然判 YES。修法：要求 cue 在决策之前就能观察到，并且在第 1 条中抽到的兄弟任务（D 不适用的情形）上不会触发。

## 结论：NO-GO
3 条 BLOCKING 都只需改几行代码和 PREREG §E（约 15 分钟），且都必须在花钱之前完成。修完后即可 GO，成本预计 $0.8–1.5。

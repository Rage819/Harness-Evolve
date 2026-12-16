# 独立评审 1：t3-present-1214 预注册（v1 草稿，2026-12-14）

评审方：独立 agent。没有跑实验，没有调用付费 API，没有提交作业，没有改 PREREG.md 和 `scripts/tau3/`。

读了什么：
- 本稿 PREREG.md 和三个脚本；前一版 t3-commit-1214 的 PREREG 和 REVIEW_1；内部讨论记录（未上传）。
- 运行时代码：`scripts/tau3/{bridge,nexau_worker,tau3_rpc,run_eval}.py`；NexAU 的 `agent.py`（`_run_async_inner` / `_run_inner`）、`history_list.py`、`execution/executor.py`（主循环、`_execute_tool_call_safe`）、`tool_executor.py`；Qwen3.8-27B 的 `chat_template.jinja`。
- h0 工作区：`experiments/tau3-ladder/run/ws/v47de9a54f791`；v9 的 `runs/t3_v9/ws/vb55acce5efcb`（round_00）和中间件 `v6_plugin_t3.py`。
- 规章 doc 005 / 023 / 029；`mech_debit.py`；live `db.json` 里相关用户的账户。
- 已有运行：只读 TRAIN ∪ diagnostic_tasks.txt。诊断池目录只按目录名列过，里面只有 35 道诊断题。

临时脚本都在会话 scratchpad 里（common.py / dump.py / golds.py / sc.py / pw.py / pw2.py）。它们复用 failure_census.py 的 `T`（这个变量在加载 tasks.json 时就按白名单过滤了），没有打开测试题的任何内容。

---

## 结论：**GO-with-fixes**

先用大白话说：
- 这一版把"拦截点"挪到了正确的位置：agent 第一次向客户报运费的那条消息。我逐条看了 090 的 12 条已有运行，**4 条做错的运行，错报的价格（"Expedited $15" 或"只有 Standard 免费"）都出现在触发正则命中的那条消息里**。也就是说，触发点正好落在出错的地方。
- 重写协议在 NexAU 和 tau2 两边**都能实现**，没有发现做不到的地方。
- 但有几处必须先改，否则跑出来的结果可能解读不了。最关键的是下面 4 条：
  1. 没写明用哪个 harness 跑；
  2. 草稿已经从 agent 历史里删掉了，注入的文字却还在说"你的草稿"，B 臂还叫它"对照草稿重新检查"；
  3. 按现在的 B 臂，主对比 F − B 能判出来的概率不到 70%；
  4. M1 判定代码还没写，评审时没法检查。

  这几处改起来都很快，大约 30–45 分钟的手上工作。

---

## 已核实无误

**基线数字与数据一致。** 重跑 `baseline.py`，与 §1 的表逐格相同：
- 090：h0 1/2，演化版 7/10
- 077：0/2，0/10
- 079：6/8；080：8/8；081：h0 2/2（演化版 10/10）；086：6/8
- 091：0/8；092：1/8；088：h0 0/2，演化版 2/10

**触发检查一致。** 重跑 `trigger_check.py`：
- 090：触发 12/12，其中 11/12 早于首次下单。剩下 1 条（round_01 dc43ce66）是 agent 没报价就直接下了对的单，之后才在总结里提到 expedited。
- 其他补卡题：086 和 092 各 7/8，077 / 079 / 080 / 081 / 091 全部触发。
- 每次触发时 user_id 都已知。

**触发点就是出错点。**
- 4 条选错的运行，错报都在触发消息里：h0 cbd4e22b、r01 7506f27a、r03 643c27dc、r05 cad4b04f。
- 7 条报价正确的运行，O 全对。
- 观察上，"报价 → 客户选择 → 写入"这一段几乎是确定的：**错报 4/4 都错，正确报价 7/7 都对**。

**F 不读标准答案。**
- tier 表（`DELIV` / `DESIGN`）是从 doc 029 手写的；level → tier 用 `TIER_OF` 从 documents/ 解析；level 从 live DB 读。
- 9 道补卡题相关用户名下的所有支票账户都能映射到唯一的 tier。我用 live `db.json` 加任务的 `initial_state` 查过，accounts 里有 `class == "checking"` 字段，F 的选账户规则可以实现。
- 090 的 F 应该有三行：Evergreen → PREMIUM，Blue 和 Green → MID。

**通道选择的理由成立。**
- 对话模板对中途出现的 system 消息会直接 `raise_exception('System message must be at the beginning.')`。
- worker 的 continue 通道走 `agent.run(message=str)`，会被包装成 `Message.user`，等于让"客户"说话。
- 所以只剩 tool 角色可用。

**重写协议可以实现**（问题 1 的逐项回答）：
- **删掉草稿：可行。**
  - NexAU 的 `HistoryList` 是 list 的子类，可以 `agent.history.replace_all(list(agent.history)[:-1])`，也可以直接 pop。
  - 下一次 `agent.run` 时，`_run_async_inner` 只要发现 history 非空，就会以本地列表为准，用 `update_baseline=True` 重置；只有 history 为空时才从存储里重新加载。所以存储里残留的草稿不会被读回来。
  - 普通文本结束时，executor 把 `model_response.to_ump_message()` 追加到 messages 末尾，然后才 break。所以在 h0 上，"最后一条是不带工具调用的 assistant 消息"这个断言通常成立。
  - 例外是 MAX_ITERATIONS：那时最后一条可能是 tool 消息。断言失败时要有回落（不重写，记 `rewrite_error`），并单独计数。
- **`agent.run(message=[assistant 工具调用, tool 结果])`：可行。**
  - `_run_async_inner` 对 list 型 message 直接 `history.extend(message)`。
  - 需要先用 `messages_from_legacy_openai_chat` 转换。worker 的 faithful-branch 已经这样用过，见 nexau_worker.py 第 132–137 行。
- **合成的工具名不在工具表里：不会报错。**
  - 历史里那次调用已经"执行完"，executor 不会再执行它。
  - vLLM 不会按工具表检查历史里的调用；模板只渲染 `<tool_call><function=internal_policy_check>`。
  - 唯一的要求：arguments 必须是 JSON 对象（比如 `"{}"`），因为模板对它用 `|items`。
  - 如果 agent 之后自己去调用 `internal_policy_check`：`tool_executor.execute_tool` 会抛 `ValueError("Tool ... not found")`，被 `_execute_tool_call_safe` 接住，变成一条错误工具结果。episode 不会崩，这次调用也不会走到 tau2。建议记录这种情况出现的次数。
- **tau2 侧和 worker 侧历史一致：可行，条件见 #5。**
  - tau2 从头到尾没见过草稿。
  - `run_eval.match_traces` 要求 bridge 的 actions 是 tau2 actions 的后缀，所以 bridge 必须同时从 `history` 和 `actions` 中删掉草稿，并把 `cursor` 重置为 `len(history)`。
- **重写后 agent 先调工具再回复：协议正确。**
  - worker 在 rewrite 的 `agent.run` 里调用工具时，走 `tau3_rpc.invoke`。bridge 收到 invoke，设 `pending='invoke'`，返回 ToolCall 给 tau2。tau2 下一次调用 `generate_next_message` 时，bridge 发出 feedback。这和普通的一轮完全相同。
  - 最终的 final 才发给客户。
  - 要做的只是 worker 主循环在 `follow = channel.receive()` 之后多处理一种 `kind == "rewrite"`，bridge 在 `generate_next_message` 里多一次 send / receive。

---

## 必须修改（跑之前）

### 1. 没有写明用哪个 harness，基线和可判性都取决于它

- §1 同时列了"h0 1/2"和"演化版 7/10"，§5 用 0.5 和 0.7 两个基线做模拟，但全文没有说这次实验跑哪个工作区。
- "演化版 7/10"来自 v9 round_01–05。每轮、甚至每道题的工作区都不同，而且都带着有规则的 `V6T3PluginMiddleware`。这个中间件会在 `after_model` 里否决写操作，并插入 user 角色的提示（`msgs[:-1] + [note]`）。它会和重写协议互相干扰，也会让"草稿是最后一条消息"的断言变得不可靠。
- **修改：**
  - 写死用 h0，例如 `runs/t3_v9/ws/vb55acce5efcb`（规则为空，中间件不起作用），或者 tau3-ladder 的 `v47de9a54f791`。冻结前给出工作区的哈希。
  - 明确说明：h0 在 090 上的基线只有 2 条运行。这次实验的 A0 臂（k = 24）本身就是基线，§5 应以 A0 臂为准。

### 2. 草稿已经删了，注入文字却还在说"你的草稿"；B 臂不是"只重写"

- 按 §2，worker 在注入之前已经把草稿从 NexAU 历史里删掉了，所以 agent 看不到草稿。可是：
  - 统一开头写的是"Your draft reply was not sent"；
  - B 的正文是"re-check your draft against the bank's policies"。

  agent 没法检查一份它看不见的草稿。实际发生的是：带着一句提示，从头重新生成一条回复。
- B 的正文其实是一句**泛泛的"对照规章再查一遍"**。在 090 里，agent 只要多搜一次 KB（例如 "evergreen account tier … replacement"）就能拿到 doc 029。h0 的 07507449 和演化版的多条运行都是这样拿到的。所以 B 本身就可能把报价改对。
  - 结果是 F − B 被压小，主判据更可能落在"不确定"（见 #3）。
  - 而且 B 名不副实：它不是"只重写"，而是"重写 + 泛泛提醒"。
- **修改（二选一，事先写定）：**
  - (a) **推荐。** 保持删除草稿。统一开头改成"[Internal bank system note — not visible to the customer.] Your previous reply was held back; write the reply you will send to the customer now." B 的正文只用中性的填充文字补齐长度，不提政策和检查。
    - 如果还想测"泛泛提醒"，单独加一个 G 臂（090，k = 24，约 +$0.3），不要和 B 混在一起。
  - (b) 把草稿原文放进三个臂的工具结果里（"Your draft (not sent): …"），让 agent 真的去改草稿。
    - 这样才是名副其实的"草稿重写"，也能测"事实能否推翻 agent 自己写下的错报"。
    - 代价：锚定效应更强，F 的效果可能变小。
- 无论选哪种，B 的填充文字和"补到 F 正文长度中位数"中的中位数（用 090 的 F，还是 8 道题的 F）都要冻结，并打印到附录里。

### 3. 可判性：现行主对比大概率判不出；可以用"草稿"这个处理前变量把力度提上来

我用自己写的代码重新模拟了 §5 的判据（k = 24，bootstrap 1000 次，每格 600 次）：

| B 臂基线 | d = 0："无用" / 误判"有用" | d = +0.15 | d = +0.25 | d = +0.35 |
|---|---|---|---|---|
| 0.5 | 18% / 4% | 26% | 53% | 82% |
| 0.6 | 20% / 4% | 28% | 59% | 93% |
| 0.7 | 21% / 4% | 28% | 70% | 88% |
| 0.8 | 24% / 6% | 36% | 54% | 54%（受上限约束） |

- 与 power.py 的数字一致（±4pp）。
- 问题出在效应可能有多大：
  - 090 的已有运行中错报约占 1/3（4/12）。所以即使 F 把错报全部纠正，F − A0 的上限也只有约 +33pp。
  - 如果 B 自己能纠正一部分（见 #2），F − B 大约在 +15 到 +25pp。按上表，判"有用"的概率是 28–59%，**低于"可判性优先"要求的 70%**。
- **更好的做法：** B / D / F 三个臂都会在干预之前**先生成草稿**。草稿和干预无关（触发之前各臂完全相同），是一个合法的**处理前协变量**。A0 臂的草稿就是它发出的消息。
  - 草稿报价正确的运行，F 和 B 都没有提升空间，只会增加噪声；
  - 草稿错报的运行，才是因果效应所在。

  我模拟了"只在草稿错报的那一层比较 F 与 B"的效果。设：草稿错报率为 q；草稿正确的运行 O = 0.95；B 臂纠正率 0.1–0.3，F 臂纠正率 0.5–0.8；判据为"差值 ≥ +30pp 且 90% 下限 > 0"。

  | q | B 纠正率 / F 纠正率 | 现行意向治疗判"有用" | 分层判"有用" |
  |---|---|---|---|
  | 0.35 | 0.1 / 0.8 | 67% | **94%** |
  | 0.35 | 0.3 / 0.8 | 42% | **71%** |
  | 0.25 | 0.1 / 0.8 | 43% | **83%** |
  | 0.35 | 0.1 / 0.5 | 26% | 58% |

  零效应时，分层判据的误判率是 6–8%。如果想降到 5% 以下，下限改用 95% 区间。

- **修改：**
  - 主判据改为"草稿错报层内 F − B 的 O"。现在的意向治疗 F − B 作为共同主判据或第一次要判据。分层的门槛和区间在预注册里重新模拟后写定。
  - 另报"草稿正确层内 F − B"，作为 090 内部的伤害检查：F 会不会把本来对的报价改错，或者把客户推向 PREMIUM 卡面。
  - 前提：草稿的 M1 判定必须先冻结，并经过人工核对（见 #4）。

### 4. M1 判定代码还不存在；定义需要收窄

- §4 说"M1 的判定代码先在 090 已有的 12 条运行上人工核对，评审时一并检查"，但目录里只有 trigger_check / baseline / power 三个脚本，**没有 M1 代码**，本评审无法检查。
- 定义上的问题：
  - **只对 090 计算 M1。** 079 / 080 / 081 / 092 的消息里同时出现多个不同 tier 的账户，用正则把价格绑定到账户很难做准。
  - **"未报价"要细分。**
    - 7506f27a 的错报写成"Standard is the only free option"。这句话里没有 expedited 的价格，但语义上是错报。规则要覆盖"only free / Standard (free) … Expedited ($15)"这几种写法。
    - B / D / F 重写后的那条消息，可能先问别的事，之后才报价。建议 M1 改为"客户第一次说出选择之前，agent 最后一条提到 gold 运送选项的消息"，触发消息本身单独报告。
  - **规则冻结之前**，要在 090 的 12 条运行上人工核对。我核对的结果：错报 4 条（cbd4e22b / 7506f27a / 643c27dc / cad4b04f），正确 7 条，下单前没报价 1 条（dc43ce66）。把逐条标签和代码一起冻结。

### 5. 运行时的工程细节（冒烟测试要覆盖）

- **复制到 `rt/` 后，trace_converter 会找不到。**
  - `nexau_worker.py` 第 18 行是 `ROOT = HERE.parents[1]`。放在 `experiments/t3-present-1214/rt/` 下时，ROOT 变成 `experiments/`，`from trace_converter import …` 会失败（文件在 HE 根目录）。
  - 后果：stop 时 flush 抛异常，worker 异常退出，NexAU 轨迹缺失。tau2 的结果不受影响，但分析草稿要用的轨迹没了。
  - **修改：** 在 rt/ 里把 ROOT 写成 HE 的绝对路径；冒烟测试断言每个 trial 都有 `nexau_in_memory_tracer.cleaned.json`。
- **bridge 删除草稿的写法：**
  - `history.pop()`、`actions.pop()`、`cursor = len(history)`；
  - 草稿另存到 `bridge_meta["rewrites"]`（草稿文本、触发位置、arm、注入文本、user_id、f_error）；
  - A0 臂也记录"本会触发"的草稿。
- **按运行交错 arm。** 现在的 `TAU3_ARG_REPLACE` 是整个作业一份配置。要在一个作业里交错，arm 必须在每个 episode 内决定。
  - 建议：预先生成一张平衡的分配表（090 正好每臂 24 条），键为 `task_id + tau2 trial seed`（bridge 已经有 `set_seed`）；冻结并给出 sha256。
  - 不要用抛硬币，否则各臂样本量不平衡。
- **不要加载 gold。** `self.task_dict` 只在 `_arg_replace_cfg()` 非空时才会读入任务（含 gold）。新模式建议用单独的环境变量（例如 `TAU3_PRESENT`），让 `task_dict` 保持 None，并在代码审查中确认 F 和 D 只用到 `self.toolkit.db` 和 documents/。
- **`mech_debit.py` 的 `__main__` 块会把整个 tasks.json 读进内存**（`T = {t['id']: t for t in json.load(...)}`，之后才过滤）。这不符合"加载时就过滤"的规则。rt/ 只 import 它的 `TIER_OF` / `DELIV` / `DESIGN` 就够了，不要运行或复用那个 `__main__` 块。
- **冒烟测试补充断言：**
  - 090 的 F 文本有 3 行：Evergreen 为 PREMIUM，Blue 和 Green 为 MID；MID 行写明"RUSH 不可用"，ENTRY 行写明"只有 STANDARD + 48 小时等待期"。
  - 合成调用的 arguments 是 JSON 对象。
  - 重写后发出的消息不提"draft / internal note / system"。在正式运行中把这个当作次要指标计数。
  - agent 重复调用 `internal_policy_check` 的次数。
  - 断言"草稿是最后一条"失败时的回落计数。

---

## 应该修改（不阻断）

6. **解读表缺少一种情形：** "B − A0 大，F − B 小"。
   - 这说明"在报价时刻停一下"本身就能纠正，比如 agent 会自己去搜到 doc 029。这对阶段 2 很重要：可能只需要学"何时触发"，不需要学"递什么"。
   - 按现在的表，这种情形会被读成"F 不确定"，这是误读。
   - 如果采用 #2(a)，B 是纯重写，这种情形就由 G 臂（如果加了的话）来回答。
7. **D 臂"不做账户到等级的计算"说得过了。** D 选哪几节规章，本身就是代码按 level → tier 算出来的。所以 F − D 只剩"结构化表达 + 把每个账户和费用显式绑定"，不包括"选 tier"。§4 和 §8 的措辞要改。
8. **091 的指标要相对于机制来定义。** 091 的 O 在各臂都必然是 0，没有信息量。建议报告"订单中 EXPEDITED 或 PREMIUM（按规章正确）所占的比例"，用来做方向性检查。
   - 另外，091 第二个 gold 账户 Light Blue 是 ENTRY，gold 在关卡之后立即补卡，与 F 中"48 小时等待期"直接冲突。F 在 091 上大概率会让 agent 拒绝给这个账户补卡。这正好属于"冲突组"，写进预测即可。
9. **伤害组：**
   - 080 和 081 是同一个用户、同一份 gold，场景文本几乎相同，实际只有 4 个独立场景。
   - 合并的 bootstrap 应按题分层。
   - 写明检测力：每臂 30 条运行、基线约 0.85 时，真实伤害约 −15pp 只有约一半概率判出，约 −25pp 时约 90%。
   - 086（"best free options for my tier"，基线 6/8）和 079 都有提升空间，所以这组实际上是"伤害 + 推广"组，F − A0 为正也正常。
10. **090 的卡面风险。** F 会写"PREMIUM $0"，gold 是 CLASSIC。已有 3 条运行中 agent 说过 Premium 免费，模拟客户 3/3 仍选 Classic，风险低，但 F 臂会更频繁地提到它。W（只看运送）已经单列，建议再单列卡面字段。
11. **§7 和 §0 仍有一处混用了演化版数据。** "有 doc 029 的运行基本都对"是跨轮次的观察，前一版评审已经指出过。另外，§2 表里"其他补卡题：绝大多数"建议换成具体数字（086 7/8，092 7/8，088 2/12）。
12. **"超过 $3 即停"如何执行没有写。** tau2 是整个作业一起跑的，需要一个按 `user_cost` 累计的看门进程，或者把作业拆成两批。

---

## 已有证据能否回答（先推断再实验）

| 问题 | 已有证据 | 推断 |
|---|---|---|
| 报价对了，客户会跟着选吗？写入会对吗？ | 090 的 12 条运行：错报 4/4 都错，正确报价 7/7 都对 | 是。这一段观察上几乎确定，**不必再证** |
| 报价时递事实，agent 会改报价吗？（F 对比草稿） | 没有干预证据。写入时刻的提示约为 0（T1 / probe3 / DQ2-2），但那是在客户已经选完之后；AppWorld 分叉检验中具体内容 +60pp | 先验上大概率会改（约 70–90%）。这是**唯一主要的未知数**，也是这次实验真正测的东西 |
| B（纯重写或泛泛提醒）有用吗？ | 090 中 agent 一搜就能拿到 doc 029 | **不确定**。这正是要把 B 做干净的原因 |
| D ≈ F？ | D 自带 tier 映射原文 | 大概率 D ≈ F，但没有直接证据 |

结论：实验并不多余，花费也低（约 $2.2，2–3 GPU 小时）。不过，第一行的推断应当写进预注册，作为"事先推断"；§8 的"第一条 agent 侧因果边被证实"应准确表述为"**递送事实 → 报价**这一环被干预证实"，后面"报价 → 选择 → 写入"那一段本来就有观察证据。

---

## 题目分组

- **090 作为唯一的核心题：** 合理。这是唯一一道错误源于报价、而且触发点能命中的训练题。
- **伤害 / 推广组 079、080、081、086、092：** 合理。它们覆盖了 PREMIUM（付费 RUSH / 免费 EXPEDITED）、MID（EXPEDITED $15 / STANDARD）、ENTRY（不补卡）以及多账户的绑定，正好检查 F 会不会把 MID 推向"免费加急"。问题只有 080 / 081 重复（#9）。
- **077 作为歧义组只报告：** 合理。如果想省钱，可以只写推断、不跑（前一版评审的推断：F ≈ A0），能省 12 条运行。
- **091 作为冲突组只报告：** 合理，但指标要改（#8）。
- **088 排除：** 合理。它只有 2/12 触发，h0 下单 0/2。

---

## 修改清单（按优先级）

1. 写明 harness：h0 + 哈希；§5 以 A0 臂为基线。
2. 注入文字不再提"draft"（或者把草稿原文放进工具结果）；B 改成纯重写加中性填充；需要的话另加 G 臂。
3. 主判据加入"草稿错报层内 F − B"（处理前分层），重新模拟后写定门槛。
4. 写好 M1 代码，并用 090 的 12 条运行逐条核对后冻结；只对 090 计算 M1；处理"only free"这类写法。
5. rt/ 的 ROOT 路径、草稿的删除和记录、平衡的 arm 分配表、不加载 gold、冒烟测试的补充断言。
6. 解读表补上"B − A0 大"的情形；改正 D 的措辞；091 按机制计分；伤害组分层 bootstrap 并写明检测力；写明花费上限怎么执行。

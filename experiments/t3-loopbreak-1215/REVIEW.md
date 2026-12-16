# REVIEW t3-loopbreak-1215（独立审查，2026-12-15）

审查范围：PREREG.md、mw/loopbreak_t3.py（与 ws_loop/middleware 中的副本相同，sha 一致）、ws_loop/code_agent.yaml、drive2.py、analyze.py、rows.tsv、sim_decide.py、offline_streak.py。
对照了 NexAU hooks.py、executor.py、core/messages.py、model_response.py，scripts/tau3/nexau_worker.py，v9 的 v6_plugin_t3.py（474–503 行），以及 t3-memreplay-1215（drive2、analyze、REVIEW、run/ 目录、一份 h0 的 NexAU trace）。
没有运行实验，没有调用 API，没有提交 Slurm，也没有打开 split.json。7 个行任务都在 t3-taskcards 的 cards.json（65 个 TRAIN|DIAG）里。

## 已核实没有问题的部分
- **检测器能读到 doc id（重点 1）**：openai 模式下，工具结果在 NexAU 内部是 `Message(role=Role.TOOL, content=[ToolResultBlock])`（executor.py:664-674）。因为传了 `fallback_text`，`ToolResultBlock.content` 是字符串（messages.py:229-240）。`get_text_content()` 对 TOOL 消息返回空串，但 `msg_text` 的兜底分支会取 `b.content`（loopbreak_t3.py:24），所以能拿到文本。memreplay 的 h0 trace 显示模型看到的内容是 `{"result": "1. …\n   ID: doc_…\n…"}`，转义后的 `\n` 会截断正则，id 能完整取出。去重后的占位条目（native.py:25）也保留了 `ID: doc_x`，记作"不是新文档"，与离线校准的口径一致。结论：检测器能触发。
- **否决机制（重点 2）**：executor.py:608 先把 assistant 消息追加进历史，再调用 after_model，所以 `msgs[-1]` 正是这次带 KB_search 的消息，`msgs[:-1]+[note]` 的写法正确。`force_continue` 走 executor.py:893-898 返回空的 feedback，`tool_results` 为空，`should_stop=False`，`iteration+=1`，下一轮让 LLM 读到 note。不会死循环：每个对话最多 3 次否决（worker 每个 episode 只建一个 Agent，nexau_worker.py:122，中间件实例跨回合保留）；另外每回合还有 `max_iterations=100` 的上限。被撤回的调用不会到达 tau2，也就不消耗 tau2 的 step。这套写法与 v9 已在用的 veto 一致。
- **工作区**：ws_h0 与 tau3-ladder/run/ws/v47de9a54f791 逐字节相同；ws_loop 只多了 yaml 中的 middlewares 一段和 middleware/ 目录（namespace 包，v9 也没有 `__init__.py`，可以导入）。日志写到 `TAU3_GATE_LOG_DIR`，也就是 trial 的 agent/ 目录，与 analyze.py:14 的路径一致。
- **种子与配对**：seed = 2215 + 任务号，7 行逐一核对无误；两臂交错写在同一个 TSV 里，负载均衡。
- **drive2 的路径和 key（重点 5）**：key 从 `Path(SERVER_ENV).parent/.vkey_<JOB>` 读取。如果 SERVER_ENV 指向 t3-memreplay-1215/run/server_2548xx.env，对应的 .vkey_254848 和 .vkey_254849 都存在。VLLM_PORT 和 VLLM_API_KEY 在 `exp_config()` 之前就设好了；`exp_config()` 只调用一次（memreplay 审查的 S5 已修复）；STOP2 在 `row()` 里检查；`spent()` 只统计本实验的结果。
- **回归均值（重点 4）**：primary 拿 LOOP 与**同时新跑的** H0 比，而不是与历史 h0 比。两臂都是新的抽样，所以选任务时的回归均值不会让差值产生偏差。
- **analyze 的旧问题已修**：partial 目录被 `fullmatch` 过滤；bootstrap 只在任务层面重抽。

## BLOCKING
1. **可判定性不满足"先判可判定性 ≥70%"的规则**（PREREG.md:19-20；sim_decide.py）
   - 问题：d=0 时，P(DOES NOT HELP)=.30、FP=.07，决定性只有约 37%；d=.1 时 P(HELPS)=.46。PREREG 只写了"d≥.2 时可判定"，但没有论证 d≥.2 是预期值。粗估：7 个任务中约 66% 的 run 是 P 类循环；其中 063、067、066 从来没有通过过，循环更可能只是"没路可走"的症状（与 12-11 的结论"τ³ 失败 75–85% 是任务本身缺口"、12-14 的结论"写入点干预≈0"一致）。现实的 d 更可能落在 0–.1，结果大概率是 UNDECIDED。
   - 修法（$0，几分钟）：
     - (a) 把中介量升为预注册的**第一判定**。理由：循环占 66%，"max_steps 占比下降"这一环功效高，可以先确定 H→执行记录 这条边。规则示例：CI high < 0 → 中介下降。在 sim_decide 里加上中介量的模拟。
     - (b) pass 这一项：k 提到 12，并且（或者）把"无帮助"的边际定为 .10（小于 10 个百分点视为无实用价值），重新模拟后写进 PREREG。
     - (c) 如果仍然低于 70%，在 PREREG 里写明用户已接受这个风险。

## SHOULD-FIX
- **S1 检测器扫描所有角色，与离线校准不一致**（loopbreak_t3.py:28-31）：assistant 消息含 ReasoningBlock（model_response.py:823-830），Qwen 的 reasoning 或回复里如果出现 `ID: doc_…`，也会被记成一次"无新文档"，使 streak 偏高，提前触发（包括在会通过的 run 中）。离线的 offline_streak.py:16 只统计 KB_search 的工具结果。修法：在 `for m in msgs:` 下加 `if getattr(m, "role", None) != Role.TOOL: continue`。
- **S2 "只撤回一次"与代码不符**（PREREG.md:10 对比 loopbreak_t3.py:56-64）：被撤回的调用不会产生新的 KB 结果，streak 不变。如果模型坚持再搜，3 次否决会在同一处连续用完，模型连续看到 3 条相同的 note。修法二选一：
  - 改代码：加 `self.last_n`，只在 `n > self.last_n` 时触发，触发后令 `self.last_n = n`；
  - 改 PREREG 措辞为"同一处最多连续撤回 3 次"。
- **S3 并行调用被整体撤回且没有记录**（loopbreak_t3.py:58-64）：如果 KB_search 与其他工具（例如 log_verification）在同一条消息里，会一起被撤回。修法：在 detect 日志里加 `"withdrawn_calls": [c.tool_name for c in calls]`（与 v6 一致），并在 analyze 里报告这类情况的次数。
- **S4 infra 失败没有剔除**（analyze.py:12）：只检查了 `reward_info`。修法：照搬 memreplay 的 analyze.py:19，增加 `termination_reason in ('agent_error','user_error','infrastructure_error','error')` 的剔除，以及 json 读取失败时计入 infra。
- **S5 中介量没有判定**（analyze.py:22；PREREG.md:16-17）："中介下降但 pass 不变 → 症状"这种解读没有阈值。修法：加 verdict（见 B1-a），并按臂打印 detect 和 acted 的次数。
- **S6 CAP 默认值是 4.0**（drive2.py:16）：PREREG 规定上限 $1。memreplay 的 switch 脚本都写了 `CAP=4.0`，照抄就会越界。修法：默认值改成 1.0，启动命令也显式写 `CAP=1.0`。另外，启动命令必须像 switch3.sh 那样 `source $HE/.env`，否则 Haiku 用户模拟器没有 key。实测 memreplay 每个 run 约 $0.004（PREREG 写的是 $0.002），112 个 run 约 $0.45，仍低于 $1。
- **S7 smoke 可能根本触发不了**（PREREG.md:22-23）：k=1、任务不定时，可能不出现 detect，也就验证不了重点 1。修法：
  - 固定用 task_063（8/8 是 P 类），LOOP 臂 k=2；通过标准是出现 ≥1 条 `detect`，并且 `acted=true`。
  - 更好的办法（$0）：在 ioqueue 上用 `messages_from_legacy_openai_chat` 把一条已记录的 h0 max_steps run 的 LLM 输入重建成 Message 列表，跑 `no_new_streak`，与 offline_streak 的 best 值对比。
- **S8 对照与安慰剂（重点 3）**：只有 H0 时，HELPS 只能支持"这个干预包有效"，无法区分"打断循环"与"任意一次停顿或提示"（12-11 v8 出现过 placebo ≡ 类效应）。修法：在 PREREG 里把主张限定在干预包层面；预注册一条规则：如果 HELPS，再加一个安慰剂臂（相同次数的否决，但放在 streak<4 的随机 KB 调用上，note 相同），然后才能做机制归因。可选：H0 臂改用 `mode: "off"` 记录检测器，这样能在线核对 h0 的触发率，与离线的 34/38、20/122 比较。
- **S9 功效估计偏乐观**（sim_decide.py:2）：P0 来自被"失败多"选中的历史 run，新跑的 H0 可能更高、循环更少，触发和效应都会被稀释。在 PREREG 里注明这一点即可。

## 结论
代码层面没有阻断性问题：检测器能读到 doc id，否决逻辑正确，不会死循环，drive2 的路径和 key 也正确。阻断项只有 B1（按"先判可判定性"的规则，当前在现实效应量下 P(decisive) 只有约 40%）。修复只需 $0 的模拟和 PREREG 改动，几分钟可完成。S1、S4、S6、S7 建议跑之前一起改（各一两行）。

**NO-GO**（修完 B1，或用户明确接受风险，再加上 S1/S4/S6/S7 后即可 GO）。

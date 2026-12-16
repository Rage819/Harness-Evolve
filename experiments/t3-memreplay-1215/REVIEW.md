# REVIEW t3-memreplay-1215（独立审查，2026-12-15）

审查范围：PREREG.md、mw/memnote_t3.py（与 ws_mem/ws_rand 中的副本逐字节相同）、drive.py、analyze.py、rows_g0/g1.tsv（2×18 个任务，每个任务 mem6/rand6/h0 2）、sim_decide.py、entries.json、两份 code_agent.yaml 的末尾；
对照了 bench_t3.py、v9 插件、NexAU hooks.py/executor.py/agent.py/history_list.py、scripts/tau3/nexau_worker.py、run_eval.py。
没有运行任何东西，没有调用 API，没有打开 split.json、tasks.json 或任何任务文件。

## 已核实没有问题的部分
- **注入与保留**：worker 每个 episode 只建一个 Agent，每个客户回合调用一次 `agent.run()`，NexAU 在内存的 HistoryList 里保留 `Message` 对象，所以 metadata 不会丢；`executor.execute` 把 before_agent 改过的列表原样返回，再写回 `self.history`。第 1 回合时，note 插在最后一个位置（`msgs[first+1:]` 为空），因此不会拆开工具调用和结果的配对。后面的回合靠 metadata 或 NOTE_HEAD 前缀命中，直接 no_changes；`self.note` 只计算一次。
- **task id**：`TAU3_GATE_LOG_DIR` 指向 trace dir，`task_from_log_dir` 与 v9 的写法相同；v9 的真实日志 `init.task` 都能解析出来（如 task_070）。memnote.jsonl 会被移到 `<trial>/agent/` 下。
- **出错退化**：init 和 before_agent 出错时都返回 no_changes，效果等于 h0。
- **endpoint**：配置链里 `llm.base_url = http://127.0.0.1:${VLLM_PORT}/v1`，`api_key = ${VLLM_API_KEY}`；drive.py 在 `exp_config()` 之前设好了这两个变量。.env 里没有 VLLM_*，`override=True` 覆盖不到它们；`sub_env` 再用 cfg 覆盖 .env 中的 LLM_*。结论：正确。
- **目录与 glob**：结果路径是 `run/rows/<arm>/<task>/jobs/<时间>/<task>__<hash>/agent/tau2_simulation.json`，与 analyze.py 的 glob 一致。
- **hit/miss 划分**：由 MEM 送达的条目加 gold 决定，查询只用客户的第一条消息（note 出现之前），与结果无关，所以不循环。
- **两张 GPU 共用目录**：按任务奇偶分卡，行目录互不重叠，不会冲突。
- **测试集泄漏**：entries 的 39 个来源任务和 36 个行任务都在 cards.json（65 个 TRAIN|DIAG）里。没有打开 split.json，建议作者用脚本断言一次。

## BLOCKING
1. **留一任务法与 PREREG 不符**（mw/memnote_t3.py:39）
   - 问题：`set(e["source_tasks"]) - {task}` 只要还剩一个其他来源，就保留这个条目。于是 C01–C07 会展示给它们自己的来源任务，涉及 053/054/061/062/066/067/068/077/079/080/081，都是本实验的行任务。PREREG 第 14 行写的是“entries from this task never shown”。由于 BM25 更容易检索到本任务自己的条目，这会让 MEM 偏高。
   - 修法：改成 `if task not in e["source_tasks"]`（严格留一，同时重算离线 53%），或者修改 PREREG 的措辞，并加一项敏感性分析：剔除“送达条目含本任务来源”的运行后，再算一次 MEM−RAND。
2. **可判定性没有记录**（PREREG.md:28；run/sim_decide.txt 不存在）
   - 问题：按“先判定可判定性”的规则，要先得到 P(decisive)。我粗估在 k=6、d=.15、命中率 53% 时，P(HELPS) 只有约 0.55；d=.20 时约 0.75。
   - 修法：在 Slurm CPU（ioqueue）上运行 sim_decide.py，把 d=0 时的 FP 和各 d 下的 P 写进 PREREG。如果 d=.15 时低于 70%，先决定接受，还是改为只对任务做 bootstrap（见 S1）。

## SHOULD-FIX
- **S1 bootstrap 太保守**（analyze.py:33；sim_decide.py:11）：对任务重抽样以后又在任务内重抽 run，任务内的方差被重复计算，CI 偏宽、功效偏低。建议只重抽任务、保留各任务的 run；两个文件同时改。
- **S2 partial 目录被 glob 匹配**（analyze.py:14）：`task_*` 会匹配到 `task_002.partial-…`，这些运行混进 run 计数和 NOD 分母。改成 `task_[0-9][0-9][0-9]`。
- **S3 infra 失败被算成 fail**（analyze.py:18-19）：run_eval 对所有 sim 都会写 tau2_simulation.json，所以 Tau3WorkerError 或 TraceMissing 也按 reward 记分。应与 `bench_t3.outcome` 保持一致：读 verifier/reward.txt，超时记 0，其他异常剔除；并按臂报告被剔除的数量。
- **S4 送达检查没写进判定**（analyze.py:39）：PREREG 规定“>10% 无送达，则 primary 无效”，但代码只打印 NOD。应把这条写进 verdict。
- **S5 线程竞态**（drive.py:30）：`B.exp_config()` 在 8 个线程里并发执行，而 `contextlib.redirect_stdout` 不是线程安全的，sys.stdout 可能卡在 StringIO 上，进度和 COST CAP 的输出会丢。改为在线程池启动前调用一次，得到 `cfg`。
- **S6 STOP 与子进程**（drive.py:42、35）：STOP 只在启动时检查一次，应移到 `row()` 内。另外 drive 被杀掉以后，新会话里的 tau2 子进程会继续运行、继续花钱。应记录 pgid，在 SIGTERM 或 atexit 时 killpg（参照 bench_t3.run_row）。
- **S7 解读层面（不改代码）**：
  - RAND 条目可能有害，所以 MEM−RAND>0 也可能只是 RAND 拉低了成功率。宣称“MEM 有帮助”时，应同时要求 MEM−H0 方向为正（H0 只有 k=2，只作描述）。
  - 按臂报告 note 的平均字符数（条目长度 367–1415 字符）。
  - note 用的是 user 角色，模型可能把它当成客户说的话；它对两臂的影响相同，所以不影响 primary。

## 结论
两项 BLOCKING 都只需几分钟就能改完（一行代码或一处措辞，外加一次 CPU 模拟）。修完并完成 smoke 后即可放行；按当前状态：**NO-GO**。

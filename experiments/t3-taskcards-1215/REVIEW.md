# REVIEW t3-taskcards-1215（独立审查，12-15）

只读了 PREREG、7 个脚本和 run/{cards,traces,order_deps}.json。没有打开 mem_*.json，也没有读任何测试任务。

## BLOCKING
1. **C2/C3 与真值循环**（similarity.py:207,221-222；PREREG:32-40）。APP 用的是 {trigger tool ∈ gold writes, doc_id ∈ required docs}，S_struct 比对的正是这两个键。数据显示：决策点前 agent 平均检索了 64 个 doc，覆盖 77% 的 required docs；d_tool ∈ gold 的有 252/270。C2 写的是“或取最好的基于记录的函数”，C3 写的是“最好的函数”，这是事后挑最大值，选出来的必然是 S_struct，结论几乎注定是“支持”。
   修复：C2/C3 只用事先指定的 S_QH 做判定，另加一个 S_QH_text（去掉 tool 名和 doc id 的 token；etext 里本身就有 tool 名 token，比如 `4821`），用它来判定。S_struct 只作为“键代理上限”描述，不进入判定。
2. **V2 会误报**（check_memory.py:166）。gold 参数里有产品名和枚举值，例如 task_002 的 `card_type: "Platinum Rewards Card"`、task_061 的 `"savings"`、`"Silver Plus Account"`。合法的策略条目提到这些产品就会被判为泄漏，B 可能因此掉到 60% 以下，判错方向。反过来，数字（annual_income、金额）因为不是字符串，根本没被检查。
   修复：凡是在任意 KB doc 中逐字出现的值都排除；检查范围限定为 log_verification 和 user_scenario 中的姓名、id、email、电话、地址、生日，以及数值金额。
3. **code 条目在 leave-task-out 下几乎全部失效**（memory_build.py:71-72 + similarity.py:234）。按 (X,Y) 合并后，source_tasks 包含了所有来源任务。同时含 X 和 Y 的 13 个任务本身全是来源任务，结果只有 1/65 个任务能拿到 code APP。
   修复：可见条件改为 `set(source_tasks)-{t}` 非空（文本已去 ID、与任务无关）；或者在 PREREG 中写明 C 不含 code 条目。

## SHOULD-FIX
4. **NEED bug**（similarity.py:215）。fam tool 为 None 的 16 个 F5 run 会命中，因为 policy 条目的 also_needs 也是 None，`None ∈ {tool, None}` 为真。修复：加 `if not r['fam'][1]: return False`。
5. **决策点提取有误**（prep_traces.py:11,27）。270 个首写中有 89 个是 user 侧调用（apply_for_credit_card 27、submit_referral 17、cash back 14、request_human_agent_transfer 10）。另外 noop、open_webpage、end_call、end_conversation、transfer、transfer_to_human_agent（NONWRITE 里只写了带 s 的版本）也被当成了 write。修复：记录 d_role，扩充 NONWRITE，agent 决策点和 user 决策点分开报告。还有 70 个 run 从未写入，它们的“记录”是整段对话，应单列。
6. **A 部分的描述有误导**（PREREG:12）。h0 中的 10 个违序 run，有 9 个是 Y 根本没调用，失败可以由“漏做”解释，不能写成“环境边已由代码验证”。另外 cards.json 里实际是 32/117，不是 39/117。修复：把“Y 调用后失败”和“Y 未调用”拆开，并更正数字。
7. **hit@3 用下标打破平局**（similarity.py:229）。S_struct 的平局极多，而 code 条目排在最前面。修复：改为随机打破平局时 hit@3 的期望值。随机基线 `min(1,3p)` 只是上界，应改用超几何公式。
8. **加权与近重复任务**。diag 任务每个 8 个 run，evolution 任务每个 2 个，diag 占了 82% 的权重。主指标应改为“任务均值”。061/062/066/067/068、077/079/080/081、050/053/054 是同模板任务族，C1 会通过兄弟任务泄漏。应加一个 leave-family-out 敏感性分析（按 gold-write 集合聚类），bootstrap 也在族这一层做。
9. **B 的检查抓不到内容错误**。V1 只验证 quote 存在，不验证它支持 E；V3 几乎必然通过；10 条手检由分析者本人做，且不盲。修复：手检全部有效条目（≤46 条），或交给独立 agent 盲检。再加一条 V4：trigger tool ∈ 来源任务 gold writes ∪ census fam tool，否则这个条目的 APP 永远为假。
10. **memory_build 不够健壮**。API 一抛异常，整个 map 就崩，结果全丢（:122），应加 try/except 并增量保存。similarity.py:196 直接访问 `m['D']`/`m['scope']`，缺字段就会 KeyError，过滤时应要求四个字段齐全。有 9 个任务的 required docs 超过 16 个，应把 census governing 所引的 doc 排在最前。

## NIT
- similarity.py:193 的 `_valid` 默认为 True，若 check 步骤没跑，无效条目会混进来。改成 `is True`。
- BM25 的 DF/avg 统计包含了被排除的条目（影响很小）。
- 价格硬编码为 $1/$5，应以官方价格为准。
- 我没有打开 run/order_deps_test.json 和 test.log，请确认里面只有训练任务，并改个名字。

## 可判定性与测试集安全
- 按工具和 doc 的重叠估上界，54/65 个任务至少可能有 1 个 policy APP，所以 C1/C2 大概率能判定。code 条目修复前只贡献 1 个任务。
- cards、traces、order_deps 里的 tid 都在 split 的 65 个训练任务之内。各脚本只按白名单读取单个任务文件，没有加载 tasks.json，测试集安全成立。

**结论：NO-GO。** 修好 BLOCKING 1–3 后可以 GO。三项都只改代码或预注册，不需要新数据，也不花钱。请改完后重新冻结哈希。

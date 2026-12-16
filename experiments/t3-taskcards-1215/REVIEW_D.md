# REVIEW_D — PREREG §D / analysis/sim_opt.py（独立审查，2026-12-15）

范围：PREREG.md §D、analysis/sim_opt.py、analysis/similarity.py（只读）。未运行脚本，未打开 run/similarity.txt、run/sim_opt.txt、run/mem_*.json、BLINDCHECK.md、tasks.json 或测试任务文件。
只读了 run/traces.json 和 split.json 的任务 id，用来数划分和行格式（不涉及任何结果）。

## 已确认没问题
- 划分按任务隔离：sim_opt.py:40-42 先对任务 id 排序再洗牌，按 evolution/diagnostic 分层；sim_opt.py:46 按 tid 分配，同一任务的所有 run 都在同一侧。TR 有 53 个任务（ev 24 / di 29，test 0，两组无重叠）→ DEV 26 / CONFIRM 27。
- 选择只看 DEV：sim_opt.py:56 只读 rows['dev']。平局规则（NEED 取 3 位小数后比 APP）和 PREREG 一致。
- 配对 zip 对齐：sim_opt.py:50 在同一次循环里给所有变体追加，所以 rows[..][best] 和 rows[..]['V0'] 的顺序逐条对应；sim_opt.py:60 的配对差值正确。
- NEED/APP、AUC、boot、留一任务的可见性规则都直接复用 similarity.py，口径相同。V0 = BM25(Q, etext)，与 S_Q 等价。
- V2/V3/V4/V6 的实现与描述一致（前提是先修好下面 B1 的文本解析）。

## BLOCKING
**B1 — V1/V2 的客户/agent 文本解析会丢掉多行消息（sim_opt.py:30）。**
prep_traces.py:48 写出的是 `f"{role}: {content}"`，content 内部的换行原样保留，所以只有每条消息的第一行带 "user: " / "assistant: " 前缀。实测 traces 中 10603 行里有 5808 行（55%）是续行，在 V1/V2/V4/V6 里全部被丢掉。V1 并不是描述里说的“全部客户文本”。
修法（sim_opt.py:30）：把续行归到最近一个说话人名下。
```python
cust, ag, cur = [], [], None
for l in r['text'].split('\n'):
    if l.startswith('user: '): cur, l = cust, l[6:]
    elif l.startswith('assistant: '): cur, l = ag, l[11:]
    if cur is not None: cur.append(l)
```

**B2 — V5 的 bonus 与 NEED/APP 的判定键相同（sim_opt.py:37）。**
在带首个分歧工具的失败 run 中，有 95/149（64%）满足 d_tool == fam[1]，而 NEED 要求 fam[1] ∈ {触发工具, also_needs}。APP 要求触发工具 ∈ gold writes，d_tool 通常也是 gold write。这不算标签泄漏（运行时确实能看到待执行动作 ã），但它和 §C 里只作描述用途的 S_struct_a 是同一类“与标签共享键”的问题，很可能在 DEV 上不费力就胜出。另外 V5 完全没用执行记录 h，若它被选中，“record use improved” 这个结论就贴错了标签。
修法：在 sim_opt.py:56 把 V5 排除出选择，改为单独报告（同时报告 within-tool AUC，可复用 similarity.py:82-90 的方式）；或者在 PREREG §D 改写判定：V5 胜出只能说明“待执行动作门控有帮助”，不能说明记录有用。两种修法都要在看到 DEV 结果之前冻结。

## SHOULD-FIX
- **S1 判定力**（sim_opt.py:51）：只打印了 APP 的任务数。按上界估计（失败且有分歧工具的 run），CONFIRM 中 NEED 最多 74 runs / 19 任务，实际还会更少（还需要有可见且 APP 成立的条目）。在“CI 上界 < .02”这条判定下，很可能落在“未定”。修法：打印 dev/confirm 两侧 NEED 的 run 数和任务数；在 PREREG 预先写好下限（例如 confirm 中 NEED 少于 12 个任务 → 记为“不可判”）。最好先用 §C 的方差做一次 P(decisive) 模拟再运行。
- **S2** sim_opt.py:62 之后没有输出判定结论。修法：按 PREREG 阈值自动打印 improved / no gain / undecided。
- **S3** sim_opt.py:16 用 runpy 执行 similarity.py，会附带重写 run/similarity.txt；另外 similarity.py:17 读的是 TC_DIR，而 sim_opt.py:15 用的是文件路径，设置了 TC_DIR 时两者会指向不同目录。修法：运行前 `os.environ.pop('TC_DIR', None)`，或者统一 X 的来源；并在文档里注明这个副作用（内容是确定性的，所以无害）。
- **S4** sim_opt.py:56 的选择总是排除 V0，即使所有变体在 DEV 上都不如 V0。修法：在 :57 打印所有变体相对 V0 的 DEV 差值，便于解读。
- **S5**（性能）sim_opt.py:55-56：pt 在 max 的 key 里反复调用 boot（每次 4000 次抽样），只是慢，不影响正确性。可以先把点估计缓存起来。

## 结论
**NO-GO**：修好 B1、B2（并补上 S1 的 NEED 计数和下限）后可以 GO，无需再审。

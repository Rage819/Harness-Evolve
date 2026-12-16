# REVIEW — t3-envmodel-1215 step 2（独立审查，12-15）

审查范围：PREREG.md、extract.py、analysis/score.py、gold/（审查时 gold 可能还没写完：38 条 sample 前置条件，49 个负依赖对 / 57 条记录）。
没有打开 run/，也没有看任务、测试数据或轨迹，没有调用 API。行号指本目录下的文件和 tools.py（4760 行）。

## 已核对、没有问题的部分
- **36 个工具的列表**：`@is_tool` / `@is_discoverable_tool` 中非 READ 的工具共 47 个，36 个都在里面，名字都对得上。
  排除的有：元工具（`call_discoverable_agent_tool`、`call_discoverable_user_tool`、`give_discoverable_user_tool`、`unlock_discoverable_agent_tool`）、
  转人工（`transfer_to_human_agents`、`request_human_agent_transfer`、3 个 `initial/emergency_*transfer*`）、
  `example_agent_tool_0000`、`log_verification`（写 verification_history，代码里没有工具读它）、
  `get_referral_link`（用户可发现的 WRITE 工具，写 referrals 表）。这样划定范围是合理的，但见 N1。
- **source() 切函数**：36 个工具都切对了（例如 open_bank_account_4821 2373–2507、submit_credit_limit_increase_request_7392 1994–2070、
  order_debit_card_5739 3048–3337）。函数内部嵌套的 def（`get_account_age_days`、`parse_balance`）留在函数体里。
  模块级 helper 能找到：`_get_account_balance`、`_parse_balance`、`_validate_pin`。
  第二个类的方法也能找到：`_check_tool_given`、`_log_user_tool_call` 都附在 submit_cash_back_dispute_0589 / deposit_check_3847 后面。
  函数名除 `__init__` 外没有重名，所以不会附错 helper。
  小瑕疵（不影响结果）：每段末尾多带了下一个工具的装饰器那一行；request_temporary_debit_card_limit_increase_8374 末尾多带了 4134–4142 行（`class KnowledgeUserTools` 的类头）。
- **提示词没有泄漏**：PA / PB 都是通用提示，不含任务、失败或 gold 的信息。类别表与 FORMULATION 一致。
  tools.py 的 docstring 是环境代码本身，可以给。
- **gold 质量抽查**：
  - log_credit_card_closure_reason 的 `add_to_db` 返回值被忽略，所以前置条件为 0，gold 判对了；
  - order_replacement_credit_card_7291 写的是 `credit_card_accounts.status`，而提额批准检查的是 `account_status`；订单状态是 "ORDERED"，不在 PENDING/PROCESSING/SHIPPED 里。
    所以“补卡 → 提额”不构成依赖，gold 正确地没有列。
    注意：这与 FORMULATION §3.2 “054 的提额工具同样检查……补卡”的说法不一致，应修正那句话。M2 实际只有 2 对：关户→开户、信用卡争议→提额批准。

## BLOCKING

**B1. Stage B 跳过了自身对，gold 却把它们算进去了（extract.py:75，score.py:49–61）**
- gold_dependencies 的 `_meta` 写明 “Self-pairs (X==Y) included”。49 个负依赖对里有 8 个是自身对（重复 id，如同一账户关两次）。
- extract.py 有 `if x == y: continue`，所以这 8 对不可能被找到，M3 召回上限只有 41/49 = 0.84。这是脚本人为造成的漏判，不是方法本身的失败。
- 修法（二选一）：
  - 删掉 extract.py:75 那一行，让自身对也进 Stage B；PB 提示词对 X==Y 同样适用，大约多 30 次调用，不到 $0.05。
  - 或者在 score.py 里把 gold 的自身对去掉，并在 PREREG §4 M3 写明。
- 推荐第一种：自身对在实际中会发生（例如重复提交）。

**B2. score.py 把行号区间只当成两个端点（score.py:17）**
- gold 写的是 `"cond_lines": "2207-2218"`、`"2562-2592 (fee_applied from 2587), 2593"` 这样的字符串。
  `re.findall(r'\d+')` 只取出 2207 和 2218 两个数。
- 抽取结果如果引用多行条件的中间一行（如 2212），离两端都超过 2 行，会被判成未命中。受影响的有
  approve#3/#4/#5、close_bank#3/#4、open_bank#1/#5 等，M1 召回会被系统性低估。
- 修法：在 `ints_any` 的字符串分支里把 `a-b` 展开成 `range(a, b+1)`，例如
  `for a,b in re.findall(r'(\d+)\s*-\s*(\d+)', v): out += range(int(a), int(b)+1)`，再加上孤立的数字。
  抽取结果里的字符串区间也用同样方式处理。

**B3. coll() 归一化可能悄悄丢掉真依赖（extract.py:61, 73–77）**
- `coll` 只取第一个 `.` 或 `[` 前面的部分。Haiku 写出的变量名可能有三种形式：
  - `account.status`：代码里的局部变量名，单数；
  - `self.db.accounts.status`：得到 `self`；
  - `accounts.data[...]` 或 `credit_card_accounts`：这才是对的。
- X 的 effect 写成 `accounts.current_holdings`、Y 的 read 写成 `account.status` 时，两边对不上，这一对进不了 Stage B，日志里也看不出来。
  反过来，两边都写成 `self` 时又会全部匹配（只增加成本，不会漏）。
- helper 间接读取的情况：`_get_account_balance` 读 `account.get("current_holdings")`，模型很可能用局部变量名来写。
- 修法：
  - 从 tools.py 里用确定性规则提取真实的集合名：`self\.db\.(\w+)`，以及 `(add_to_db|query_database_tool|update_record_in_db|query_db)\(\s*"(\w+)"`（跨行时加 `re.S`）。
  - `coll(v)` 先去掉 `self.` 和 `db.` 前缀，取第一段，再映射到真实集合：完全相等，或者去掉末尾 s 后相等。
  - 映射不上的返回 `'*'`。只要有一边含 `'*'`，这一对就保留。
- 成本上限：即使 1296 对全部进入 Stage B，也只有大约 $2（见 N5）。另一种做法是对“至少一边在 sample 里”的约 800 对不做预筛，只把预筛召回作为诊断指标报告。

## SHOULD-FIX

**S1. 一对一匹配用的是贪心法，结果取决于顺序（score.py:31–36）**
- 按 gold 的顺序取第一个能匹配的抽取项。如果 g1 能匹配 e1、e2，g2 只能匹配 e1，贪心法会把 e1 给 g1，g2 就落空。
- 区间重叠会让这种情况更多：close_bank#3 是 2563–2584，#4 是 2562–2592，B2 展开区间之后两者大量重叠。
- 修法：改用最大二分匹配（Kuhn 增广路，大约 10 行）。

**S2. 多个检查共用同一个报错返回（approve_credit_limit_increase_5847 #3/#4/#5 都在 2248–2251）**
- 一个只引用报错行 2249 的抽取项可以匹配三者中的任何一个。如果模型只给出一条笼统的“不符合条件”，再加两条邻近的参数校验，可能被算成 3/3。
- 修法：
  - 同一工具内，报错行被多个 gold 共用时，这几个 gold 只按条件行匹配；
  - 报错行只对唯一拥有它的 gold 生效。
- 这条规则在 PREREG §4 M1 里补一句。

**S3. Stage A 输出可能被截断（extract.py:55–60, 67）**
- order_debit_card_5739（约 290 行）、file_debit_card_transaction_dispute_6281 的 JSON 可能超过 3000 token。
  截断后 `\{.*\}` 解析失败，结果变成 `_unparsed`，这个工具的召回直接为 0，还会把下游的对一起拖垮。
- 修法：
  - max_tokens 提到 6000；
  - 把 `r.stop_reason` 存进输出；
  - 解析失败或 `max_tokens` 截断时重试一次；
  - score.py 打印 `_unparsed` 的个数。

**S4. db_query / utils 的语义没有给模型（extract.py:21–24）**
- `add_to_db`（记录已存在时返回 False）、`update_record_in_db`（记录不存在时失败）、`query_db` / `query_database_tool`（“No records found”）、`get_now` / `get_today_str`（固定的当前时间）都定义在别的模块。
  source() 不会把它们附上。
- gold 把重复 id 列为 existence 类前置条件，sample 里有 7 个工具涉及这一点。模型只能从报错文案去猜。
- 修法：在 PA 前面加一段固定的、所有工具通用的说明，写上这几个函数的签名和 docstring（几十行）。这是通用信息，不算泄漏。

**S5. gold 里有 3 个依赖对只来自“格式”伪影，需要事先声明怎么计分**
- 这 3 对是：transfer_funds / apply_checking_credit / deposit_check → order_debit_card_5739。
  原因是 current_holdings 被写成带 '$' 前缀的字符串，下游解析成 0。
- Stage B 只看到 JSON 摘要，看不到 Y 的解析代码，基本不可能发现这类依赖。
- 修法：在 gold 里加上 `artifact: true` 标签。PREREG §4 M3 事先写明：主指标包含这 3 对，同时报告去掉它们之后的召回。
- 另外，加上 B1 的 8 个自身对，如果不修，M3 召回上限是 38/49 = 0.78，离 PASS 线很近。

**S6. PREREG §3/§5 的样本量预期要更新**
- 实际 gold 只有 38 条前置条件，不是预期的 50–80 条。n=38、命中率 0.80 时，90% Wilson 下界约 0.68。M2 也只有 2 对。
- 写清楚 PASS = “这个域的代码侧可以自动化”，不外推，这一点是对的。

## NOTE
- **N1**：PREREG §2 写明 36 个工具是怎么来的：WRITE 工具中去掉元工具、转人工、`log_verification`、`get_referral_link`。
  被排除的 `give_discoverable_user_tool` → 用户工具的 `_check_tool_given` 是一个真实的正向依赖，也写一句说明。
- **N2**：`spent` 的上限检查在 8 个线程下有竞态，最多超支约 8 次调用（不到 $0.1），可以接受。
  价格按 $1/$5 每百万 token 计算，这个价格我没有核实，请运行前对照当前价目表。
- **N3**：reads 字段如果被模型写成字符串而不是列表，extract.py:76 会按字符逐个遍历。
  修法：`reads if isinstance(reads, list) else [reads]`。
- **N4**：gold 还没写完。运行前对最终版 gold 取 sha256 并写进 PREREG（我审查时的哈希只能作参考）。
  抽查 ≥10 条 gold 的做法保留。
- **N5 成本估计**：
  - Stage A：36 次调用，输入合计约 19.4 万字符，约 6 万 token，约 $0.06；输出约 36×1.5k token，约 $0.27。
  - Stage B：经过预筛大约 300–700 对，每对约 $0.0015，合计 $0.5–1.0；即使不预筛（1296 对）也只有约 $2。
  - 合计约 $0.5–1.3，低于 $3 上限。
- **N6**：Stage A 的 `lines` 引用的是带行号源码中的绝对行号，和 gold 用的是同一版 tools.py，没有问题。
  前提是运行前 tools.py 不能改动，建议记录它的 sha256。

VERDICT: NO-GO (B1, B2, B3) — 三项都是几行代码的修改。修好后加上 S1–S5 即可 GO，不需要再审。

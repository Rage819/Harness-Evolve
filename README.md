# Harness-Evolve：用于 Harness 演化的因果建模 memory

harness 演化的流程是：agent 跑任务 → 找出失败 → proposer 修改 harness。现有方法记下的"经验"大多只是相关性，proposer 拿到后用处不大。

本仓库研究的是：**memory 里只存经过实验验证、确认是失败原因的结论**，再由 proposer 把这些结论做成 harness 里的组件（门控 / 提醒）。因果建模分三部分：

1. **环境因果模型**：在模拟器里调换、删除操作，用代码验证"必须先做 X 再做 Y"这类约束。
2. **agent 因果模型与干预验证**：找出 agent 第一处出错的决策点，给失败分类，再在出错点插入不同内容或拦截动作做回放，检验什么能把它改对。
3. **memory 条目格式**：前两部分的结论写成统一条目（事实 / 怎么做 / 何时触发 / 适用范围 / 证据等级），交给 proposer 使用。

**完整的方法、结果、目前的问题和进度见 [`docs/causal_memory.md`](docs/causal_memory.md)**（与 Notion 上的主文档同步，截至 2026-12-16）。

## 实验设置

- 基准：τ³-Bench banking（银行客服，agent 与模拟客户多轮对话，调用工具读写数据库，按政策文档办事）。
- executor：Qwen3.8-27B（vLLM 部署）；模拟客户：Claude Haiku 5.5。
- 任务划分（[`experiments/tau3-split/split.json`](experiments/tau3-split/split.json)）：train 30 / diag 35 / test 32。方法开发只用 train 和 diag，test 集全程封存。

## 目录结构

### 方法代码（`experiments/`）

| 方法部分 | 目录 | 主要内容 |
|---|---|---|
| 总结 | `causal-model-1215/` | `CAUSAL_MODEL.md`：只写已检验部分的因果模型 |
| ① 环境因果模型 | `t3-taskcards-1215/` | `sandbox.py`：在模拟器里调换 / 删除标准写操作，得到顺序约束和前置依赖（输出 `run/order_deps.json`） |
| | `t3-envmodel-1215/` | `extract.py`：对照实验，让 LLM 读工具代码推约束 |
| ② agent 因果模型 | `t3-causal-1214/` | 失败分类：`failure_census.py`、`mech_*.py`；分类标准 `MECH_RUBRIC.md`，结果 `MECH_SUMMARY.md` |
| ② 干预验证 | `t3-replay-1215/` | 决策点回放：`replay.py`、`run_replay.py`、`envtool.py`；各版本的任务生成 `make_jobs_v*.py`；自动写经验 `lessons_v5/v6/v7a.py` |
| | `t3-present-1214/`、`t3-present075-1214/` | 介绍 / 推荐时刻的干预检验（task_090、task_075） |
| ③ memory | `t3-taskcards-1215/` | 条目生成：`memory_build_v4.py`、`build_cards.py`；检索：`analysis/` |
| ③ memory 使用 | `t3-memreplay-1215/` | 完整对话实验（检索 / 随机 / 不给 memory）：`drive*.py`、`analyze.py`、中间件 `mw/` |
| | `t3-loopbreak-1215/` | 搜索死循环拦截器（代码和设计已就绪，**未运行**） |
| 运行框架 | `causal-evolve-v9/` | τ³ 运行框架：`bench_t3.py`（τ³ 接入；上面的失败分类、回放、条目生成和完整对话实验都调用它）、`workspace_t3.py`、`middleware/`、`configs/` |

每个实验目录都有 `PREREG.md`（预注册：假设、判据、样本量）和 `REVIEW*.md`（运行前的独立审查意见）。

### 基线代码

| 目录 | 内容 |
|---|---|
| `agents/tau3_banking_seed/` | τ³ banking 的初始 harness（h0） |
| `loops/ahe/` | AHE 演化循环：`evolve_ahe.py`（主循环）、`evolve_agent/`（debugger / proposer） |
| `loops/meta_harness/` | Meta-Harness 在 τ³ 上的移植：`mh_loop.py` |
| `scripts/tau3/` | 评测入口 `run_eval.py`、τ³ 桥接 `bridge.py`、各类分析脚本 |
| `configs/experiments/he-tau3-*.yaml` | AHE 在 τ³ 上的运行配置 |

根目录的 `evolve_ahe.py` 和 `scripts/` 下的部分文件是指向 `loops/` 的符号链接，保留旧路径用。

## 环境与运行

依赖：

- Python 3.13 + `uv`：`uv sync --frozen`
- [tau2-bench](https://github.com/sierra-research/tau2-bench)（单独安装，Python 3.12，需要 `--extra knowledge`）：评测、沙盒和回放脚本都在它的 venv 里运行
- vLLM：部署 executor

密钥：

```bash
cp .env.example .env   # 填入 LLM_*（executor）、ANTHROPIC_API_KEY（模拟客户和 Haiku 调用）等
```

常用入口：

```bash
# 评测一个 harness（在 tau2 venv 中运行）
python scripts/tau3/run_eval.py --workspace agents/tau3_banking_seed --tasks <task ids> -k <runs per task> --jobs-dir <out>

# AHE 演化
uv run python evolve_ahe.py --config configs/experiments/he-tau3-bank-qwen38-haiku55.yaml

# 环境因果模型：沙盒约束（在 tau2 venv 中运行）
python experiments/t3-taskcards-1215/sandbox.py

# 决策点回放
python experiments/t3-replay-1215/run_replay.py <jobs.jsonl> <out.jsonl> --conc 12
```

各脚本开头的 docstring 写了输入、输出和用法。

## 注意

- **运行输出、轨迹和中间数据没有上传**（体积太大）。很多分析和回放脚本需要读取这些数据才能运行。
- 脚本是在我们的 Slurm 集群上写的，其中不少写死了集群上的绝对路径（数据目录、tau2-bench venv 等），换机器运行需要先改路径。集群环境的说明见 `ENV_orion.md`。
- `pbs/` 只保留了现在的脚本会用到的三个文件：`vllm_profiles.sh`（vLLM 部署参数，回放和完整对话实验的 `serve*.sbatch` 会读取）、`tau3_vllm.pbs`、`vllm_eval.pbs`。
- **只保留了最新版本。** `causal-evolve-v9` 之前的旧版本（`causal-evolve`、`-h`、`-v3`、`-v33`、`-v5`、`-v6` 等）属于已放弃的"分层因果插件"路线，没有上传。v9 代码注释里的 `[causal-evolve-v3]` 这类标记，只是说明某处改动最早来自哪个版本。
- `causal-evolve-v9` 原本是"AHE 的 debugger / proposer 加插件"的完整演化循环。本仓库只用它的 τ³ 运行部分；完整循环还依赖未上传的 AHE 基线目录（`main-ahe*`）、旧版本里的 h0 哈希文件和运行数据，不能直接跑。

# 两种演化 loop 的代码

| 目录 | 内容 |
|---|---|
| `ahe/` | AHE：`evolve_ahe.py`（主循环）、`evolve_agent/`（proposer/debugger 的 NexAU agent）、`he_step.sh`（分步运行）、`he_isolated_evolve.py`（隔离运行 proposer）、`check_ahe_config.py` |
| `meta_harness/` | Meta-Harness 在 τ³ 上的移植：`mh_preflight.py`（proposer 离线预检）、`mh_winners_curse.py`（严格大于规则的模拟） |

**兼容性**：旧路径都保留成符号链接（`evolve_ahe.py`、`agents/evolve_agent`、`scripts/he_step.sh`、`scripts/he_isolated_evolve.py`、`scripts/check_ahe_config.py`、`scripts/tau3/mh_*.py`），所以已有的配置、作业脚本和文档里的路径仍然有效。

**其他位置**：
- 两个 loop 共用的部分仍在原处：executor 的种子 workspace（`agents/tau3_banking_seed`）、评测入口（`scripts/tau3/run_eval.py`）、分析脚本（`scripts/`）。
- Meta-Harness 官方仓库的克隆放在 `experiments/ext_repos/meta-harness`，作为只读参考。
- 预检数据在 `experiments/mh-preflight`。

**隔离**：`he_isolated_evolve.py` 会把 `loops/meta_harness` 对 AHE 的 proposer 隐藏。

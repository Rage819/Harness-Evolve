# orion 集群环境（2026-11-22 配置）

这台服务器从 NSCC 迁移而来：调度器从 PBS 换成 Slurm，GPU 从 A100 40GB 换成 H200 141GB。yux 是多人共用账号，不要改 `~/.bashrc`、`~/.gitconfig`、`~/.adb` 这类全局配置。

## 位置

| 内容 | 路径 |
| --- | --- |
| 项目仓库 | `/scratch/users/astar/cfar/yux/tangxj/Harness-Evolve` |
| 数据根目录 | `/home/users/astar/cfar/yux/data/harness-evolve`（`~/data` 是指向 `/scratch/users/astar/cfar/yux/data` 的软链接） |
| 模型 | `$DATA/models/Qwen3.8-27B`：BF16，HF 修订 37561816，32 个文件，大小已逐一核对 |
| tau2-bench | `$DATA/benchmarks/tau2-bench`：提交 c06b07d，`.venv` 是 Python 3.12，装了 `--extra knowledge`、anthropic、transformers |
| 原始运行记录 | `$DATA/benchmarks/tau3-runs`：只搬了 `E1v2-h0-diag`（921 MB），其余约 19 GB 不搬 |
| 项目里被 gitignore 的实验产物 | `Harness-Evolve/experiments/`，共 4.7 GB：包 A 是真实 AHE loop 的 `he-tau3-e2e-loop/runs`（1.1 GB），包 B 是其余 τ³ 实验产物，附带 `_archive` 和 `ext_repos`；TB、qwen36、sciworld 三条线和 `pbs/logs` 没有搬。entryA 的原始响应（`$DATA/entryA_runs`、`entryA_s2`）也没有搬 |
| vLLM 环境 | `/scratch/users/astar/cfar/yux/tangxj/envs/vllm-0.32.0-cu129`：vLLM 0.32.0+cu129，Python 3.12 |
| NexAU 宿主环境 | `/scratch/users/astar/cfar/yux/tangxj/envs/nexau-host`：用 `scripts/setup_host_executor.sh` 建，NexAU 0.3.9（35ee1861），nexau-harbor 9817042，e2b 2.53.1，4 个补丁都已应用 |
| 项目 `.venv` | Python 3.13，用旧机器的 `uv.lock`（提交 747e218，强制加入 git）跑 `uv sync --frozen`，版本与旧环境一致：e2b 2.53.1、anthropic 1.11.0、harbor 0.1.42、nexau 0.3.9（35ee1861）。重新解析出来的那份锁文件备份在 `tangxj/src/uv.lock.orion-resolved` |
| 密钥 | `Harness-Evolve/.env`：已放入 |

代码和配置里旧的 `/scratch/users/<old_user>/...` 路径已经按上表替换（scripts、pbs、configs、agents 和根目录，共 136 个文件）。`docs/`、`experiments/`、`reports/` 里的旧路径是历史记录，没有改。仍然指向旧路径的只有 Terminal-Bench 线的 `<old_user>/code` 和 χ-Bench 的 `tools`，两者都不在主线上。

## Slurm

- 账号 `aicloud-testgroup`，分区 `testqueue`：6 个节点，每个节点 8 × H200，单个作业最长 18 小时。账号里同时有其他人的作业在跑。
- τ³ 作业用 `slurm/tau3_vllm.sbatch`。它包装了原来的 `pbs/tau3_vllm.pbs`，vLLM 参数不变；变量用 `--export=ALL,...` 传入，GPU 数用 `--gres=gpu:<n>` 申请，至少等于配置的 TP。

  ```bash
  sbatch --gres=gpu:2 --export=ALL,PROFILE=qwen38-27b-bf16-tp2,SMOKE=1 slurm/tau3_vllm.sbatch
  ```
- 登录节点（orion-login01）没有 GPU，长时间的 CPU 任务可以放在 tmux 里。

### vLLM 在 H200 上的两处修正（参数本身未改）

- **卸掉了 torchcodec**：PyPI 上的 torchcodec 0.17 是 CUDA 13 构建，和 cu129 的 torch 不匹配，vLLM 导入时会因 OSError 崩溃。纯文本模型用不到它。
- **关闭了 FlashInfer all-reduce**（`VLLM_ALLREDUCE_USE_FLASHINFER=0`，已写进 sbatch）：Hopper 上 TP>1 时 vLLM 默认启用它，而它需要 nvcc 做 JIT 编译，节点上没有 CUDA 工具链。A100 上原本就不走这条路径。

### 冒烟测试（作业 218509，TP2，2026-11-22）

- 通过：工具调用正常，思考预算生效（256 → 255），单流约 100 tok/s。
- 每卡权重 25 GiB，KV 缓存 3,291,790 tokens，262K 上下文可同时跑 12.5 个会话。A100 TP4 是 1.49M tokens，所以分叉作业的并发要按新的 KV 重新算。
- 计算节点能访问 Anthropic。

## 网络（登录节点）

能访问 api.anthropic.com、GitHub、HuggingFace、PyPI、E2B。OpenAI 和 DeepSeek 的 API 端点也有响应，原来在 NSCC 上连不上。

## NexAU 源码

nex-agi/NexAU 对当前的 GitHub 账号不可见。源码来自旧机器的 uv git 缓存，解压在 `/scratch/users/astar/cfar/yux/tangxj/src/nexau-uvcache/db/696b2c3a8ca32f58`。重建项目 `.venv` 时，用环境变量临时把 GitHub 地址改写到这个本地库，不改 pyproject，也不改全局 git 配置：

```bash
export GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0="url.file:///scratch/users/astar/cfar/yux/tangxj/src/nexau-uvcache/db/696b2c3a8ca32f58.insteadOf" GIT_CONFIG_VALUE_0="https://github.com/nex-agi/NexAU.git"
module load uv/0.11.14; uv sync --frozen
```

重建 nexau-host 环境：

```bash
NEXAU_GIT_SRC=/scratch/users/astar/cfar/yux/tangxj/src/nexau-uvcache/db/696b2c3a8ca32f58 scripts/setup_host_executor.sh /scratch/users/astar/cfar/yux/tangxj/envs/nexau-host
```

## 端到端连通性测试（作业 218526）

用 adapter 模式跑 task_001 一次：种子 harness，Haiku 5.5 模拟客户，bm25 检索。结果 1/1 通过，0 个异常，用时 148 s，输出在 `$DATA/benchmarks/tau3-runs/orion-plumbing-1/`。这只说明整条链路能跑通，不算一致性检查。

## 数据迁移（2026-11-22）

- 压缩包 `xfer_A.tar.gz`（481 MB）、`xfer_B.tar.gz`（722 MB）和 NexAU 压缩包都放在 `/home/users/astar/cfar/yux/scratch/tangxj/`，三个都通过了 `SHA256SUMS` 校验。解压时没有覆盖任何已有文件。
- 复现检查：在新服务器上重跑 `scripts/tau3/c_valid_failures.py`，输出和旧机器的结果逐字节相同。
- 从旧前缀分叉（DQ、T1、来源实验这类）需要的其他 tau3-runs 子目录没有搬。这类实验建议在新服务器上重新生成前缀，避免 A100 和 H200 混用。

## 还缺的

1. ~~一致性检查~~ 已完成（2026-11-22，Slurm 218648）。判定为**一致**：35 道题 × 4 次，旧 49/140，新 52/140，Δ +2.1pp，置换 p = 0.72；异常、步数和 token 分布都没有偏移。所以旧机器上的 h0 数据可以沿用，但只能排除约 10pp 以上的偏差。详见 `docs/orion_consistency_prereg.md` §5。

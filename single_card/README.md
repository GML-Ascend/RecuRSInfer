# 单卡版 vLLM-Ascend 请求调度优化（独立版）

> **Standalone Single-Card Edition — not integrated with RecuRSInfer.**
>
> 本目录是我们在 **单卡 Ascend 910B（32GB HBM）** 上完成的 vLLM-Ascend 请求调度优化版本，**仅作为单卡验证版本独立保存，不参与 RecuRSInfer 上游代码合并**，方便单独查看、复现与后续评估。它**没有**与 RecuRSInfer 的 `ReplayScheduler` / `serve.sh` / 经验库与高斯过程推荐流程做适配，也**没有修改** RecuRSInfer 上游已有代码路径。

## 1. 版本定位与实验环境

| 项 | 单卡独立版（本目录） |
|---|---|
| 运行环境 | GitCode Notebook 免费资源，**1×Ascend 910B / 32GB HBM** / 16 vCPU / 64GB RAM |
| 软件栈 | CANN 9.2.1 + NNAL/ATB 9.2.1；vLLM 0.34.0；vllm-ascend `397f70e`（`GML-Ascend/vllm-ascend` 的 `perf/glm53-p0-mrv2-sched-opt` 分支快照）；torch 2.10.0 / torch_npu 2.10.0.post7 |
| 代理模型 | **Qwen3-4B BF16**（HBM 峰值约 30.5GB / 32GB） |
| 目标模型 | Qwen4-35B-A3B / GLM-5.3-Flash：BF16 权重约 70GB，超过 32GB HBM 约 2.2 倍，当前单卡无法加载；本版先用 Qwen3-4B 代理验证调度机制 |
| 接入方式 | 公共仓库零修改；通过 `PYTHONPATH=.../overlay` + `--scheduler-cls sched_overlay.adaptive_scheduler.AdaptiveFairScheduler` 注入个人 overlay |
| 服务参数 | `--dtype bfloat16 --max-model-len 4608 --gpu-memory-utilization 0.90 --max-num-seqs 32 --max-num-batched-tokens 8192 --no-enable-prefix-caching --enforce-eager --disable-log-requests` |
| 基类 | `vllm.v1.core.sched.async_scheduler.AsyncScheduler`（必须保持 async scheduling；同步 `Scheduler` 会使吞吐约减半） |

> 与 RecuRSInfer 的官方环境不同（后者面向 2×64GiB 910B3 + Qwen3.6-35B-A3B TP=2）。本版**不声称**可直接替换 RecuRSInfer 的调度器，仅提交我们实际验证过的单卡版本与数据。

## 2. 目录结构

```text
single_card/
├── README.md
├── overlay/sched_overlay/
│   ├── __init__.py
│   └── adaptive_scheduler.py          # R69 单卡 overlay（核心实现，含全部 SCHED_* 开关）
├── bench/
│   ├── bench_client.py                # 并发请求 benchmark 客户端
│   ├── gen_dataset.py                 # 基础 short / long / mixed 数据集
│   └── gen_dataset_mid_20261218.py    # 中间长度与边界比例数据集
├── scripts/
│   ├── run_experiments.py             # 启动 vLLM 服务 + 跑实验计划
│   ├── setup_notebook_r15.sh          # Notebook 环境重建脚本
│   ├── setup_resume_r15.sh            # 会话恢复脚本
│   └── dl_model.py                    # 模型下载辅助
├── plans/                             # 四篇论文原型与后期复核对应的 plan JSON
├── docs/
│   ├── 01_EWSJF.md
│   ├── 02_Aging_APC.md
│   ├── 03_PPAS.md
│   ├── 04_VelServe.md
│   ├── 05_SINGLE_CARD_DERIVED.md      # 单卡场景下派生出的软准入/反向 aging 释放等
│   └── 06_ENV_VARS.md
├── results/
│   ├── results_week1_summary.csv      # 第1周 baseline / srf_cap 汇总（25 行）
│   ├── results_week2_r1_r66.csv       # R1–R66 累计原始结果（1891 行）
│   ├── results_r67_r69_all.csv        # R67–R69 综合复核结果（112 行）
│   ├── R67_R69_summary.md             # R67–R69 量化摘要
│   └── README.md
└── references/PAPERS.md               # 四篇论文链接与映射说明（不重复分发 PDF）
```

## 3. 推荐启动配置（当前默认）

推荐默认配置名为 **`admit_max1_thr1024_tb2048`**（A 级）：

```bash
export SCHED_SRF_ENABLED=1
export SCHED_SRF_THRESHOLD=1024
export SCHED_SRF_LONG_MAX_WAIT_MS=2000
export SCHED_DYNAMIC_CAP=1
export SCHED_CAP_INIT=1024
export SCHED_CAP_MIN=256
export SCHED_CAP_MAX=2048
export SCHED_TARGET_TBT_MS=0
export SCHED_TOKEN_BUDGET=2048
export SCHED_LONG_ADMIT_ENABLED=1
export SCHED_LONG_ADMIT_MAX=1
export SCHED_LONG_ADMIT_THRESHOLD=1024

export PYTHONPATH=/path/to/single_card/overlay:$PYTHONPATH

vllm serve /path/to/Qwen3-4B \
  --served-model-name qwen3-4b \
  --dtype bfloat16 \
  --max-model-len 4608 \
  --gpu-memory-utilization 0.90 \
  --max-num-seqs 32 \
  --max-num-batched-tokens 8192 \
  --no-enable-prefix-caching \
  --enforce-eager \
  --disable-log-requests \
  --scheduler-cls sched_overlay.adaptive_scheduler.AdaptiveFairScheduler
```

保守回退配置：`srf_cap_tb2048`（关闭 `SCHED_LONG_ADMIT_ENABLED`，其余相同）。所有机制均可通过环境变量单独开关；未列出的 `SCHED_*` 默认关闭，详见 `docs/06_ENV_VARS.md`。

## 4. 四篇论文的落点与实验结论

| 论文 | 代码落点 | 核心思想 | 单卡实验结论 |
|---|---|---|---|
| **EWSJF**（arXiv:2601.21758） | `EWSJFRequestQueue`；`SCHED_EWSJF_*` | 归一化 urgency/fairness 评分队列，按 score 取最大 | R25 两权重点均 C 级：mixed c32 短 P95 约 -13%，但 mixed c16 / 1:4 短 TTFT 均值 +39% / +64%，且纯 short/long 吞吐回退；保留为实验原型，默认关闭 |
| **Aging+APC**（arXiv:2606.09061） | `AgingRequestQueue`；`SCHED_AGING_*` | 连续 aging 优先级 `K_i = -alpha*a_i - beta*remaining_prompt_i`，无硬阈值 | R11/R23/R24 跨会话稳定降低 mixed c32 短 TTFT mean 约 -21%~-23%、P95 约 -38%~-40%；但吞吐收益不稳定且纯 short/long 有回退，判 B 级，作为短时延优先候选 |
| **P-PAS / P-PAS+**（arXiv:2608.15171） | `_ppas_pressure()`、`SCHED_PPAS_*` | 压力态用 `Bcap`、非压力态用 `Bmax`；P-PAS+ 增加大 prefill 与多 decode 重叠判定 | `ppas_bcap1024_srf` 相对 `srf_cap_tb2048` 在 mixed c32 吞吐 +2.07%~+3.26%、TPOT mean -9.1%~-10.2%，但总 TTFT P95 +10.1%~+11.1%、短 TTFT P95 +21.8%~+22.0%；作为吞吐/TPOT 优先的 B 级备选 |
| **VelServe**（arXiv:2611.18392） | `SCHED_VELSERVE_*`；`SCHED_PPAS_VELSERVE_COMBO` | 尾部延迟（P95）校准的 token budget：超过目标收缩、有余量扩张；也可与 P-PAS+ 组合决定“收缩到多少” | R20 `velserve_tail120_min1536` 在混合负载降低 TPOT 均值约 1.8%~2.7%，但 mixed c32 短 P95 +21.0%；R22 组合收益弱于单独 P-PAS+；均 C 级，保留为组件候选 |

> 另：overlay 中还保留了一个 **SLOWeave 风格的 deadline-aware prefill chunk 原型**（`SCHED_DEADLINE_CHUNK`，默认关闭），属于后续探索，不属于上述四篇论文的核心提交内容。

## 5. 单卡版本的关键量化结果

### 5.1 第 1 周：`srf_cap`（SRF 队列 + 动态 prefill cap）

数据源：`results/results_week1_summary.csv` 中的 `baseline_rerun` 与 `srf_cap` 行。

| 负载 | 吞吐 tok/s（baseline → srf_cap） | 总 TTFT mean/P95（ms） | 短 TTFT mean/P95（ms） | waiting_max |
|---|---:|---:|---:|---:|
| mixed c16 | 171.29 → 174.90（+2.1%） | 1663.2/2318.0 → 1500.1/2271.2 | 1998.9/2332.9 → 1288.9/1666.4 | 11 → 4 |
| mixed c32 | 287.29 → 286.71（-0.2%，持平） | 2373.8/4639.2 → 2202.6/4156.2 | 2634.5/4639.4 → 1308.6/1526.8 | 27 → 13 |

### 5.2 第 2 周：`srf_cap + SCHED_TOKEN_BUDGET=2048`

| 配置（新会话 fresh 对照） | mixed c16 吞吐 | mixed c32 吞吐 | mixed c32 总 TTFT P95 | mixed c32 短 TTFT mean | mixed c32 TPOT mean | short c16 吞吐 | long c8 吞吐 |
|---|---:|---:|---:|---:|---:|---:|---:|
| baseline | 168.63 | 280.79 | 4.6408 s | 2.6352 s | 0.0952 s | 194.81 | 85.43 |
| `srf_cap + tb2048` | 174.69（+3.59%） | 295.43（+5.22%） | 4.3732 s（-5.77%） | 1.1700 s（-55.60%） | 0.0890 s（-6.51%） | 206.52（+6.01%） | 89.11（+4.31%） |
| `srf_cap + tb1024` | 177.97（+5.54%） | 300.47（+7.00%） | 4.8412 s（+4.32%） | 1.3340 s（-49.38%） | 0.0805 s（-15.44%） | 206.94（+6.23%） | 91.75（+7.40%） |

### 5.3 R27–R69 后续迭代（摘要）

- **R27 软准入默认 `admit_max1_thr1024_tb2048`**：相对 `srf_cap_tb2048`，mixed c32 短 TTFT mean 约 -21%、P95 约 -39%、总 TTFT mean -6%，吞吐至少中性；跨会话复现。
- **R60–R64 反向 aging 释放**：当最早等待长请求超过 2500ms 时，将 cap 释放到 2048、token budget 释放到 2560，改善 mixed c32 的 TTFT 尾部；标准混合场景收益稳健，但 burst 场景存在回退。
- **R67 阈值扫描**：2500ms 为甜点；mixed c32 总 TTFT mean/P95 -0.99%/-1.31%，吞吐 -0.66%。
- **R68 消融**：仅释放 budget（2560）无效（总 TTFT P95 +1.62%），必须 cap+budget 协同。
- **R69 两阶段释放**：stage1 1500ms/2304 + stage2 2500ms/2048/2560；mixed c32 总 TTFT P95 -3.01%、E2E P95 -2.01%、吞吐 +0.47%，但 burst mixed24 回退（总 TTFT P95 +4.50%），判 B 级，不替代默认。
- **结论**：跨会话/跨负载结果显示共享 Notebook 存在约 2%–4% 吞吐漂移，TTFT 配对比吞吐更可靠；当前稳健默认仍为 `admit_max1_thr1024_tb2048`。

## 6. 复现方式

1. 在 NPU 环境按 `scripts/setup_notebook_r15.sh` 恢复依赖（或复用已有 vLLM 0.34.0 + vllm-ascend `397f70e` 环境）。
2. 生成数据集：`python bench/gen_dataset.py --model /path/to/Qwen3-4B --out-dir data`；边界负载用 `bench/gen_dataset_mid_20261218.py`。
3. 运行计划：
   ```bash
   python scripts/run_experiments.py \
     --plan plans/plan_week2_r14_ab2.json \
     --results-dir results/run_r14 \
     --model-path /path/to/Qwen3-4B \
     --data-dir data \
     --overlay-dir "$PWD/overlay" \
     --bench "$PWD/bench/bench_client.py"
   ```
   注：`run_experiments.py` 保留了原 Notebook 默认路径（`/opt/atomgit/...`），在其它环境请显式传入 `--model-path/--data-dir/--overlay-dir/--bench`。
4. 原始结果与汇总见 `results/`；R67–R69 复现细节见 `results/R67_R69_summary.md` 与 `plans/plan_week2_r68_budget_only.json`、`plans/plan_week2_r69_two_stage_release.json`。

## 7. 局限与边界

- 仅在 **1×Ascend 910B 32GB + Qwen3-4B BF16 代理模型**上验证；未在 Qwen4-35B-A3B / GLM-5.3-Flash 上运行（单卡 HBM 不足）。
- 未做 RecuRSInfer 适配：RecuRSInfer 使用同步 `ReplayScheduler` + `active.json/decision.json` 外部策略与双卡 TP=2；本版直接继承 `AsyncScheduler`，通过 `SCHED_*` 环境变量控制。
- 所有负结果（EWSJF、Aging+APC 全局替代、VelServe 单独使用、简单降低 `max-num-seqs` 等）均保留，避免只报告正向结果。
- 公共 `vllm-ascend` 仓库与分支零修改；本目录不包含任何闭源或未授权代码。
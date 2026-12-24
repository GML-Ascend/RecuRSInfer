# 单卡场景下派生出的调度优化

本文件记录在四篇论文机制基础上、针对单卡 1×910B + Qwen3-4B 代理负载继续迭代得到的机制。全部仅在个人 overlay 中实现，默认关闭或作为可选配置，不改变公共仓库。

## 1. 长请求软准入（R26–R28，当前默认组成部分）

- 开关：`SCHED_LONG_ADMIT_ENABLED=1`、`SCHED_LONG_ADMIT_MAX=1`、`SCHED_LONG_ADMIT_THRESHOLD=1024`。
- 做法：不降低 `--max-num-seqs`（保持 32），而是限制“同时处于 prefill 阶段的长 prompt 请求数”不超过 1；达到上限且 short 队列有请求时，优先放行 short；无 short 等待时保持 work-conserving。
- 特点：通过 monkey-patch SRF 等待队列的 `_select_schedulable_queue` 实现，不改公共仓库。
- 量化（R27 跨会话复现，相对 `srf_cap_tb2048`）：mixed c32 短 TTFT mean 约 -21%、P95 约 -39%、总 TTFT mean 约 -6%，吞吐至少中性（round-balanced +0.8%，趋势校正 +1.1%）；纯 short/long 等价，长请求 TTFT 尾部不退化。
- 推荐配置 `admit_max1_thr1024_tb2048` 已成为单卡版本当前 A 级默认。

## 2. P-PAS+ age-relief / 反向 aging 释放（R31、R60–R65）

- R31：`SCHED_PPAS_AGE_RELIEF=1`，当最老长请求等待超过 `AGE_RELIEF_MS` 时临时提高本步预算，缓解长 TTFT 尾部。
- R60–R64：反向 aging 释放——当 `decode_running_count > 0` 且最老等待长请求等待 `W_t_long >= 2500ms` 时：
  - cap 侧：`SCHED_CAP_AGED_RELEASE_MS=2500`、`SCHED_CAP_AGED_RELEASE_CAP=2048`；
  - budget 侧：`SCHED_BUDGET_AGED_RELEASE_MS=2500`、`SCHED_BUDGET_AGED_RELEASE_VALUE=2560`；
  - 否则保持 cap=1024、budget=2048；`finally` 恢复。
- R65 短队列门控：增加 `SCHED_CAP_AGED_RELEASE_MAX_SHORT` / `SCHED_BUDGET_AGED_RELEASE_MAX_SHORT`， waiting short 数超过阈值时不释放，保护短请求 TTFT。
- 量化：R63/R64 标准 mixed c32 上，D（cap2048+budget2560@2500ms）总 TTFT mean/P95 约 -1.7%/-2.1%、长 TTFT P95 约 -3.3%，吞吐约 -1.0%；R68 消融显示仅释放 budget（2560）会使总 TTFT P95 +1.62%，说明必须 cap+budget 协同。

## 3. 两阶段释放（R69）

- 开关：`SCHED_STAGE1_RELEASE_MS=1500`、`SCHED_STAGE1_RELEASE_BUDGET=2304`，配合 stage2（2500ms / cap2048 / budget2560）。
- 量化：mixed c32 总 TTFT P95 -3.01%、E2E P95 -2.01%、吞吐 +0.47%、TPOT mean 0.00%；但 burst mixed24 总 TTFT P95 +4.50%、TPOT mean/P95 +2.61%/+3.76% 回退，判 B 级场景候选，不升级默认。

## 4. 其他消融与负结果

- `SCHED_LONG_PREFILL_SPLIT*`：双长 prefill 分配 chunk 的消融开关，默认关闭。
- 简单降低 `--max-num-seqs` 至 28/24 会导致吞吐 -20%~-28%、TTFT 尾部大幅恶化，已判无效（R21）。
- `SCHED_DEADLINE_CHUNK`：SLOWeave 风格（arXiv:2609.07883）deadline-aware prefill chunk 原型，默认关闭，不属于四篇核心论文，仅保留在 overlay 中。

## 5. 复现提示

参考计划：`plans/plan_week2_r68_budget_only.json`、`plans/plan_week2_r69_two_stage_release.json`；R1–R66 原始数据见 `results/results_week2_r1_r66.csv`，R67–R69 见 `results/results_r67_r69_all.csv`。
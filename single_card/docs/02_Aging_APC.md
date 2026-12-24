# Aging + APC 连续队列（arXiv:2606.09061）

## 论文对应

- 论文：**Aging + APC**，arXiv:2606.09061（Eq.1/4 连续 aging 优先级）。
- 单卡实现：`overlay/sched_overlay/adaptive_scheduler.py` 中的 `AgingRequestQueue`。
- 默认关闭：`SCHED_AGING_QUEUE=1` 启用；启用时替代 SRF 等待队列（`elif` 分支）。

## 实现细节

不再使用固定 short/long 阈值与 `long_max_wait_ms`，而是对每个等待请求计算连续 aging key，取最大值：

```text
K_i = -alpha * (arrival_time_i - t0) - beta * remaining_prompt_tokens_i
```

等价于 `alpha * age_i - beta * remaining_prompt_i`（共享常数项忽略）。随着等待时间增长，长请求平滑地越过新到达的短请求。

| 环境变量 | 默认值 | 含义 |
|---|---:|---|
| `SCHED_AGING_QUEUE` | 0 | 启用连续 aging 队列 |
| `SCHED_AGING_ALPHA` | 1000 | 等待时间权重 |
| `SCHED_AGING_BETA` | 1.0 | 剩余 prompt token 权重 |

同时实现的还有 APC 相关的基础负载自适应 token budget（`SCHED_TOKEN_BUDGET=2048`），作为 Aging 实验的统一底座；详见 `docs/06_ENV_VARS.md`。

## 实验与量化结果

- 计划：`plans/plan_week2_r11_paper_aging.json`、`plans/plan_week2_r23_aging_fine.json`、`plans/plan_week2_r24_aging_neigh_ab.json`。
- **R11**：`alpha=500/1500/2500, beta=1.0`，mixed c32 短 TTFT mean 约 0.91s，long c8 吞吐略高（90.46–90.74 vs 88.77 tok/s），但 mixed c16 / short 吞吐低于 `srf_cap_tb2048`。
- **R23**：`alpha=1000, beta=1.5` 在 mixed c32 上吞吐 294.06 vs 288.80（+1.82%）、短 TTFT mean/P95 -21.36%/-39.19%，判 A 级候选但未替换默认。
- **R24 跨会话复核**（5 配置 × 6 负载 × 2 轮 = 60 runs）：短 TTFT 收益稳定复现（mixed c32 短 mean -21%~-23%、短 P95 -38%~-40%、总 TTFT P95 约持平），但 mixed c32 吞吐收益未复现；short c16 / long c8 吞吐回退 0.8%~3.9%，1:4 / 1:1 负载相对稳定对照也回退。

## 结论

Aging+APC 是一个可运行的“短请求时延优先”B 级候选，不稳定全面超越 `srf_cap_tb2048`。其价值主要在于验证连续 aging 可以在无硬阈值条件下显著压低 mixed 负载的短 TTFT 尾部；**默认不启用**。
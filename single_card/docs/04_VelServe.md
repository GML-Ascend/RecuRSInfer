# VelServe 尾部校准预算（arXiv:2611.18392）

## 论文对应

- 论文：**VelServe**，arXiv:2611.18392。
- 单卡实现：`overlay/sched_overlay/adaptive_scheduler.py` 中 `SCHED_VELSERVE_*` 代码块与 `SCHED_PPAS_VELSERVE_COMBO` 组合逻辑；此外 `SCHED_HYBRID_SWITCH` 实现了根据长请求等待时间在两种策略间切换的运行时策略选择原型。
- 默认关闭。

## 实现细节

维护一个长度为 `W` 的 decode 迭代延迟滚动窗口（`SCHED_VELSERVE_WINDOW`，默认 128），每 `SCHED_VELSERVE_CALIB_EVERY`（默认 32）个 decode step 计算窗口 P95 延迟 `Q_tail`：

- 若 `Q_tail > T_target`（`SCHED_VELSERVE_TARGET_MS`）：`budget -= shrink`；
- 若 `Q_tail < 0.85 * T_target`：`budget += grow`；
- 预算裁剪到 `[B_min, B_max]`；
- 当 running 有 decode 且 waiting 非空时，将 `max_num_scheduled_tokens` 设为该预算，调度结束恢复。

P-PAS+ 组合模式：`SCHED_PPAS_VELSERVE_COMBO=1` 时，P-PAS+ 判断压力态，压力态预算改用 VelServe 的 `B_VS(t)`（“P-PAS 决定何时收缩，VelServe 决定收缩到多少”）。

| 环境变量 | 默认值 | 含义 |
|---|---:|---|
| `SCHED_VELSERVE_ENABLED` | 0 | 启用 VelServe 尾部校准预算 |
| `SCHED_VELSERVE_TARGET_MS` | 140 | 目标迭代延迟（ms） |
| `SCHED_VELSERVE_MIN_BUDGET` | 1024 | 预算下界 |
| `SCHED_VELSERVE_MAX_BUDGET` | 2048 | 预算上界 |
| `SCHED_VELSERVE_WINDOW` | 128 | 延迟滚动窗口长度 |
| `SCHED_VELSERVE_CALIB_EVERY` | 32 | 每多少个 decode step 校准一次 |
| `SCHED_VELSERVE_SHRINK` | 128 | 超目标时收缩步长 |
| `SCHED_VELSERVE_GROW` | 64 | 有余量时扩张步长 |
| `SCHED_VELSERVE_INIT_BUDGET` | = MAX | 初始预算 |
| `SCHED_PPAS_VELSERVE_COMBO` | 0 | 与 P-PAS+ 组合 |
| `SCHED_HYBRID_SWITCH` | 0 | 运行时策略切换原型（最老长请求等待超过阈值时切到 relief 预算） |
| `SCHED_HYBRID_LONG_WAIT_MS` | 1000 | 策略切换等待阈值（ms） |
| `SCHED_HYBRID_RELIEF_BUDGET` | 2048 | 切换后的预算 |

## 实验与量化结果

- 计划：`plans/plan_week2_r20_velserve_tail.json`（R20，36 runs）。
- 对照 A：`srf_cap_tb2048`；候选 B：`velserve_tail120_min1536`（target=120ms，B∈[1536,2048]，shrink=64，grow=32）；候选 C：`velserve_tail100_min1024`（target=100ms，B∈[1024,2048]，shrink=128，grow=64）。
- **B（tail120/min1536）相对控制**：mixed c16/c32、1:4、1:1 吞吐 +1.32%/+0.12%/+1.04%/+0.03%；TPOT mean -1.83%/-2.66%/-1.79%/-2.71%，TPOT P95 -2.24%/-4.19%/-2.56%/-4.59%，E2E P95 -2.90%/-0.98%/-1.26%/-0.57%；但 mixed c32 总 TTFT P95 +4.75%、短 TTFT P95 +21.04%，short c16 吞吐 -0.91%、long c8 -1.02%。
- **C（tail100/min1024）**：mixed c32 TPOT mean -7.33%、P95 -9.21%，但总 TTFT P95 +12.60%、短 TTFT P95 +29.98%、long TTFT P95 +13.81%，退化更大。
- **R22 P-PAS+ × VelServe**：组合相对 `srf_cap_tb2048` 吞吐 -0.99%~-2.34%，mixed c32 总 TTFT P95 +5.24%、短 P95 +47.82%，未达晋级门槛。

## 结论

VelServe 尾部校准可以在混合负载降低 TPOT/E2E 抖动，但会放大 TTFT 尾部，单独或与 P-PAS+ 简单组合均判为 C 级；保留为组件候选，供后续与门控/软准入组合时参考。**默认不启用。**
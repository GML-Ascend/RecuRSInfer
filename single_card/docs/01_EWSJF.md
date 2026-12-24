# EWSJF 队列（EWSJF，arXiv:2601.21758）

## 论文对应

- 论文：**EWSJF**，arXiv:2601.21758。
- 单卡实现：`overlay/sched_overlay/adaptive_scheduler.py` 中的 `EWSJFRequestQueue`。
- 默认关闭：需要 `SCHED_EWSJF_QUEUE=1` 显式启用。

## 实现细节

代码使用短/长两队列按 prompt 长度阈值（`SCHED_EWSJF_THRESHOLD`，默认 1024）划分请求，并把 prompt 成本按 1024 token 归一化：

```text
cost_units = max(0.25, prompt_tokens / 1024)
C_s        = wait_seconds / cost_units
q_f        = q_short (short) 或 q_long (long)
score      = q_f * (w_base + w_urgency * C_s + w_fairness * log1p(cost_units))
```

取 score 最大的请求先出队；同分保持插入顺序。所有权重可调：

| 环境变量 | 默认值 | 含义 |
|---|---:|---|
| `SCHED_EWSJF_QUEUE` | 0 | 是否启用 EWSJF 队列 |
| `SCHED_EWSJF_THRESHOLD` | 1024 | short/long 划分阈值 |
| `SCHED_EWSJF_W_BASE` | 1.0 | 基础权重 |
| `SCHED_EWSJF_W_URGENCY` | 2.0 | 等待成本权重 |
| `SCHED_EWSJF_W_FAIRNESS` | 0.5 | 成本公平项权重 |
| `SCHED_EWSJF_Q_SHORT` | 1.2 | 短队列因子 |
| `SCHED_EWSJF_Q_LONG` | 1.0 | 长队列因子 |

## 实验与量化结果

- 计划：`plans/plan_week2_r25_ewsjf_queue_ab.json`（R25，36 runs，两轮交错）。
- 对照 A：`srf_cap_tb2048`；候选 B：`w_urgency=2.0, w_fairness=0.5`；候选 C：`w_urgency=4.0, w_fairness=1.0`。
- 相对两轮对照均值：

| 配置 | mixed c32 吞吐 | mixed c32 短 TTFT mean | mixed c32 短 TTFT P95 | mixed c16 短 TTFT mean | mixed_1_4 短 TTFT mean | 判定 |
|---|---:|---:|---:|---:|---:|---|
| B `u2_f05` | +0.26% | +10.40% | -13.25% | +39.34% | +64.02% | C 级 |
| C `u4_f10` | -2.26% | +13.08% | -13.36% | +39.49% | +63.33% | C 级 |

## 结论

EWSJF 归一化评分会削弱硬阈值 SRF 对短请求的保护：长请求等待约 0.4–2s 后即可快速 overtake 短请求，导致 mixed c16 / 1:4 的短 TTFT 均值大幅回退。仅 mixed c32 短 TTFT P95 有约 -13% 的局部收益，不足以抵消吞吐与短/长纯负载损失。**保留为实验原型，不替代默认 `admit_max1_thr1024_tb2048`。**
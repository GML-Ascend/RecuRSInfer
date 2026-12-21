# 四篇论文调度优化（可选开关，默认关闭）

本仓库在原生 `ReplayScheduler` / `Feedback` 之外，提供四组**默认关闭**的论文启发式调度策略。它们不改变原有默认行为；只有显式设置对应 `RSI_*` 环境变量才会生效。单卡 910B + Qwen3-4B 的完整实验包、脚本、历史结果与复现说明独立放在仓库根目录的 `single_card/`，不纳入上游合并范围。

## 总览

| 论文 | 开关 | 作用位置 | 默认 |
|---|---|---|---|
| EWSJF（arXiv:2601.21758） | `RSI_EWSJF_ENABLE=1` | 等待队列排序（`planner` 为空时） | 关闭 |
| Aging+APC（arXiv:2606.09061） | `RSI_AGING_ENABLE=1` | 等待队列排序（`planner` 为空时） | 关闭 |
| P-PAS / P-PAS+（arXiv:2608.15171） | `RSI_PPAS_ENABLE=1` | 每步 token budget 收紧 | 关闭 |
| VelServe（arXiv:2611.18392） | `RSI_VELSERVE_ENABLE=1` | 基于迭代 P95 延迟的 token budget 校准 | 关闭 |

> 说明：本仓库的 `ReplayScheduler` 默认使用同步 vLLM `Scheduler` 和 `active.json` 策略；上述开关只是可选增强，不需要修改 `serve.sh` 或已有 policy 字段。若 `planner` 为 `experience` / `frozen`，等待队列顺序由 `Feedback.decide` 管理，EWSJF / Aging 排序会被跳过；P-PAS+ / VelServe 的预算收紧仍可叠加使用。

## 1. EWSJF（arXiv:2601.21758）

实现文件：`recursinfer/strategies/ewsjf.py`。

启用后，在 `planner` 为空（原生 FCFS 等待队列路径）时，每步调度前按以下分数从大到小重排等待队列：

```text
cost_units = max(0.25, prompt_tokens / 1024)
C_s        = wait_seconds / cost_units
q_f        = q_short (prompt_tokens <= threshold) 或 q_long
score      = q_f * (w_base + w_urgency * C_s + w_fairness * log1p(cost_units))
```

等待时间从请求首次进入 `ReplayScheduler.waiting` 开始计算，跨多次 `schedule()` 累计。

| 环境变量 | 默认值 | 说明 |
|---|---:|---|
| `RSI_EWSJF_ENABLE` | 0 | 是否启用 EWSJF 队列排序 |
| `RSI_EWSJF_THRESHOLD` | 1024 | short / long 划分阈值（prompt tokens） |
| `RSI_EWSJF_W_BASE` | 1.0 | 基础权重 |
| `RSI_EWSJF_W_URGENCY` | 2.0 | 等待紧急度权重 |
| `RSI_EWSJF_W_FAIRNESS` | 0.5 | 成本公平项权重 |
| `RSI_EWSJF_Q_SHORT` | 1.2 | 短请求队列因子 |
| `RSI_EWSJF_Q_LONG` | 1.0 | 长请求队列因子 |

单卡实验结论（详见 `single_card/docs/01_EWSJF.md` 与 `results/results_week2_r1_r66.csv` 中 R25）：完整 EWSJF 评分在 1×910B + Qwen3-4B 饱和混合负载上容易让长请求较快 overtake 短请求，mixed c16 / 1:4 短 TTFT 均值回退明显，判为 C 级实验原型，默认不启用。

## 2. Aging+APC（arXiv:2606.09061）

实现文件：`recursinfer/strategies/aging.py`。

启用后，等待队列按连续 aging 优先级从大到小排序：

```text
K_i = alpha * wait_seconds - beta * remaining_prompt_tokens
```

其中 `remaining_prompt_tokens = max(0, num_tokens - num_computed_tokens)`，等待时间从请求首次进入 `ReplayScheduler.waiting` 开始累计。等待越久 key 越大，剩余工作越少 key 越大；不再依赖硬阈值或 `long_max_wait_ms` 超时。

| 环境变量 | 默认值 | 说明 |
|---|---:|---|
| `RSI_AGING_ENABLE` | 0 | 是否启用 Aging+APC 连续优先级排序 |
| `RSI_AGING_ALPHA` | 1000.0 | 等待时间权重（每秒） |
| `RSI_AGING_BETA` | 1.0 | 剩余 prompt token 权重 |

若同时设置 `RSI_EWSJF_ENABLE=1` 与 `RSI_AGING_ENABLE=1`，当前实现优先使用 EWSJF 排序；建议只开启一个。

单卡实验结论（详见 `single_card/docs/02_Aging_APC.md`）：R11/R23/R24 跨会话复核显示 mixed c32 短 TTFT mean 可稳定降低约 21%~23%、短 P95 约 38%~40%，但吞吐收益不稳定且纯 short/long 负载有回退，判为 B 级“短请求时延优先”候选，默认不启用。

## 3. P-PAS / P-PAS+（arXiv:2608.15171）

实现文件：`recursinfer/strategies/ppas.py`。

启用后，每步在 `scheduling_limits()` 得到 policy 上界后，根据当前 running / waiting 状态选择本步实际 token budget。该实现**只收紧、不超过当前 policy budget**，因此不改变 `Policy` 字段与 engine receipt 校验规则。

```text
N_p = running_prefill_count + waiting_count
N_d = running_decode_count
pressure = (N_p >= Nth and N_d > 0)
           or (running_prefill_count == 1 and N_d >= Nd_large
               and max_remaining_prompt >= Tlarge)

pressure -> Bcap；否则 -> Bmax
若 LONG_RELIEF 开启且 pressure 且等待队列无短请求 -> RELIEF_BMAX
最终 budget = min(policy_budget, candidate)
```

| 环境变量 | 默认值 | 说明 |
|---|---:|---|
| `RSI_PPAS_ENABLE` | 0 | 是否启用 P-PAS+ 压力预算 |
| `RSI_PPAS_BMAX` | 4096 | 非压力态候选预算 |
| `RSI_PPAS_BCAP` | 2048 | 压力态候选预算（单卡实验常用 1024/1536） |
| `RSI_PPAS_NTH` | 2 | `N_p` 压力阈值 |
| `RSI_PPAS_ND_LARGE` | 2 | 大 prefill 重叠 decode 数阈值 |
| `RSI_PPAS_TLARGE` | 2048 | 大 prefill 剩余 prompt token 阈值 |
| `RSI_PPAS_LONG_RELIEF` | 0 | 压力态且无短请求等待时放宽到 `RELIEF_BMAX` |
| `RSI_PPAS_RELIEF_BMAX` | 4096 | long-relief 候选预算 |
| `RSI_PPAS_SHORT_THRESHOLD` | 1024 | long-relief 判定短请求的 prompt token 阈值 |

说明：当 `planner` 为 `experience` / `frozen` 时，`Feedback.decide` 仍按原 policy 的 `action["budget"]` 做准入预测；P-PAS+ 仅收紧实际 `max_num_scheduled_tokens`。若需完全一致的联合规划，可在 `single_card/` 的独立 overlay 中参考更完整的单卡版本。

单卡实验结论（详见 `single_card/docs/03_PPAS.md`）：`ppas_bcap1024_srf` 相对 `srf_cap_tb2048` 在 mixed c32 上吞吐 +2.07%~+3.26%、TPOT mean -9.1%~-10.2%，但总 TTFT P95 +10.1%~+11.1%，判为 B 级吞吐/TPOT 优先候选，默认不启用。
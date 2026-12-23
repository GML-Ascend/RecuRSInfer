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

实现文件：`recursinfer/level2/scheduling/strategies/ewsjf.py`。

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

实现文件：`recursinfer/level2/scheduling/strategies/aging.py`。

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

实现文件：`recursinfer/level2/scheduling/strategies/ppas.py`。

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

说明：当 `planner` 为 `experience` / `frozen` 时，`Feedback.decide` 仍按原 policy 的 `action["budget"]` 做准入预测；P-PAS+ 仅收紧实际 `max_num_scheduled_tokens`。`step` 事件的 `action` 保留原 policy 动作，新增 `effective_budget` 记录实际生效预算，便于审计与规划对照。若需完全一致的联合规划，可在 `single_card/` 的独立 overlay 中参考更完整的单卡版本。

单卡实验结论（详见 `single_card/docs/03_PPAS.md`）：`ppas_bcap1024_srf` 相对 `srf_cap_tb2048` 在 mixed c32 上吞吐 +2.07%~+3.26%、TPOT mean -9.1%~-10.2%，但总 TTFT P95 +10.1%~+11.1%，判为 B 级吞吐/TPOT 优先候选，默认不启用。

## 4. VelServe（arXiv:2611.18392）

实现文件：`recursinfer/level2/scheduling/strategies/velserve.py`。

启用后，`ReplayScheduler` 记录每个含 decode running 请求的调度步耗时，维护最近 `WINDOW` 步延迟窗口；每 `CALIB_EVERY` 个观测计算窗口 P95（`tail_ms`）：

- `tail_ms > TARGET_MS`：`current_budget -= SHRINK`
- `tail_ms < 0.85 * TARGET_MS`：`current_budget += GROW`
- 预算始终限制在 `[MIN_BUDGET, MAX_BUDGET]`，并与当前 policy budget 取 `min` 后生效（不突破 policy 上界与 receipt 校验）。

与 P-PAS+ 组合：设置 `RSI_PPAS_VELSERVE_COMBO=1` 且同时启用两者时，压力态预算改用 VelServe 校准值（“P-PAS 决定何时收缩，VelServe 决定收缩到多少”）；非压力态仍按原 P-PAS+ / policy 逻辑。

| 环境变量 | 默认值 | 说明 |
|---|---:|---|
| `RSI_VELSERVE_ENABLE` | 0 | 是否启用 VelServe 尾部校准预算 |
| `RSI_VELSERVE_TARGET_MS` | 140.0 | 目标迭代延迟（ms） |
| `RSI_VELSERVE_MIN_BUDGET` | 1024 | 预算下界 |
| `RSI_VELSERVE_MAX_BUDGET` | 2048 | 预算上界 |
| `RSI_VELSERVE_WINDOW` | 128 | 延迟滚动窗口长度（最小 8） |
| `RSI_VELSERVE_CALIB_EVERY` | 32 | 每多少个观测校准一次 |
| `RSI_VELSERVE_SHRINK` | 128 | 超目标时预算收缩步长 |
| `RSI_VELSERVE_GROW` | 64 | 低于 0.85 目标时预算增长步长 |
| `RSI_VELSERVE_INIT_BUDGET` | 未设置时取 `MAX_BUDGET`（默认 2048） | 初始预算（限制在上下界内） |
| `RSI_PPAS_VELSERVE_COMBO` | 0 | 与 P-PAS+ 组合时允许 VelServe 驱动压力态预算 |

单卡实验结论（详见 `single_card/docs/04_VelServe.md`）：R20 `velserve_tail120_min1536` 在混合负载降低 TPOT 均值约 1.8%~2.7%，但 mixed c32 短 TTFT P95 +21.0%；R22 与 P-PAS+ 组合未超过单独 P-PAS+，均判 C 级组件候选，默认不启用。

## 组合与默认行为

- 所有 `RSI_*_ENABLE` 开关默认关闭；默认情况下 `ReplayScheduler` 调度行为与上游一致（`step` 日志额外记录 `effective_budget` 便于审计）。
- 队列排序策略与预算策略可同时开启；但 EWSJF 与 Aging 同时开启时仅 EWSJF 生效（见 `order_strategy_from_env()`）。
- 所有预算类策略只能把 `max_num_scheduled_tokens` 从当前 policy 上界向下收紧，不会突破 `Policy` 校验与 `replay.receipt()` 检查。
- 更完整的单卡 910B + Qwen3-4B 版本（含 aged-release、两阶段释放、软准入等后续迭代、历史 CSV 与复现脚本）位于 `single_card/`，仅作独立参考与复现，不参与上游代码合并。
# 请求处理与调度

[L2-SCHED · 分工表](../../../docs/TEAM.md)

已有排序、准入、合批、等待决策以及与 L2-KV（PR #6）的闭环跨层桥接。向引擎适配层返回动作，不直接分配 KV 块。

## 模块架构

- `admission.py`：排序与准入（`optimize`），消费 `effective_prefill_tokens`、`shared_peak_blocks`、`cow_guard` 与 JSON 自包含的 `HybridKVAdmissionGuard` 配置。
- `feedback.py`：时延与 KV 生命周期反馈、合批/等待决策（`Feedback`），支持 `slots`/`slack`/`slack_due`/`promote`/`lookahead`/`kv_reserve`/`rank="lpm"`/`tail_guard`/`kv_throttle`。
- `limits.py`：引擎上限表（`scheduling_limits`），消费 PR #6 `KVPrefixController.scheduling_limits_hint()` 并实施 910C ACLGraph `>= 4096` 下界。
- `prefix_tree.py`：128-token 滚动哈希压缩前缀树（零重复扣块增量分解）、4-bit Count-Min TinyLFU 草图、Dual-EMA 两阶段驻留索引、共享分叉点检测与前缀亲和合批聚类器。
- `hybrid_guard.py`：Qwen4 6-Group（`1×Ring + Attn 1152 + 4×Mamba 12288`）混合 KV 准入护栏、共享前缀减块准入、动态子块 CoW 护栏与 ACLGraph 混批卡顿预测器。
- `aimd.py`：闭环 AIMD 自适应余量控制器（含 P95 预测误差追踪与 `snapshot`/`restore`）、迟滞分段线性 LES `expert_miss_rate` 限流器与 ACLGraph 步模式守卫。
- `joint_policy.py`：`L2-KV × L2-SCHED` 联合策略空间、910C ACLGraph `< 4096` 自动剪枝、多目标帕累托前沿提取、联合评分器与紧池/宽池自动校准器。
- `kv_bridge.py`：闭环运行期编排器（`KVBridge`、`KVBridgeConfig`、`KVBridgeTelemetry`），默认关闭（`RSI_KV_BRIDGE=0`），支持引擎 APC 开关自动探测与紧池 planner 水位封顶。
- `audit.py`：10 条形式化运行期不变量审计器（`audit_engine_events` / `audit_engine_jsonl`）与配对统计 A/B 引擎（Bootstrap 95% CI、双侧符号检验、Wilcoxon 秩和、Cohen's d 与 SHA-256 溯源）。
- `simulator.py`：内置无外部依赖的 Qwen4 6-Group 混合 KV 离散事件仿真器。
- `strategies/`：四篇论文的可选调度策略（EWSJF / Aging / PPAS / VelServe），已补齐有效 Prefill 感知与 `RSI_ACLGRAPH_BUDGET_FLOOR` 下界保护。

## 可选动作键（缺省不生效；不含这些键的动作与旧回放逐位保持不变）

- `slots >= 2`：KV 槽位门控合批；高前缀命中批次按有效未缓存比例缩放合批代价。
- `slack > 0` / `slack_due > 0`（ms）：TTFT 到期让路与 WISP 式有效 Prefill 感知 LST 阈值。
- `promote`（1/2）：Nuska 式分级 defer-and-promote 排序。
- `lookahead > 0`：PKAS 式 drain 尾部前瞻。
- `kv_reserve`（blocks）：`free_slots` 额外保留余量。
- `rank="lpm"`：Dual-EMA 热度加权的最长前缀匹配排队 + 前缀亲和聚类，可与 `slack`/`slack_due`/`promote` 叠加。
- `tail_guard > 0`（tokens）：接入 `tail_guarded_remaining`，防止长链 `support == 0` 退化误阻塞。

## 测试矩阵

`tests/test_feedback.py`、`tests/test_l2_sched_paper_strategies.py`、`tests/test_l2_sched_admission.py`、`tests/test_l2_sched_coalesce.py`、`tests/test_l2_sched_order.py`、`tests/test_l2_sched_prefix_tree.py`、`tests/test_l2_sched_hybrid_guard.py`、`tests/test_l2_sched_aimd.py`、`tests/test_l2_sched_joint_policy.py`、`tests/test_l2_sched_kv_bridge.py`、`tests/test_l2_sched_audit_sim.py`。

## 昇腾 910C 真机验证（`Qwen4-35B-A3B`，A3 1NPU，`KV_BLOCKS=56`，`MAX_NUM_BATCHED_TOKENS=8192`）

- **`round-Q04`（仅 `L2-SCHED`）**：`ep101` 8/8 门全过（`164.82 tok/s`，+9.73% vs native，+21.0% vs frozen，0 抢占）；`ep102`/`ep103` 相对 frozen 24/24 批胜（+20.85%~+21.74%），但 `ep102` 存在 `train=2 / cold=2` 次 KV 边缘抢占。
- **联合 `L2-KV × L2-SCHED`（`ep102`，合并 PR #6）**：
  - 未校准 Run 1（水位均 15.4 / 峰 33 块，与 `optimize()` 双重扣减）：`128.88 tok/s`，抢占 `0 / 0`；
  - **校准后 Run 2**（planner 水位上限 `0.08` + `HybridKVAdmissionGuard` + `AIMD` + APC 自动探测 + `ACLGraph >= 4096`）：**`163.84 tok/s`**（`cold 163.77`，+27.1% vs Run 1，+4.02% vs native，+20.83% vs frozen），最差 TPOT **`47.9 ms`**（vs native `86.2 ms`，−44.4%），**抢占清零（`0 / 0`）**，`192/192` 全正确，KPI 门 **7/8**（`no_preemption=True`、`adoption=True`），76 波 / 10,448 真机步 **形式化不变量全通过**。
- **联合 `L2-KV × L2-SCHED` APC=ON 专项验证（`TP=2 FULL_DECODE_ONLY ACLGraph + APC ON`，`KV_BLOCKS=84`，`budget=8192`，192-req Multi-Turn Agent，合并 PR #6 `49e8ac3`）**：
  - `native`：`62.80 tok/s`，58 次抢占，TPOT P50 `110.8 ms`，前缀命中 `0.00%`；
  - `sched_only (BRIDGE=0)`：`72.84 tok/s`，0 抢占，SLO `145/192`，`_select` 总耗时 `0.40 s`；
  - `joint_fast_fifo`（按请求记忆化 chunk 哈希 + 紧池防幽灵 `cow_guard` + 实测 `full_guard_defers` + 混合 KV `free_slots()` 修复）：**`72.08 tok/s`**（较修前 `59.31` 反弹 `+21.5%` / `+14.8%` vs native），**0 抢占**，SLO `145/192`，TPOT P50 **`48.4 ms`**（全场最优），TTFT P50 `5,259 ms`，`_select` 总耗时降至 `1.10 s`（**17.3× 加速**），7/7 不变量全过；
  - `joint_fast_lpm`（`rank="lpm"` + `tail_guard=256`）：**`70.78 tok/s`**，**0 抢占**，Mean E2E **`6,563 ms`**（全场最优），真实前缀命中率从 `1.42%` 跃升 **8.2×** 至 **`11.61%`**（sub1k 热命中 `11.41%`），7/7 不变量全过。

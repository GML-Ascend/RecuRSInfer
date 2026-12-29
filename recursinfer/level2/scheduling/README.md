# 请求处理与调度

[L2-SCHED · 分工表](../../../docs/TEAM.md)

已有排序、准入、合批和等待决策。向引擎适配层返回动作，不直接分配 KV 块。

**文件**　`admission.py` 排序与准入（`optimize`）；`feedback.py` 时延与 KV 生命周期反馈、合批/等待决策（`Feedback`）；`limits.py` 引擎上限表；`strategies/` 四篇论文的可选排序策略（EWSJF / Aging / PPAS / VelServe）；`recursinfer/feedback.py` 兼容导出。

**可选动作键（缺省不生效；不含这些键的动作与旧回放逐位保持不变）**

- `slots >= 2`：KV 槽位门控合批。`Feedback.free_slots` 按 `peak_blocks` 峰值模型数出当前空闲 KV 块还能容纳多少条等待请求；不足 `slots` 条且等待收益为正（`n·penalty > a·pure`）时 hold，凑够后在一个 prefill 步里整批放行。`wait` 是年龄上限（ticks），`0` 不设上限。
- `slack > 0`（ms）：TTFT 到期让路。按到达时间与短/长提示词 SLO（3000 / 9000 ms）算剩余 slack，低于 `slack` 的请求按最早截止时间优先（越过 protected 队首），并关闭本步 hold。
- `slack_due > 0`（ms）：更紧的 WISP 式 latest-start-time 阈值，优先于 `slack`。
- `promote`（1/2）：Nuska 式分级 defer-and-promote 排序，只改顺序、不关槽位门。
- `lookahead > 0`：PKAS 式 drain 尾部前瞻——最慢解码器剩余 p50 token ≤ `lookahead` 时提前开闸。
- `kv_reserve`（blocks）：在 `free_slots` 里额外保留的空闲块余量。

**测试**　`tests/test_feedback.py`、`tests/test_l2_sched_paper_strategies.py`、`tests/test_l2_sched_admission.py`、`tests/test_l2_sched_coalesce.py`、`tests/test_l2_sched_order.py`；键语义的集成用例在 `tests/test_experience.py`（`SlotCoalescingTests`）。

**Qwen4-35B-A3B 真机验证（round-Q04，2026-12-28）**：ep101 8/8 门全过（`BIG_FREE4`，+9.73% vs native，+21.0% vs main 原版 Feedback；抢占 0，192/192 正确）；ep102/ep103 6/8（tok_gain 未过），相对原版 Feedback 24/24 批胜。口径与明细见交付包 `03_L2-SCHED_完整交付说明.md`。

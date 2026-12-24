# 请求处理与调度

[L2-SCHED · 分工表](../../../docs/TEAM.md)

已有排序、准入、合批和等待决策。向引擎适配层返回动作，不直接分配 KV 块。

**文件**　`admission.py` 排序与准入（`optimize`）；`feedback.py` 时延与 KV 生命周期反馈、合批/等待决策（`Feedback`）；`limits.py` 引擎上限表；`recursinfer/feedback.py` 兼容导出。

**可选动作键（缺省不生效；不含这两个键的动作与旧回放逐位保持不变）**

- `slots >= 2`：按 KV 槽位门控合批。`Feedback.free_slots` 用与 `optimize` 相同的 `peak_blocks` 峰值模型，按准入顺序数出当前空闲 KV 块还能容纳多少条等待请求；不足 `slots` 条且等待收益为正（`n·penalty > a·pure`）时 hold，凑够后在一个 prefill 步里整批放行。`wait` 是该规则的年龄上限（ticks），`0` 表示不设上限。
- `slack > 0`（毫秒）：到期放行。按到达时间与短/长提示词的 TTFT SLO（3000 / 9000 ms）计算剩余 slack，低于 `slack` 的请求按最早截止时间优先（可越过 protected 队首），并关闭本步 hold。

**测试**　`tests/test_feedback.py`、`tests/test_l2_sched_admission.py`、`tests/test_l2_sched_coalesce.py`、`tests/test_l2_sched_order.py`。
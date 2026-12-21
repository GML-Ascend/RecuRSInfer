# 参考文献

本目录仅提供论文链接与落点说明，不重复分发论文 PDF。

| 简称 | 论文 | arXiv | 本版对应实现 |
|---|---|---|---|
| EWSJF | Efficient Work-conserving Short-Job First scheduling | https://arxiv.org/abs/2601.21758 | `EWSJFRequestQueue`；`SCHED_EWSJF_*`；`docs/01_EWSJF.md` |
| Aging+APC | Aging-aware Priority with Adaptive Prefill Chunking | https://arxiv.org/abs/2606.09061 | `AgingRequestQueue`；`SCHED_AGING_*`；`docs/02_Aging_APC.md` |
| P-PAS / P-PAS+ | Pressure-aware Prefill/Decode Adaptive Scheduling | https://arxiv.org/abs/2608.15171 | `_ppas_pressure()`；`SCHED_PPAS_*`；`docs/03_PPAS.md` |
| VelServe | Tail-calibrated adaptive serving for LLM inference | https://arxiv.org/abs/2611.18392 | `SCHED_VELSERVE_*`；`SCHED_PPAS_VELSERVE_COMBO`；`docs/04_VelServe.md` |

说明：

- 上述简称为项目内部称谓，论文原文标题与摘要请以 arXiv 链接为准。
- 我们参考了论文的调度思想并在单卡 vLLM-Ascend 环境中做了工程实现/变体（如把等待时间按 prompt 成本归一化、将压力预算与 SRF 队列组合等），实现细节与实验结论见各 `docs/0*.md`。
- 额外探索（非四篇论文）：`SCHED_DEADLINE_CHUNK` 参考 SLOWeave（arXiv:2609.07883），默认关闭，仅作为 overlay 中的实验原型。
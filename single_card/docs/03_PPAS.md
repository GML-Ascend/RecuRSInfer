# P-PAS / P-PAS+ 压力感知预算（arXiv:2608.15171）

## 论文对应

- 论文：**P-PAS**，arXiv:2608.15171（本版实现 P-PAS+ 变体与若干单卡扩展）。
- 单卡实现：`overlay/sched_overlay/adaptive_scheduler.py` 中的 `_ppas_pressure()` 与 `schedule()` 内预算选择逻辑。
- 默认关闭：`SCHED_PPAS_PLUS=1` 启用。

## 实现细节

压力判定每个调度步从当前 scheduler 状态计算：

```text
N_p = running_prefill_count + waiting_count
N_d = running_decode_count
pressure = (N_p >= Nth and N_d > 0)
           or (running_prefill_count == 1 and N_d >= Nd_large
               and max_remaining_prompt >= Tlarge)
```

- 压力态：使用 `Bcap`（`SCHED_PPAS_BCAP`，代码默认 2048，实验常用 1024/1536）。
- 非压力态：使用 `Bmax`（`SCHED_PPAS_BMAX`，默认 8192）。
- 最终写入 `max_num_scheduled_tokens = min(base_tok_budget, ppas_budget)`，调度结束 `finally` 恢复原值。

相关环境变量：

| 环境变量 | 默认值 | 含义 |
|---|---:|---|
| `SCHED_PPAS_PLUS` | 0 | 启用 P-PAS+ 压力切换 |
| `SCHED_PPAS_BMAX` | 8192 | 非压力态预算 |
| `SCHED_PPAS_BCAP` | 2048 | 压力态预算（实验中常用 1024/1536） |
| `SCHED_PPAS_NTH` | 2 | `N_p` 压力阈值 |
| `SCHED_PPAS_ND_LARGE` | 2 | 大 prefill 重叠的 decode 数阈值 |
| `SCHED_PPAS_TLARGE` | 2048 | 大 prefill 的剩余 prompt token 阈值 |
| `SCHED_PPAS_LONG_RELIEF` | 0 | 压力态且无 short 等待时放宽到 `RELIEF_BMAX` |
| `SCHED_PPAS_RELIEF_BMAX` | = BMAX | long-relief 预算 |
| `SCHED_PPAS_AGE_RELIEF` | 0 | 最老长请求等待超过阈值时临时提高本步预算 |
| `SCHED_PPAS_AGE_RELIEF_MS` | 3000 | age-relief 等待阈值（ms） |
| `SCHED_PPAS_AGE_RELIEF_BUDGET` | min(BMAX,1536) | age-relief 预算 |
| `SCHED_PPAS_VELSERVE_COMBO` | 0 | 压力态预算交给 VelServe P95 校准值 |

## 实验与量化结果

- 计划：`plans/plan_week2_r10_paper_ppas.json`、`plans/plan_week2_r12_ppas_srf.json`、`plans/plan_week2_r13_relief.json`、`plans/plan_week2_r14_ab2.json`。
- **R10**：饱和混合负载下压力条件长期成立，P-PAS+ 退化为持续 `Bcap`；FCFS 版本 TTFT 尾部较高，叠加 SRF 后改善。
- **R12 同会话对照（`srf_cap_tb2048` vs `ppas_bcap1024_srf`）**：mixed c32 吞吐 297.06 vs 287.68（**+3.26%**），TPOT mean 0.0824 vs 0.0918（**-10.2%**）、P95 -12.8%；但总 TTFT mean/P95 +3.7%/+10.1%，短 TTFT P95 +21.8%，long c8 TTFT P95 +7.9%。
- **R14 跨会话复核**：mixed c32 吞吐 293.16 vs 287.22（**+2.07%**），TPOT mean/P95 -9.14%/-11.84%；总 TTFT mean/P95 +4.66%/+11.06%，短 TTFT P95 +22.02%，long TTFT P95 +7.02%。方向与 R12 一致。
- **R13 long-relief**：`relief2048` mixed c32 吞吐 +0.76%、总 TTFT mean -6.9%、TPOT mean -3.1%，但 mixed c16 吞吐 -1.8%、短 TTFT P95 +8.6%；`relief4096` 四类负载吞吐全降。
- **R22 与 VelServe 组合**：mixed c32 吞吐 -1.22%，未优于单独 P-PAS+。

## 结论

`ppas_bcap1024_srf` 是 **B 级吞吐/TPOT 优先备选**：吞吐与 TPOT 收益跨会话可复现，但 TTFT 尾部代价稳定存在，不能替代默认 `admit_max1_thr1024_tb2048`。相关数字来自 1×910B + Qwen3-4B 代理环境。
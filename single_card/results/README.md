# 结果文件说明

| 文件 | 内容 | 规模 |
|---|---|---:|
| `results_week1_summary.csv` | 第1周 baseline / srf_cap 关键负载汇总；对应 README 5.1 表格（`baseline_rerun` 与 `srf_cap` 行） | 25 行 |
| `results_week2_r1_r66.csv` | R1–R66 累计原始结果；列为 `tag, workload, concurrency, output_throughput_tok_s, all_ttft_mean_s, all_ttft_p95_s, short_ttft_mean_s, short_ttft_p95_s, all_tpot_mean_s, all_tpot_p95_s, waiting_max` | 1891 行 |
| `results_r67_r69_all.csv` | R67–R69 综合复核原始结果；`batch` 列区分 R67/R68/R69 | 112 行 |
| `R67_R69_summary.md` | R67–R69 量化摘要与结论 | — |

说明：

- 所有数字来自 **1×Ascend 910B 32GB + Qwen3-4B BF16** 代理环境，单卡实际测量；未在 Qwen4-35B-A3B / GLM-5.3-Flash 上运行。
- 共享 Notebook 存在约 2%–4% 吞吐漂移，判断机制收益时优先看同会话双控制、跨会话复核与纯负载 placebo。
- 负结果与无效配置均保留在 CSV 中，便于审计。
- `results_week2_r1_r66.csv` 无 `round` 列；`srf_cap_tb2048` 保留了两次会话的 4 行同名记录，引用时需按相邻会话/上下文区分，不改写原始数据。`long` 负载没有短请求分位指标，相关 `short_*` 列为空属于预期；`results_r67_r69_all.csv` 共 6232 个请求、0 错误，HBM 峰值 30532 MB。
- 第1周汇总表来自 `week1/results/summary_table.csv`，原样归档用于核对 README 5.1。
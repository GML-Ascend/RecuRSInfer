# 结果文件说明

| 文件 | 内容 | 规模 |
|---|---|---:|
| `results_week2_r1_r66.csv` | R1–R66 累计原始结果；列为 `tag, workload, concurrency, output_throughput_tok_s, all_ttft_mean_s, all_ttft_p95_s, short_ttft_mean_s, short_ttft_p95_s, all_tpot_mean_s, all_tpot_p95_s, waiting_max` | 1891 行 |
| `results_r67_r69_all.csv` | R67–R69 综合复核原始结果；`batch` 列区分 R67/R68/R69 | 112 行 |
| `R67_R69_summary.md` | R67–R69 量化摘要与结论 | — |

说明：

- 所有数字来自 **1×Ascend 910B 32GB + Qwen3-4B BF16** 代理环境，单卡实际测量；未在 Qwen4-35B-A3B / GLM-5.3-Flash 上运行。
- 共享 Notebook 存在约 2%–4% 吞吐漂移，判断机制收益时优先看同会话双控制、跨会话复核与纯负载 placebo。
- 负结果与无效配置均保留在 CSV 中，便于审计。
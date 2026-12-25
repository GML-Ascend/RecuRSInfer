# R67–R69 综合复核摘要（2026-12-20）

## 范围与产出
- 三轮共 112 runs：R67 64 runs、R68 36 runs、R69 12 runs，成功率 100%，0 错误，HBM 峰值约 30.5GB，无 OOM。
- 公共仓库/公共分支零修改；仅个人 overlay `adaptive_scheduler.py` 与 `SCHED_*` 环境变量注入。
- 代理模型：Qwen3-4B（单卡 910B）；目标模型 Qwen4-35B-A3B / GLM-5.3-Flash BF16≈70GB，超过 32GB HBM 约 2.2 倍，暂不可加载。

## 核心量化结论
- **默认不变**：`admit_max1_thr1024_tb2048`。
- **R67 阈值扫描**：2500ms 为甜点；mixed c32 总 TTFT mean/P95 −0.99%/−1.31%、长 TTFT P95 −2.56%、E2E P95 −0.68%，吞吐 −0.66%、TPOT mean +0.86%；mixed_1_1_alt 吞吐 +2.91%、总 TTFT P95 −2.92%、长 TTFT P95 −5.38%；burst mixed24 总 TTFT P95 +1.65%、TPOT P95 +2.19% 回退；short placebo 吞吐 +3.10%、TPOT −2.89%。
- **R68 消融**：mixed c32 上 D（cap2048+b2560@2500）总 TTFT mean/P95 −1.73%/−2.06%、长 TTFT P95 −3.29%、吞吐 −1.02%；G（budget-only 2560）总 TTFT P95 +1.62%、长 TTFT P95 +3.21%、吞吐 −0.70%。仅释放 budget 不成立，必须 cap+budget 协同。D 保留 A 级场景候选。
- **R69 两阶段释放**：stage1 1500ms/2304 + stage2 2500ms/2048/2560；mixed c32 总 TTFT P95 −3.01%、E2E P95 −2.01%、吞吐 +0.47%、TPOT mean 0.00%；burst mixed24 总 TTFT P95 +4.50%、长 mean/P95 +4.31%/+3.21%、TPOT mean/P95 +2.61%/+3.76% 回退；burst 1:4 长 TTFT mean/P95 −6.21%/−12.95%、吞吐 +0.78%。判 B 级场景候选，不升级默认。
- **漂移**：标准负载 TTFT mean 控制漂移 0.00%–0.37%，但吞吐漂移可达 3.44%–4.21%、TPOT mean 可达 3.84%–4.78%；burst 负载可达 3.8%–5.9%。因此 TTFT 配对比吞吐更可靠。

## 下一步
R70 36-run 跨负载复核已准备：A=默认；B=two-stage1500/2304；C=two-stage1200/2304；6 负载×3 配置×2 平衡轮（R1 A-B-C，R2 C-B-A）。当前阻塞：GitCode 登录态未恢复（https://gitcode.com/ 仍显示“登录 / 注册”），Notebook 无法重新激活。

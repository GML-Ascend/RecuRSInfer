# L3-01 · 块内细粒度前缀复用与 DP 前缀路由（`prefix_reuse`）

负责人：卢恩同 · 对应分工表：[docs/TEAM.md](../../docs/TEAM.md)

本目录记录在 Ascend 910C（8 Die）上针对混合注意力模型（`GLM-5.3-Flash` 与 `Qwen4-35B-A3B`）的块内 128-token 前缀复用、自适应建点门控、选择性分段与多 DP 前缀感知路由的独立端到端验证。**默认服务不导入本目录代码**，核心纯 Python 决策逻辑已分别沉淀至 `recursinfer/level1/kv/prefix.py` 与 `recursinfer/level2/kv/prefix_gate.py`。

| 项目 | 内容 |
|---|---|
| **假设** | 混合架构（MLA/FullAttention + 线性/递归状态）的原生对齐块过大（GLM `2,176` token、Qwen4 `1,152` token），导致 Agent 多轮 `512–2,048` token 共享前缀命中率为 0%；且在 DP2/DP4 下默认轮询路由会打散 50%–75% 前缀亲和。开启 128-token 块内检查点后，若不关闭冷路径 `tail_boundary` 分段与不加短前缀频次门控，会引入冷请求与低复用请求的额外分段税。 |
| **唯一改动** | 开启 `--enable-prefix-caching --prefix-match-unit 128 --enable-mamba-shared-prefix-checkpoint`，并通过 `hooks.py` 挂载：① 动态 `FullAttentionManager` 组号绑定（GLM `gid=0` / Qwen4 `gid=1`）；② 选择性分段（关闭冷路径 `tail_boundary`，仅保留共享分叉 `junction_stop`）；③ 自适应建点门控（Qwen4 `768/512/3`、GLM `1536/1024/4`）；④ 多 DP 前缀感知路由（`slack=1.0`，水位上限 `0.85`）。关闭方式：撤除上述环境变量与 `--prefix-match-unit`。 |
| **基线** | 上游 `vLLM 0.34.0` + `vLLM-Ascend`（`397f70e0`），Ascend 910C 8 Die（64 GiB/Die，CANN 9.2.1），`FULL_DECODE_ONLY`，MTP=3。双模型基线：`GLM-5.3-Flash`（DP2/TP4/EP8，在线 W4A8，KV 池 `6.64M`）与 `Qwen4-35B-A3B`（DP4/TP2/EP8，BF16，KV 池 `10.04M`）。 |
| **复现** | 离线单测：`python -m unittest tests.test_l1_kv_prefix tests.test_l2_kv_prefix_gate tests.test_l3_01_prefix_reuse`<br>真机验证：在 910C 8-Die 环境中配置 `L1-KV` 推荐参数（见 `RECOMMENDED_910C_PROFILES`）并按固定种子 `20261029` / `20261217` 回放混合复用 Agent DP4 负载与 8 波满池压测（输出至 `runs/L3-01/prefix_reuse/`）。 |
| **验收** | 1. **正确性与精度**：GLM-5.3-Flash 切换 `HCCL_OP_EXPANSION_MODE=HOST` 实现冷/热 0-ULP 比特一致；228 题真实精度（AIME 2025 全 30 题 + GPQA Diamond 全 198 题）GLM 在线 W4A8+J 零掉点（`66.67% / 65.66%`），`Qwen4-35B-A3B` 达 `60.00% / 75.76%` 且快 `2.09x`。<br>2. **端到端性能（Qwen4 DP4）**：混合复用多轮 Agent（144 reqs）较关闭门控耗时 **`-11.3%`**、吞吐 **`+13.4%`**（`180.8 → 205.0 tok/s`）、`low_512` 无效建点延迟 **`-35.2%`**、TTFT P95 **`-9.6%`**；原生大前缀 DP4 吞吐达 **`448.0 tok/s`（`+32.2%`）**；`sub-1k` 命中率由 `0%` 升至 `23.86%`、TPOT P95 **`-87.0%`**。<br>3. **满池淘汰与零泄漏**：`GMEM=0.36` 8 波 416 请求（`3.69M` token ≈ `1.90x` 4-DP KV 池）后 4 DP 水位精确归零 `[0.0, 0.0, 0.0, 0.0]`、0 抢占、前后 10 题确定性探针 `10/10` 零回归；服务端淘汰审计 `13/13` 物理块 `aliases_after=0`。 |
| **去向** | **保留并移交**：静态配置与布局校验已移交 `L1-KV`（`level1/kv/prefix.py`）；自适应门控、选择性分段、全偏移分叉检测与 DP 前缀索引已移交 `L2-KV`（`level2/kv/prefix_gate.py`）。后续与 `CORE-ENGINE` 对齐 `serve.sh` / `scheduler.py` 开关及与 `L2-SCHED` 对齐多 DP 路由接入；`BalanceScheduler` CoW 修复补丁（`patch_balance_schedule_cow.patch`）独立提交上游 `vllm-ascend` 仓。CPU 卸载因片上池充裕且 `AscendOffloadingConnector` 不支持非连续 stride 暂缓。 |

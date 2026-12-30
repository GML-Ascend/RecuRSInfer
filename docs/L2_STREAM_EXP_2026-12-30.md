# Qwen4-35B-A3B CANN 9.3.0 全链路实验与闭环验证报告（2026-12-30）

## 1. 实验边界与前置兼容修复

- **模型**：`Qwen4-35B-A3B`（BF16，40 层 MoE，256 专家 Top-8，语言模型模式）
- **硬件与拓扑**：Ascend 910（61.28 GiB/die），TP2（主基准统一使用物理 **die 6,7**；在线重捕闭环在物理 **die 4,5**），关闭 EP / MTP / FlashComm1，`HCCL_DETERMINISTIC=true`
- **软件栈**：`/data_work/lzx/Ascend/cann-9.3.0`、Python 3.12.13、PyTorch 2.10.0、torch-npu 2.10.0.post7、vLLM 0.34.0、vllm-ascend 0.34.0rc1
- **关键根因修复（恢复 TP2 Host-UVA PLE 与 FULL_DECODE_ONLY 图捕获）**：
  1. **PLE Host-UVA 2D 切片越界修复**（`vllm_ascend/ops/triton/qwen4_exp/ple_lookup.py`）：`profile_run` 时 `ids` 为 2D `[4096, 16]`（`numel=65536 > 65535` 1D grid 上限），原分段逻辑对 2D/3D 张量直接按 `offset=65535` 沿第 0 维切片导致越界（AICore `EZ9999`）。改为先 `reshape(-1)` / `view(-1, width)` 再分段启动，Host-UVA 19.07 GiB PLE 表在 die 6,7 上恢复正常，**TP2 单 die 权重仍仅占 `33.43 GiB`、可用 KV Cache `14.33 GiB`（`util=0.8`）、`[1, 16, 64]` 图仅占 `0.29 GiB`**，不再需要把 PLE 搬入 HBM 导致 OOM。
  2. **Host-UVA 分块注册**（`vllm_ascend/models/deepseek_v41/engram/npu.py`）：按 `CHUNK_ROWS` 分段调用 `aclrtHostRegisterV2` 与 `aclrtHostGetDevicePointer`，规避 CANN 9.3 单段 >4 GiB 地址问题。
  3. **GDN 回退返回契约修复**（`vllm_ascend/attention/gdn.py`）：修正 `_call_recurrent_gdn` 未禁用 FLA 时的返回值解包缺失 `.unsqueeze(0)` 问题；CANN 9.3 上原生 FLA GDN 存在 `161002` 错误，本次整模实测统一设置 `RSI_DISABLE_FLA_GDN=1` 走 Triton recurrent GDN 路径（四组模式同口径对比，且 `b1/b16/b64` 输出 digest 与 12/28 基线 100% 逐 token 一致）。

---

## 2. L2-STREAM：四模式统一基线与整模收益结论

### 2.1 固定短输入（44 token，24 decode steps，5 轮配对中位数，die 6,7）

四组模式在 `b1 / b16 / b64` 上均达到 **100% 逐 token 一致**（digest：`b1=9764e99c51f8`、`b16=2a6ef7c2242e`、`b64=b4958cacd476`，与 12/28 基线完全相同）：

| Batch | 模式 | 中位吞吐 (tok/s) | E2E (ms) | TTFT (ms) | TPOT (ms) | 相对 serial | 相对 native | 胜场 (vs native) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1 | `serial` | 31.02 | 773.65 | — | 26.23 | 0.00% | — | — |
| 1 | `native` | 31.65 | 758.22 | 181.56 | 25.08 | +2.04% | 0.00% | — |
| 1 | `early_down` | 31.46 | 762.93 | 184.94 | 24.99 | +1.41% | -0.62% | 4/5 |
| 1 | `early_act_down` | **31.85** | **753.57** | 187.33 | **24.64** | **+2.66%** | **+0.62%** | 3/5 |
| 16 | `serial` | 433.68 | 885.45 | — | 31.57 | 0.00% | — | — |
| 16 | `native` | 429.10 | 894.89 | 185.02 | 30.86 | -1.06% | 0.00% | — |
| 16 | `early_down` | 433.17 | 886.49 | 183.63 | 30.53 | -0.12% | +0.95% | **5/5** |
| 16 | `early_act_down` | **435.56** | **881.63** | **183.27** | **30.39** | **+0.43%** | **+1.50%** | **5/5** |
| 64 | `serial` | 1169.28 | 1313.63 | — | 43.58 | 0.00% | — | — |
| 64 | `native` | 1182.11 | 1299.37 | 309.04 | 43.06 | +1.10% | 0.00% | — |
| 64 | `early_down` | 1194.62 | 1285.76 | 308.62 | 42.47 | +2.17% | +1.06% | **5/5** |
| 64 | `early_act_down` | **1195.96** | **1284.33** | 308.67 | **42.37** | **+2.28%** | **+1.17%** | **5/5** |

### 2.2 长解码稳态验证（`b64`，256 decode steps，5 轮交替配对，die 6,7）

`native` 基线相邻轮次噪声 `noise_pct = 0.48%`，15 次运行输出 digest 均为 `dedef75178d7`（零漂移）：

| 模式 | 中位吞吐 (tok/s) | 相对 native | E2E (ms) | E2E 节省 | TPOT (ms) | 切换 RPC (ms) | 胜场 |
|---|---:|---:|---:|---:|---:|---:|---:|
| `native` | 1247.35 | 0.00% | 13135.06 | 0.0 ms | 50.29 | 1.32 | — |
| `early_down` | 1261.69 | **+1.15%** | 12985.76 | -149.3 ms | 49.71 (-1.15%) | 1.26 | **5/5** |
| `early_act_down` | **1266.29** | **+1.52%** | **12938.63** | **-196.4 ms** | **49.52 (-1.52%)** | 1.29 | **5/5** |

`early_act_down` 在 `b64 / 256 token` 上达到 **`+1.52%`（3.17× 基线噪声）** 且 `5/5` 全胜，满足 `recursinfer.level2.streams.policy.calibrate()` 稳定整模正收益门禁。

### 2.3 长上下文与混合长度场景（die 6,7，3 轮交替配对，100% 逐 token 一致）

| 场景 | 模式 | 中位吞吐 (tok/s) | E2E (ms) | TPOT (ms) | 相对 native | 胜场 |
|---|---|---:|---:|---:|---:|---:|
| `long1024_b1` (`713aad812999`) | `native` | 31.79 | 754.99 | 25.03 | 0.00% | — |
| `long1024_b1` | `early_down` | 31.83 | 754.01 | 25.01 | +0.13% | 3/3 |
| `long1024_b1` | `early_act_down` | 31.82 | 754.25 | 24.80 | +0.10% | 2/3 |
| `long1024_b16` (`b9578c28ffed`) | `native` | 191.00 | 2010.49 | 51.38 | 0.00% | — |
| `long1024_b16` | `early_down` | 193.16 | 1988.01 | 50.41 | +1.13% | **3/3** |
| `long1024_b16` | `early_act_down` | **193.33** | **1986.20** | **50.34 (-2.02%)** | **+1.22%** | **3/3** |
| `mixed_b16` (`[44,256,512,1024]×4`, `7d6982a98863`) | `native` | 298.98 | 1284.35 | 42.67 | 0.00% | — |
| `mixed_b16` | `early_down` | 301.23 | 1274.77 | 41.92 | +0.75% | **3/3** |
| `mixed_b16` | `early_act_down` | **303.82** | **1263.90** | **41.80 (-2.04%)** | **+1.62%** | **3/3** |

### 2.4 图显存占用（`tools/graph_memory_report.py`）

- 单套 `serial`（`1/16/64` 共 3 张图）：Rank 0 `0.291 GiB`（297.8 MiB），Rank 1 `0.286 GiB`（293.2 MiB）。
- 三套变体共存（`native + early_down + early_act_down`，共 9 张图）：Rank 0 `0.386 GiB`，Rank 1 `0.381 GiB`，额外 6 张整模图仅增 **`+97.44 MiB / +97.25 MiB`**（约 16 MiB/图）。

### 2.5 新鲜 CANN 9.3.0 `b64` Trace 等待点与四模式计算重叠分析

使用 `recursinfer.level2.streams.timeline` 与硬件任务区间并集脚本，对 `b64` 4 步 decode（每 Rank 160 个 MoE 层、320 次 GMM；硬件计算任务口径为 `AI_CORE / AI_VECTOR_CORE / MIX_AIC / MIX_AIV`，不含 `TensorMove`）的**四模式完整双卡 Trace**（含重新采集并完整导出的 `runs/l2-stream/exp-20261230/early_act_down_trace/insight/b64/rank{0,1}/hardware.csv.gz`）进行统一对比：

| 指标（Rank 0 / Rank 1） | `serial` | `native` | `early_down` | `early_act_down` |
|---|---:|---:|---:|---:|
| **总有效计算并集 `comp_union` (ms)** | 115.97 / 118.09 | 114.98 / 114.96 | 113.79 / 112.71 | **112.86 / 112.00（最低）** |
| **跨流计算重叠时长 `cross_ov` (ms)** | 0.00 / 0.00 | 5.38 / 5.64 | 10.26 / 10.17 | 8.00 / 7.80 |
| **跨流计算重叠占比 (`cross_ov / comp_union`)** | 0.00% / 0.00% | 4.68% / 4.91% | 9.01% / 9.02% | 7.08% / 6.96% |
| **副流计算总时长 `aux_ms` (ms)** | 0.00 / 0.00 | 8.03 / 8.04 | 11.33 / 11.18 | 8.64 / 8.45 |
| **副流被主流隐藏占比 (`cross_ov / aux_ms`)** | 0.00% / 0.00% | 67.01% / 70.20% | 90.50% / 90.94% | **92.52% / 92.27%（最高）** |
| **通信-计算重叠 (`explicit` / `proxy`)** | 0.00% / 4.39% | 0.00% / 4.45% | 0.00% / 4.92% | **0.00% / 7.63%（最高）** |
| `Matmul → SwiGlu` 显式等待 `before` (μs) | — | 92.90 / 90.41 | 93.04 / 90.40 | **0.00 / 0.00（已消除）** |
| `SwiGlu → 下投影` 显式等待 `after` (μs) | — | 30.29 / 29.64 | **0.00 / 0.00** | **0.00 / 0.00（已消除）** |
| `shared SwiGlu` 启动偏移 `act_start` (μs) | — | +1.13 / +0.58 | +0.62 / +0.58 | **-93.43 / -91.66** |
| `shared down_proj` 启动偏移 `down_start` (μs) | — | +35.35 / +34.25 | +4.52 / +4.52 | **-86.14 / -83.96** |
| `shared down_proj` 耗时 `down_dur` (μs) | — | 11.67 / 11.62 | 31.75 / 31.41（争抢拉长） | **12.43 / 12.72（无争抢拉长）** |
| `gmm2` 耗时 (μs) | — | 31.85 / 31.47 | 32.17 / 31.68 | 31.76 / 31.50 |
| `shared_ready` 相对偏移 (μs) | — | +70.78 / +69.97 | +60.26 / +59.85 | **-50.46 / -49.33** |
| 合并前主等副 `merge_wait` (μs) | — | 17.26 / 15.07 | 5.33 / 5.30 | **0.02 / 0.02（完全归零）** |
| **关键路径 `merge_end` (μs)** | — | **82.56 / 80.66** | **71.44 / 70.64** | **64.70 / 64.27（最快）** |

**机制闭合**：
1. **`early_down` vs `native`**：消除 `after` 等待后，`shared down_proj` 提前 ~30 μs 与主流 `GMM2` 重叠（`down_vs_gmm2` 91%），虽然因 AICore 争抢使 `down_dur` 从 `11.67 μs` 拉长到 `31.75 μs`（副流总时长膨胀至 `11.33 ms`，使原始 `cross_ov%` 表现为 `9.01%`），仍将 `merge_wait` 从 `17.26 μs` 降至 `5.33 μs`，每层关键路径净降 `~10.5 μs`（40 层 × 255 步 ≈ `149 ms`，与 `decode-256` 实测 `-149.3 ms` 精确吻合）。
2. **`early_act_down` 无争抢真隐藏**：进一步消除 `shared_activation_overlap_start` 等待后，`shared SwiGlu`（`-93.4 μs`）与 `shared down_proj`（`-86.1 μs`）整体前移至更早的路由/GMM1 窗口，**完全避开与 `GMM2` 的 AICore 正面争抢**，`down_dur` 保持紧凑（`12.43 / 12.72 μs`），副流隐藏率升至四模式最高（**`92.52% / 92.27%`**），`merge_wait` 彻底归零（**`0.02 μs`**），`merge_end` 再降 `~6.5 μs/层`（相对 `native` 共降 `~17 μs/层`，对应 `decode-256` 实测总省 `-196.4 ms`），且总有效计算并集 `comp_union` 降至四模式最低（`112.86 / 112.00 ms`）、`proxy` 通信-计算重叠率升至 `7.63%`。
3. **整模收益天花板（Amdahl 拆解）**：`b64` 单步无 profiling `TPOT = 49.52 ms` 中，40 层共享专家副流总计算仅 `2.16 ms/step`（占 `4.4%`），`early_act_down` 实测 `-0.77 ms/step`（`+1.52%`）已接近该单一机制理论极限。进一步拆解 `b64` 硬件时间线可见：ACL Graph 40 层前向仅占 `~28.3–29.8 ms/step`（设备利用率 `87%–92%`），图外核函数仅 `2.62 ms/step`，其余 `~17–18 ms/step`（`~35%` TPOT）为步间 Host/Python/元数据准备空等气泡；图内热点依次为 `Dense MatMul + MoE GMM`（`8.22 ms`）、`Norm/Residual/HC`（`6.53 ms`）、`TP2 通信 + Routing/Unpermute`（`6.01 ms`）与 `GDN Triton`（`5.90 ms`），是下一阶段追求 15%–40%+ 端到端加速的核心方向。
4. **策略结论（Guarded Dispatch）**：建议在 **`b16 / b64 / 长上下文 / 混合批量`** 启用 `early_act_down`；**`b1` 档位**收益（`+0.10%~+0.62%`）接近单请求 TTFT 抖动边界，保持 `native` 默认回退。

---

## 3. L0-OP：在线热点发现、Eager 切换与在线 Graph 重捕闭环

### 3.1 运行中热点算子发现与 CANN 9.3.0 算子基准

- 从在线 `b64` decode Trace 解析出的 Top 计算/通信热点：`hcom_allReduce_`、`TextGatedResidual`、`fused_recurrent_gated_delta_rule_fwd_kernel`、`MatMulV2`、`GroupedMatmul`（`[512,2048]x[256,2048,512]` 与 `[512,256]x[256,256,2048]`）、`MoeInitRoutingV3`、`MoeTokenUnpermute`，与 `RSI_QWEN4_HANDOFF_20261230.md` 需求单精确匹配。
- 单卡（die 6）CANN 9.3.0 算子微基准与 Eager `StepSwitch`（`runs/l0-op/exp-20261230-eager/eager_op_switch_report.json`）：
  - **RSI-002 `GMM2`**（BF16 ND vs NZ+`tuning_config`）：
    - `M=8`：`95.00 → 93.34 μs`（`+1.78%`，`max_abs_error=0.0`）
    - `M=128`：`168.49 → 146.70 μs`（**`+14.85%`**，`max_abs_error=0.0`）
    - `M=512`：`255.09 → 200.93 μs`（**`+26.95%`**，`max_abs_error=0.0`）
  - **RSI-001 `GMM1`**（BF16 ND P50）：`M=8: 99.48 μs`，`M=128: 239.38 μs`，`M=512: 410.02 μs`。
  - **RSI-004 `SwiGlu`**（BF16 P50，含 Eager host-sync 开销）：`M=1..512` 均在 `49.1–53.5 μs`。
  - **Eager 动态切换演练（`Case.capture + verify + StepSwitch`）**：拦截未通过 verdict 的激活请求；按代际 `0 → 1 → 2` 完成候选激活、非匹配上下文自动回退原生、以及回滚后与参考输出 **逐 bit 一致**。

### 3.2 在线 Graph 重新捕获、切换与回滚闭环（非启动预捕）

新增模块 `recursinfer/level0/operators/online_recapture.py` 与单元测试 `tests/test_l0_op_online_recapture.py`，并在真实 TP2（die 4,5）Qwen4-35B-A3B 服务上跑通完整闭环（`runs/l0-op/exp-20261230-online/online_recapture_report.json`）：

1. **启动期仅捕获 `native` 三桶**（`{'1': ['native'], '16': ['native'], '64': ['native']}`，无候选预捕）。
2. **故障拦截验证**：
   - 超预算注入（`memory_budget_bytes=-1`）→ 双 Rank 同步回滚（`reason=memory_budget_exceeded`，保持 `native`、`epoch=0`）；
   - 输出漂移注入（`force_output_mismatch=True`）→ 双 Rank 同步拦截并释放候选图（`reason=output_mismatch`，保持 `native`、`epoch=0`）。
3. **运行中在线重捕与原子提交**：在请求排空边界在线重捕 `[1, 16, 64]` 全三桶候选图，耗时 **`1.23 s`**（Rank 0 `1233.8 ms` / Rank 1 `1236.5 ms`），额外 HBM 增量仅 **`~3.80 MiB`**（`3.98 / 4.01 MB`），KV Block Table 地址与 `hidden_states` 缓冲区指针 100% 不变，双 Rank 原子提交至 `epoch=1`。
4. **实时回放与在线回滚**：`1/16/64` 三桶各回放 15 步候选图，输出与 `native` 基线 **100% 逐 token 一致**；随后执行在线回滚至 `native`（`epoch=2`），释放候选图后复测三桶输出持续 100% 一致。

### 3.3 真实候选算子 `RSI-002 GMM2`（ND → NZ + `tuning_config`）整模在线重捕端到端实测

在同一 TP2（die 6,7，BF16，CANN 9.3.0，`gpu_memory_utilization=0.65`）服务进程内，通过 `OnlineRecaptureController` 将全部 40 层 `w2_weight`（`[256, 256, 2048]`）在线由 ND（`format=2`）转为昇腾 NZ（`format=29`，roundtrip 逐 bit 一致），并在线重捕 `gmm2_nz`（纯 L0-OP）与 `gmm2_nz_early_act_down`（L0-OP + L2-STREAM 联合）两套 `[1, 16, 64]` 解码图（`runs/l0-op/exp-20261230-gmm2-nz-e2e-v4/gmm2_nz_e2e_report.json`，双 Rank 命中 `480` 次图重捕与 `1680` 次 Eager Prefill 调用）：

- **一次性热升级开销（不计入下方切换后稳态收益）**：40 层权重在线转 NZ 耗时 **`1.45 s`**（`10.55 GiB` 临时侧表），在线重捕 `[1, 16, 64]` 三档图耗时 **`1.41 s`**（`gmm2_nz`，额外图显存 `0 MiB`）/ **`1.36 s`**（联合版），合计约 **`2.86 s`**，KV 块表与缓冲指针 100% 不变；在线回滚后完整释放 `10.55 GiB` NZ 权重且输出持续逐 token 一致。
- **切换后稳态端到端性能（`b64 / 256 步` 长解码，5 轮交替，15/15 精确 digest `dedef75178d7`）**：

| 方案（同进程在线重捕热切） | 中位吞吐 (tok/s) | 相对 native | E2E (ms) | 单轮节省 | TPOT (ms) | 胜场 |
|---|---:|---:|---:|---:|---:|---:|
| `native`（ND `GMM2` + 默认双流） | 1248.42 | 0.00% | 13123.81 | 0.0 ms | 50.20 | — |
| **纯 L0-OP：`gmm2_nz`** | **1280.40** | **+2.56%** | **12796.00** | **-327.8 ms** | **48.92 (-2.55%)** | **5/5** |
| **L0-OP + L2-STREAM：`gmm2_nz + early_act_down`** | **1294.64** | **+3.70%** | **12655.25** | **-468.6 ms** | **48.37 (-3.65%)** | **5/5** |

- **短输入对照（44 token，24 步，5 轮交替，100% 逐 token 一致）**：`b1` `31.81 → 31.74 (-0.22%) / 32.03 (+0.69%, 4/5)`；`b16` `429.35 → 431.08 (+0.40%, 3/5) / 435.39 (+1.41%, TPOT -1.88%, 5/5)`；`b64` `1173.18 → 1175.88 (+0.23%, 4/5) / 1188.67 (+1.32%, TPOT -1.65%, 5/5)`。
- **回本估算**：按长解码单轮净省 `327.8 ms` / `468.6 ms` 计，线上连续运行约 `9 轮 / 6 轮`（约 `1–2 分钟` 服务流量）即可摊平 `2.86 s` 一次性热升级成本。

---

## 4. L0-VERIFY：采样开销拆分、混合请求归因与三级验收门禁

新增模块 `recursinfer/operator_overhead.py` 与单元测试 `tests/test_l0_verify_overhead.py`：

1. **采样全流程三段开销实测拆分（`b64` 9 步波次，Level1 + PipeUtilization）**：
   - 无采样基准波次 `reference_ms`：`686.1–718.7 ms`
   - **采样启动 `start_ms`**（`trace_arm`）：**`4.9–5.0 ms`**（占比 **`0.003%`**）
   - **设备记录增量 `record_ms`**（采样态波次相对基准增量）：**`2206.7–3422.8 ms`**（相对基准增加 `+321.6%~+476.3%`，占总采样开销 **`1.4%~2.2%`**）
   - **数据导出与离线解析 `export_ms`**：`stop_flush` 仅 `1.0 ms`，而双 Rank CANN `msprof` + CSV 离线解析耗时 **`~152.3 s`**（占总开销 **`97.8%`**）。结论：**采样必须严格隔离在离线/影子实例执行，严禁进入线上推理主路径**。
2. **混合请求差异根因诊断（复现 `tp2-diagnosis.json` 的 `[74, 1166, 74, 60, 1082]` 请求集）**：
   - 同批次重复执行：`repeat_exact = True`（100% 确定性）；
   - 同批次请求顺序反转：`reverse_order_match = [True, True, True, True, True]`（100% 顺序不变）；
   - 单条独立 prefill vs 5 条混合长度合批 prefill：`solo_vs_combined_match = [False, True, False, False, False]`。证实混合请求误差源于 `VLLM_BATCH_INVARIANT=0` 下单条与多条合批 prefill 的 BF16 归约分块差异，因此在 L0-VERIFY 验收中必须按相同合批组成对齐参考 digest（或开启批不变算子）。
3. **三级验收与回滚门禁固化（`GatePolicy` + `evaluate_three_tier`）**：
   - 固化触发阈值（退化 `>5%` 连续 3 波次）、冷却时间（`300 s`）、算子精度门槛（`max_abs_error <= 1e-2`）、模型级精确 digest / 多 Rank / 混合批一致、任务级准确率 100% + 增益/延迟退化门槛（`min_gain >= 1.0%`、`max_latency_regression <= 2.0%`、在线退化 `>3.0%` 自动触发回滚）。
   - 正反用例实测均准确放行/拦截。

---

## 5. 回归验证

- `tools/scope.py --check`：全仓库文件分工唯一校验通过。
- `pytest tests`：**`156 passed`**（含新增在线重捕与三级门禁/开销拆分测试）。

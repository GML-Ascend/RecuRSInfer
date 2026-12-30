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

## 补充实机闭环验收：高水位滞回控制 A/B（2026-12-22，Qwen4-35B-A3B DP4/TP2）

在 22006 8-Die 上将 `recursinfer.level2.kv.controller.KVPrefixController`（`elevated=0.75, critical=0.88, hysteresis=0.05`）直接挂载至 `Qwen4-35B-A3B`（`--num-gpu-blocks-override 100`, `MAX_MODEL_LEN=32768`），以 132 条三阶段混合负载（Phase 1 预热 8 组热点 `2,304` Agent → Phase 2 并发 28 叠加 `28 × 14,336` 长冷洪峰 + `20 × 2` 噪声 `768` 会话打满 98.99% KV 水位 → Phase 3 恢复）对比静态自适应门控：

| 指标 | Arm A：静态门控（`static_gate`） | Arm B：闭环控制（`closed_loop`） | **Arm C：闭环 + 动态准入水位（`closed_loop_wm`）** | Arm C 相对 Arm A |
| --- | ---: | ---: | ---: | ---: |
| 抢占次数（`preemptions`） | `7` | `7` | **`2`** | **`-71.4%`** |
| 整批墙钟耗时（s） | `69.83` | **`61.80`** | `62.75` | **`-10.1%`** |
| 有效输出吞吐（tok/s） | `124.65` | **`140.16`** | `137.78` | **`+10.5%`** |
| 全局 TPOT P50 / P95（ms） | `67.25 / 155.19` | `67.17 / 129.55` | **`60.24 / 128.88`** | **`-10.4% / -17.0%`** |
| Phase 2 热点 `2,304` TPOT P95（ms） | `107.23` | `114.81` | **`94.11`** | **`-12.2%`** |
| Phase 3 恢复期热点 `2,304` TTFT P50 / P95（ms） | `765.9 / 1,103.2` | `410.1 / 730.2` | **`405.5 / 729.2`**（命中 `94.74%`） | **`-47.1% / -33.9%`** |
| Phase 3 恢复期热点 `2,304` TPOT P95（ms） | `35.52` | `34.42` | **`29.77`** | **`-16.2%`** |
| 排空后 4 DP KV 池占用 | `[0.0, 0.0, 0.0, 0.0]` | `[0.0, 0.0, 0.0, 0.0]` | **`[0.0, 0.0, 0.0, 0.0]`** | **零泄漏** |

服务端遥测确认全过程触发 **169 次水位档位跃迁**（`normal ↔ elevated ↔ critical`），跨 4 DP 在 `critical` 高压期累计自动暂停 **53 次短检查点**，回落后自动恢复 `normal` 与 `low_hits=3`。

- **Arm D（`closed_loop_wm_zero`，`decode_guard=3 + prefill_burst=4`, `wm=5/16/22~24`）补充实测**：整批 `62.09s`（`-11.1%`）、吞吐 `139.38 tok/s`（`+11.8%`）、**全局 TPOT P50/P95 降至 `58.25 / 111.12 ms`（`-13.4% / -28.4%`，四组最优）**、**Phase 2 热点 `2,304` 命中率 `20.72%` 且 TPOT P95 降至 `78.25 ms`（`-27.0%`，四组最优）**，抢占 `5` 次（排空后 4 DP 水位归零）。
- **根因洞察（为何仅靠 vLLM `watermark_blocks` 无法在分块长 Prefill 下达到严格 0 抢占）**：vLLM `watermark_blocks` 仅在准入首块（4,096 token ≈ 4 块）时校验，而已进入 `running` 的 `14,336`-token 长请求后续 3 个 chunk 仍会继续申请 12 块。要达成严格 0 抢占，必须由 `L2-KV`（`shared_peak_blocks` + `KVTelemetryTracker`）将**全提示词 + P90 解码峰值**传给 `L2-SCHED`（`admission.py`）做全量前置准入。
- **Arm E（`closed_loop_full_guard`，`FullPromptAdmissionGuard` 全提示词峰值块前置准入）实测达成严格 `0` 抢占**：在同口径 `100` 块池 132 请求 `98.99%` 极限高压洪峰下，**`preemptions = 0`（从 `7 → 2 → 0`，满足 `RecuRSInfer` 严格零抢占 RSI 门禁）**，Phase 2 热点 `2,304` TTFT P50 降至 **`3,064.4 ms`（五组最优）**，排空后 4 DP 水位 `[0.0, 0.0, 0.0, 0.0]`；因主动延后超额 `14,336` 长冷请求保障零抢占，整批 `wall_s = 73.25s`（与 Arm B 吞吐优先 `140.2 tok/s`、Arm C/D 均衡档 `137.8–139.4 tok/s` 形成完整帕累托前沿）。
- **Arm F（`closed_loop_forecast_guard`，`P90=128` 预测边界驱动前置准入）补充实测**：将静态 `decode_reserve=3` 替换为 `P90` 边界精确预留后，较 Arm E 吞吐回升 **`+11.1%`（`118.0 → 131.12 tok/s`，超基线 `+5.2%`）**、全局 TPOT P50 降 **`-25.5%`（`80.8 → 60.16 ms`）**、Phase 2 热点命中升至 **`20.72%`**、抢占维持 `2` 次（`-71.4%`），排空后 4 DP 水位归零 `[0.0, 0.0, 0.0, 0.0]`。

## 适用边界反例验收：`RecuRSInfer` 原生 192 请求短数字复制回放（2026-12-23，Qwen4-35B-A3B TP=2）

在 22006 NPU 1（2 Die，TP=2，与上游 `docs/RUNNING.md` 一致）上使用 `recursinfer.replay.workload()` 生成 12 批 × 16 = 192 条数字复制任务（均值 prompt 仅 `377` token、2/3 请求约 50 token、输出约 8 token）：

| 指标 | Arm 1：`native`（`--no-enable-prefix-caching`） | Arm 2：`l1_l2_kv`（`prefix-match-unit 128` + `KVPrefixController`） | 结论 |
| --- | ---: | ---: | --- |
| 正确率 / 达标数 | `191/192` / `191` | **`192/192` / `192`（100%）** | 零抢占、零泄漏、100% 精确 |
| 缓存命中率 | `0.0%` | `9.55%`（`6,912 / 72,414`） | 2/3 为 `< 512` 短请求 |
| 输出吞吐 / Goodput | **`82.03 tok/s`** / **`10.201 req/s`** | `76.94 tok/s`（`-6.2%`） / `9.618 req/s` | 短单轮负载不宜强开 `align` 前缀模式 |

该反例与多轮 Agent 正收益共同界定了 `L1-KV` 启动门控 `should_enable_prefix_mode(avg_prompt >= 640 or hit_ratio >= 0.15)`：短单轮任务保持原生模式，多轮 Agent / 长共享前缀任务开启 128-token 块内复用与闭环控制。

## 正向边界配对验收：`RecuRSInfer` 风格 192 请求可校验多轮 Agent 回放（2026-12-24，Qwen4-35B-A3B TP=2）

在同口径 22006 TP=2（NPU 2，2 Die）上回放 16 会话 × 12 轮 = 192 条可校验多轮 Agent 任务（均值 prompt `2,533` token，`calibrate_prefix_policy` 样本批自动测出 `64.02%` 重叠并建议开启前缀模式）：

| 指标 | Arm 1：`agent_native`（`--no-enable-prefix-caching`） | **Arm 2：`agent_l1_l2_kv`（`prefix-match-unit 128` + `KVPrefixController`）** | 变化 |
| --- | ---: | ---: | ---: |
| 整批耗时（s） | `59.89` | **`41.53`** | **`-30.7%`** |
| 输出吞吐（`tok/s`） | `102.45` | **`147.65`** | **`+44.1%`** |
| SLO 达标 Goodput（`req/s`） | `3.172` | **`4.527`** | **`+42.7%`** |
| Mean E2E / TTFT P50（ms） | `4,953.8 / 973.6` | **`3,436.0 / 637.8`** | **`-30.6% / -34.5%`** |
| TPOT P50 / P95（ms） | `127.91 / 141.29` | **`85.47 / 115.33`** | **`-33.2% / -18.4%`** |
| 缓存命中率 | `0.0%` | **`72.97%`（`354,816 / 486,240`）** | **+72.97 pp** |
| 抢占 / 排空后 KV 水位 | `0` / `0.0%` | **`0` / `0.0%`** | **零抢占、零泄漏** |
- **4 候选 `score_kv_trial` 实机排名（`Qwen4-35B-A3B` TP=2，192 请求多轮 Agent，均零抢占零泄漏）**：
  1. **`agent_l1_l2_kv`（`prefix-match-unit 128` + `q4_selective_split` + `KVPrefixController`）**：**`147.65 tok/s` / `goodput 4.527` / `TTFT P50 637.8 ms` / `S(tol2)=1.3861`（冠军）**；
  2. `agent_k1_native_apc`（纯原生 APC）：`145.86 tok/s` / `goodput 4.472` / `TTFT P50 653.1 ms` / `S(tol2)=1.3360`；
  3. `agent_k2_host_det`（原生 APC + `HCCL_MODE=HOST`）：`142.08 tok/s` / `goodput 4.356` / `S(tol2)=1.2926`（与 K1、`agent_l1_l2_kv` 同为 `188/192`，证伪 128 块内插件引入精度差异，且 HOST 模式额外损 `-2.6%` 吞吐）；
  4. `agent_native`（基线）：`102.45 tok/s` / `goodput 3.172` / `S=1.0000`。
- **Sub-1K（`< 1,152`）无 MTP 前置条件与 `KVExperienceBank` 自动防退化验收（2026-12-24，Qwen4-35B-A3B TP=2）**：在不开启 MTP 推测解码的 TP=2 上回放 192 条 `< 1,152` 多轮 Agent（`max_prompt=1,102`），`--enable-mamba-shared-prefix-checkpoint` 静默不生效（`0.0%` 命中，`213.63` vs `216.72 tok/s`，`S=0.9356 < 1.0`）；`KVExperienceBank.adopt_if_better()` 自动拒绝替换并保留 incumbent，同时在 `L1-KV` 新增启动前置校验 `validate_shared_checkpoint_prereqs(..., has_speculative=True)` 防止静默失效。

### 7. Sub-1K (`< 1,152`) MTP=3 Prerequisite & Cost-Benefit Boundary (Qwen4-35B-A3B TP=2, 2026-12-24)

Paired 192-request verifiable Sub-1K Agent replay (`avg_prompt=892`, `max_prompt=1,102`, `NPU 2 Dies 4,5`, `ENABLE_MTP=1`, `num_speculative_tokens=3`):

| Arm | MTP | `cache_hit_pct` | `tok_s` | `goodput` | `TTFT P50` | `TPOT P50` | `correct` | `preemptions` | `S` vs APC | `KVExperienceBank` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| `sub1k_l1_l2_kv128` (no MTP) | off | `0.00%` | `213.63` | `6.643` | `781.9 ms` | `46.5 ms` | `191/192` | `0` | `0.9356` | Rejected |
| `sub1k_mtp_native_apc` | 3 | `0.00%` | **`192.84`** | **`5.997`** | **`917.1 ms`** | **`56.98 ms`** | `191/192` | `0` | `1.0000` | **Incumbent** |
| `sub1k_mtp_l1_l2_kv128` | 3 | **`72.35%`** (`123,904/171,264`) | `171.71` (`-11.0%`) | `5.340` (`-11.0%`) | `1,111.6 ms` (`+21.2%`) | `63.20 ms` (`+10.9%`) | `191/192` | `0` | `0.8574` | **Auto-Rejected** |

**Key Takeaways (now codified in `L1-KV` + `L2-KV` + `L3-01` `KVRSILoop`)**:
1. **MTP Prerequisite Confirmed**: Enabling MTP=3 activates sub-block shared checkpoints on TP=2, lifting Sub-1K hit rate from **`0.00%` → `72.35%`** with zero accuracy drop (`191/192`), zero preemptions, and zero KV leak (`0.0%`).
2. **Hit Rate != End-to-End Win on Short Prompts**: Below the native 1,152-token block boundary on TP=2, the per-step sub-block checkpoint / CoW overhead (`TPOT P50 +10.9%`) outweighs the ~650-token prefill savings. `KVExperienceBank.adopt_if_better()` correctly rejected adoption (`S=0.8574 < 1.0`), demonstrating why end-to-end RSI scoring is essential over hit-rate heuristics.
3. **End-to-End KV-RSI Loop**: `recursinfer/level3/prefix_reuse/kv_rsi_loop.py` (`KVRSILoop`) now unifies `L1-KV` (`validate_shared_checkpoint_prereqs`), `L2-KV` (`calibrate_prefix_policy`, `candidate_kv_policies`, `KVExperienceBank`), and persistent JSON state into one runnable multi-round RSI loop.

### 8. Live Autonomous `KVRSILoop` Search on Qwen4-35B-A3B TP=2 + MTP=3 (2026-12-24)

End-to-end live hardware execution of `KVRSILoop` (`NPU 2 Dies 4,5`, `ENABLE_MTP=1`, 192 verifiable multi-turn Agent requests, `avg_prompt=2,532.5`, `max_accuracy_drop=2`):

| Stage | Policy | `cache_hit_pct` | `sub1k_hot_hit_pct` | `tok_s` | `goodput` | `TTFT P50` | `TTFT P95` | `TPOT P50` | `correct` | `S` | `KVRSILoop` Decision |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Baseline (`r0`) | `native` + `MTP=3` | `0.00%` | `0.00%` | `128.12` | `3.946` | `1,320.6 ms` | `1,766.1 ms` | `82.29 ms` | `189/192` | `1.0000` | Reference |
| Round 1 (`r1`) | `native_apc` + `dynamic` | `72.97%` | `70.24%` | `127.88` | `3.732` | `963.6 ms` | `4,263.1 ms` | `76.07 ms` | `186/192` | `0.0000` | Rejected (`risk=1.0`, acc drop `-3`) |
| **Round 2 (`r2`)** | **`L1+L2 KV-128` + `dynamic`** | **`86.66%`** | **`93.66%`** | **`144.23` (`+12.6%`)** | **`4.420` (`+12.0%`)** | **`1,144.7 ms` (`-13.3%`)** | **`2,056.4 ms` (`-51.8%` vs APC)** | **`71.70 ms` (`-12.9%`)** | **`188/192`** | **`1.0127`** | **Auto-Adopted Incumbent** |
| Round 3 (`r3`, iso) | `L1+L2 KV-128` + `off` (`subblock_on` cache) | **`86.66%`** | **`93.66%`** | `154.87` (`+20.9%`) | `4.747` (`+20.3%`) | `1,025.4 ms` (`-22.4%`) | **`1,708.3 ms`** | `70.65 ms` | `188/192` | `1.2059` | Adopted (best P95) |
| **Round 4 (`r4`, iso)** | **`native_apc` + `off` (`native_apc` cache)** | `72.97%` | `70.24%` | **`168.13` (`+31.2%`)** | **`5.161` (`+30.8%`)** | **`744.4 ms` (`-43.6%`)** | `1,794.4 ms` | **`65.32 ms`** | **`188/192`** | **`1.3101`** | **Final Incumbent** |

**Engineering Finding (now codified in `policy_to_launch_config`)**:
- Switching between `enable_subblock_checkpoint=False` (`native_apc`) and `enable_subblock_checkpoint=True` (`subblock_on`) on the same `VLLM_CACHE_ROOT` triggers a `torch_npu` `npu_fx_compiler` AOT compile cache signature collision (`ValueError: too many values to unpack (expected 21)`). `policy_to_launch_config(..., cache_root_base=...)` now emits distinct `cache_key` / `VLLM_CACHE_ROOT` paths per mode — **verified on live `r3` (`subblock_on`) → `r4` (`native_apc`) transition with 0 collisions** (`78.40s` clean compile). Moreover, `KVExperienceBank` autonomously converged to `native_apc + off` (`S=1.3101`, `+31.2% tok/s`), matching `L2-KV` `calibrate_prefix_policy()`'s exact prediction (`subblock_hit_count=0` on this 2.5K workload).

### 5. Ascend 910C P0/P1 Silicon Validation: LES (SGLang & vLLM-Ascend #4), Chunked Prefill (`1024–8192`), & Real 2-Die `DP=2×TP=1` Sticky Prefix Routing (2026-12-29)

All experiments below were measured on `Qwen4-35B-A3B` (BF16, no MTP, Ascend 910C CANN 9.2.1):

#### A. Chunked Prefill `chunk_budget` Pareto Frontier (`TP=2`, `FULL_DECODE_ONLY` ACLGraph, `L1+L2 KV-128`)

| `chunk_budget` | 2.5K Agent `tok/s` / `goodput` / `TTFT P50` / `TTFT P95` / `TPOT P50` | Sub-1K `tok/s` / `TPOT P50` | Big-Batch `c=32` `tok/s` / `TTFT P50` / `TPOT P50` |
|---:|---|---|---|
| `1024` | `95.53` / `2.732` / `442.8 ms` / `19,377.6 ms` / `96.92 ms` | `123.05` / `111.89 ms` | `243.93` / `632.5 ms` / `113.62 ms` |
| `2048` | `120.22` / `3.667` / `445.0 ms` / `1,880.2 ms` / `113.37 ms` | `156.17` / `85.06 ms` | `291.54` / `619.9 ms` / `93.69 ms` |
| **`4096` (TTFT-opt)** | `158.38` / `4.932` / **`600.8 ms`** / **`1,469.5 ms`** / `80.52 ms` | `225.17` / `52.35 ms` | `398.12` / **`512.0 ms`** / `71.76 ms` |
| **`8192` (Throughput/TPOT-opt)** | **`194.59` (`+22.9%` vs 4K)** / **`5.983`** / `629.8 ms` / `1,978.2 ms` / **`58.16 ms`** | **`242.56`** / **`33.84 ms`** | **`423.21`** / `932.8 ms` / **`61.16 ms`** |

*Takeaway*: On Ascend 910C `FULL_DECODE_ONLY` ACLGraph, shrinking `chunk_budget < 4096` multiplies eager mixed-batch steps and kicks decode out of Full ACLGraph, hurting **both** throughput and decode TPOT. `calibrate_prefix_policy` and `candidate_kv_policies` now enforce `chunk_budget >= 4096` and expose the `4096` vs `8192` Pareto pair.

#### B. Cross-Framework LES Evaluation (`SGLang #61586` 910C Port vs `vllm-ascend #4` TP=2 & Single-Die TP=1)

- **SGLang 910C + LES (`slots=128/L`, `BreakableNPUGraphBackend`)**: Freed `15 GB/Die` (`52.61 → 37.61 GB`), expanded Mamba pool `40 → 256` (`max_reqs 8 → 51`), raised 2.5K Agent throughput **`25.34 → 55.28 tok/s` (`+118.2%`, `2.18×`)**, cut `TTFT P50` **`14.39s → 1.66s` (`-88.5%`)**, `NpuExpertCache hit=89.3%`.
- **`vllm-ascend #4` + LES (`slots=128/L`, `lookahead=2`)**: Unlocked **single-Die `TP=1`** (`35.69 GiB` weights + `12.80 GiB` KV on 1 Die, `191/192` & `192/192` correct, 0 preemptions). At `c=48`, single-Die `TP=1` achieved `139.05 tok/s` end-to-end (`206.3 tok/s` steady decode) → **`278.10 tok/s` / `412.6 tok/s` per 2 Dies** (`+70.0%` end-to-end / `+114.9%` peak over `TP=2` LES `163.64` / `192.0`).

#### C. Real 2-Die `DP=2×TP=1 LES` + Sticky Multi-Rank `L2-KV PrefixDPIndex` (NPU 3 Dies `6,7`)

| Workload (`DP=2×TP=1 LES`, shuffled arrivals) | Router | `out_tok_s` | `TTFT P95` | `TPOT P50` | `TPOT P95` | Balance `[Die6, Die7]` |
|---|---|---:|---:|---:|---:|---|
| 9-Session Multi-Turn Agent (`216 req`, `c=32`) | Round-Robin | `73.56` | `9,134.8 ms` | `377.38 ms` | `451.28 ms` | `[108, 108]` |
| 9-Session Multi-Turn Agent (`216 req`, `c=32`) | **Sticky `PrefixDPIndex` (`slack=2.0`)** | **`80.86` (`+9.9%`)** | **`7,080.6 ms` (`-22.5%`)** | **`326.52 ms` (`-13.5%`)** | **`383.03 ms` (`-15.1%`)** | `[115, 101]` (`198/216` hit) |
| 15-Tenant Big-Batch (`180 req`, `c=96 = 48/Die`) | Round-Robin | `186.09` | `19,168.6 ms` | `374.30 ms` | `409.97 ms` | `[90, 90]` |
| 15-Tenant Big-Batch (`180 req`, `c=96 = 48/Die`) | **Sticky `PrefixDPIndex` (`slack=2.0`)** | **`206.91` (`+11.2%`)** | **`12,739.1 ms` (`-33.5%`)** | **`306.02 ms` (`-18.2%`)** | **`382.56 ms` (`-6.7%`)** | `[88, 92]` (`153/180` hit) |


## Stage 3 Silicon Breakthrough: Single-Die `TP=1 LES` + `FULL_DECODE_ONLY` Breakable ACLGraph (2026-12-30)

Verified on Ascend 910C (`Qwen4-35B-A3B` BF16, 1 Die = Phy-ID 9, `vllm-ascend#4` Tiered LES `num_device_experts=128`, `chunk_budget=8192`, `compilation_config={"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","use_breakable_cudagraph":true,"cudagraph_capture_sizes":[1,2,4,8,12,16]}`):

- Key `vllm-ascend#4` constraint: ACLGraph capture requires `sparse_pipeline=False`, `lookahead=0`, and `num_tokens * top_k <= num_device_experts` (`16 * 8 = 128` for `slots=128`). Captures 6 FULL decode graphs in 64s using only `0.22 GiB` (`12.31 GiB` KV cache free on 1 Die).
- **2.5K Multi-Turn Agent (192 req)**: `44.25 -> 92.28 tok/s` (**`2.09x`**, 2-Die eq **`184.56 tok/s`**), `191/192` correct & achieved, `72.97%` cache hit, `TPOT P50 110.4 ms`, `0` preemptions.
- **Sub-1K Short (192 req)**: `61.56 -> 122.11 tok/s` (**`1.98x`**, 2-Die eq **`244.22 tok/s`**, surpassing `TP=2` non-LES ACLGraph `242.56 tok/s`), `191/192` correct & achieved, `TPOT P50 73.1 ms`, `0` preemptions.
- **Big-Batch `c=48` (96 req)**: `139.05 -> 154.31 tok/s` (**`+11.0%`**, 2-Die eq **`308.62 tok/s`**), `96/96` OK.


### 2-Die `DP=2 x TP=1 LES + Breakable ACLGraph` Closed-Loop `KVRSILoop` (2026-12-30, NPU 3 Dies 6,7)

Live multi-round `KVExperienceBank` RBF-UCB optimization over `dp_route_slack` on 2 independent Single-Die `TP=1 LES (slots=128) + Breakable FULL_DECODE_ONLY ACLGraph (bs <= 16)` replicas (`Qwen4-35B-A3B` BF16, `chunk_budget=8192`):

| Workload | Arm | Throughput (`tok/s`) | Goodput (`req/s`) | TTFT P95 (`ms`) | TPOT P50 (`ms`) | Cache Hit | Preempt | S-Score | Adopted |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| Shuffled 9-Session Agent (`216 req, c=32`) | Round-Robin baseline (`slack=0.0`) | `103.50` | `2.695` | `4,317.4` | `240.0` | `87.59%` | `0` | `1.0000` | — |
| Shuffled 9-Session Agent (`216 req, c=32`) | **RSI R1 Sticky `L2-KV` (`slack=1.0`)** | **`345.25` (`3.34x`)** | **`10.739`** | **`1,392.1` (`-67.8%`)** | **`48.1` (`-79.9%`)** | **`95.55%`** | **`0`** | **`3.6459`** | **Yes** |
| Shuffled 9-Session Agent (`216 req, c=32`) | RSI R2 Sticky `L2-KV` (`slack=2.5`) | `304.63` | `9.52` | `1,511.4` | `48.4` | `95.55%` | `0` | `3.2244` | No |
| Shuffled 15-Tenant Big-Batch (`180 req, c=96`) | Round-Robin baseline (`slack=0.0`) | `196.99` | `4.275` | `8,660.8` | `309.4` | `45.35%` | `0` | `1.0000` | — |
| Shuffled 15-Tenant Big-Batch (`180 req, c=96`) | **Adopted Sticky `L2-KV` (`slack=1.0`)** | **`223.43` (`+13.4%`)** | **`5.818` (`+36.1%`)** | **`6,690.3` (`-22.8%`)** | **`265.6` (`-14.2%`)** | **`54.42%`** | **`0`** | **`1.2424`** | **Pass** |

**Superlinear `KV Prefix Reuse x ACLGraph` Synergy**: Under `FULL_DECODE_ONLY` ACLGraph (`bs <= 16` capture cap on `slots=128`), Sticky `PrefixDPIndex (slack=1.0)` lifts prefix hits (`87.59% -> 95.55%`) and keeps both Dies balanced (`[112, 104]`), eliminating eager mixed-batch graph breaks and unlocking a **`3.34x` throughput / `5.0x` TPOT** jump over Round-Robin (and **`4.27x`** over Eager `DP=2 x TP=1 LES` `80.86 tok/s`).


### 3-Layer Full-Stack E2E Validation (`PR #6 L1/L2-KV` x `PR #7 L2-SCHED` x `PR #11 L1-DIST`, 2026-12-30)

Verified live on Ascend 910C (`Qwen4-35B-A3B` BF16, NPU 3 Dies 6,7, clean cold-start boots, 3-way merged repo `402/402` unit tests + `scope.py` 236 files):
- **Layer 1 (`L1-DIST` PR #11)**: `dp2-tp1-les` startup `FeasibilityProof = True`, **`10/10` formal invariants PASS**.
- **Layer 2 (`L2-KV` PR #6 x `L2-SCHED` PR #7)**: both `TP=1 LES (slots=128) + Breakable FULL_DECODE_ONLY ACLGraph` replicas running `ReplayScheduler` (`RSI_KV_BRIDGE=1, RSI_KV_FULL_GUARD=1, RSI_KV_AIMD=1, rank="lpm", tail_guard=256, slots=2, budget=8192`) — **`10/10` formal invariants PASS on BOTH replicas** (`rep0` 399 steps / `rep1` 462 steps, `0` preemptions, `0.0` KV leak, `2,938` prefix groups detected, `36,895` prefix blocks saved est).
- **Cold-Start Shuffled 9-Session Agent (`216 req, c=32`)**: `native_rr` `150.13 tok/s` (`TPOT P50 154.9 ms`, `goodput 4.670`) -> **Full-Stack `170.96 tok/s` (`+13.9%`)**, **`goodput 5.244` (`+12.3%`)**, **`TPOT P50 114.3 ms` (`-26.2%`)**, `215/216` correct, `0` preemptions, **paired `S = 1.1308` (`PASS`)**.
- **Diagnostic Note (Low-Pressure `c=48` Big-Batch, `max_util = 25.6%`)**: `190.60 -> 181.58 tok/s` (`S = 0.8502`, `0` preemptions) due to `slots=2` hold + `~3.7 ms/step` bridge trie overhead under zero KV pressure; motivates adding a low-utilization fast-path bypass (`util < 0.40`) and wiring PR #6 `LESMissReader` into PR #7 `KVBridge.read_expert_miss_rate()`.

### 3-Layer Full-Stack Optimization: Adaptive Fast-Path Bypass & Live `LESMissReader` Socket Bridge (910C Silicon, `PR #6 + PR #7 + PR #11`)

Building on the initial 3-layer full-stack E2E run above, we implemented and verified both targeted follow-up optimizations on **Ascend 910C** (`Qwen4-35B-A3B` BF16, 2-Die `DP=2 × TP=1 LES (128/256)` + `Breakable FULL_DECODE_ONLY ACLGraph`, `539` KV blocks/Die, `max_util=25.6%`):

1. **Two-Tier Adaptive Fast-Path Bypass in `KVBridge.enrich_snapshot()`** (`kv_bridge_fastpath_and_les_socket.patch`, 404/404 merged unit tests):
   - **Fast-Path A (`slots_full`)**: When `len(live) >= slot_cap` and `cow_guard == 0`, bypasses all trie/guard work in `<5 µs`.
   - **Fast-Path B (`low_pressure`, `cap > 128`, `free >= 50%`, `util < 40%`)**: Always skips heavy sub-block CoW & `full_guard` (cannot trigger at `<40%` util), and adaptively gates `prefix_groups` on deep cold-burst queues (`len(pending) > 6 and pending_hit_ratio < 0.55`) so sibling-prefix packing stays active for multi-turn Agent while preventing cold-anchor fragmentation on Big-Batch bursts.
2. **Live `LESMissReader` Socket Bridge + Upstream `instance_id` Drift Fix**:
   - Wired PR #6 `LESMissReader` (`\0vllm-tiered-{instance_id}`) into PR #7 `KVBridge.read_expert_miss_rate()`.
   - Diagnosed an upstream `vllm` / `vllm-ascend#4` silent mismatch: `VllmConfig.__post_init__` generates `instance_id = f"{time.time_ns()}"`, causing `NPUModelRunner` (`MissReporter`) and `ReplayScheduler` (`LESMissReader` / `Admission`) created ~127s apart to bind different socket names. Adding deterministic `RSI_LES_INSTANCE_ID` aligned both endpoints immediately.

| Variant (2-Die `dp2-tp1-les` + ACLGraph) | Agent `c=32` (`tok/s` / `TPOT P50` / `Correct`) | Big-Batch `c=48` (`tok/s` / `TPOT P50` / `TTFT P95`) | `select_mean_us` (`rep0/rep1`) | Live `LES` Telemetry (`samples` / `med` / `max` miss) | Formal Invariants |
|---|---:|---:|---:|---:|---|
| `native_rr` (Baseline) | `150.13` / `154.9 ms` / `215/216` | `190.60` / `113.4 ms` / `8,587 ms` | `0` | N/A | `20/20` PASS |
| `fullstack` (Pre-opt `PR #6+#7+#11`) | **`170.96`** (`+13.9%`) / `114.3 ms` / `215/216` | `181.58` (`-4.7%`) / `120.6 ms` / `9,267 ms` | `3,653 / 3,751 µs` | `0` / `0.0%` / `0.0%` | `20/20` PASS |
| `fullstack_opt` (Fast-Path A+B always skip groups) | `153.90` / `148.9 ms` / `212/216` | **`207.34`** (`+8.8%` vs native, `+14.2%` vs pre-opt) / **`99.9 ms`** / **`8,130 ms`** | **`1,010 / 1,012 µs`** (`3.6×`, P50 `368 µs` **`10.2×`**) | `0` (before `RSI_LES_INSTANCE_ID`) | `20/20` PASS |
| `fullstack_opt3` (**Adaptive Fast-Path + Live `LESMissReader`**) | **`156.74`** (`+4.4%` vs native) / `131.7 ms` / **`215/216`** (`S=1.0045` PASS) | **`197.83`** (**`+3.8%`** vs native, **`+9.0%`** vs pre-opt) / **`100.8 ms`** / **`8,349 ms`** (`S_vs_prev=1.0935` PASS) | **`1,330 / 1,404 µs`** (`2.7×`, `247` skips/rep) | **`326 / 391` DGRAM** · steady med **`1.57%`** (**`98.43%` hit**) · cold peak **`53.73%`** (auto `critical` throttle `1` step, `0` preempt) | **`20/20` PASS** |

- Clean 230-line `L2-SCHED` patch exported for PR #7 integration: `/data_work/codex_kv_baseline_20261215/fullstack_6_7_11_20261230/kv_bridge_fastpath_and_les_socket.patch`.

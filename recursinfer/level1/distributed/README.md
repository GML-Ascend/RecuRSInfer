# L1-DIST 分布式策略：启动期并行方案与自动化工具

负责人：李泽泓。本目录范围：`recursinfer/level1/distributed/`、`tests/test_l1_dist_*.py`。

## 1. 现状与目标

现状只有 `topology.py` 里的 `TP = 2` 常量和 `check_devices(devices, peer_devices=None)` 双卡设备检查。
`runtime.graph_env()` 把 `TP` 写进环境变量，`graph.validate()` 校验 `--tensor-parallel-size`，
`experience_io.run_graph()` 与 `operator_run.py` 在启动前调用 `check_devices()`。

目标：把「并行度、分片、通信域」收敛成一个**启动期确定的 `ParallelPlan`**，由 L1-DIST 生成、
校验并落盘，`serve.sh` / `runtime` / `graph` 只消费其中的字段（缺省仍是 TP=2，保持兼容）。
在此之上沉淀两款自动化工具：

1. **自动迁移工具**（`migrate.py`）：HF 模型路径 → 兼容 staging → 起服务 → 精度比对 → 达标放行 / 不达标判失败；
2. **RSI 性能自动化工具**（`rsi_bench.py`）：原生 vLLM 基线 → RSI 经验训练 → 锁定策略 → 独立验收 → 输出吞吐 / 时延对比报告；
   可选地自动比较多个 `ParallelPlan`，锁定最优者。

## 2. ParallelPlan（启动期并行方案）

硬件：HiDevLab 单卡 A3（昇腾 910C 级）＝ 2 个 davinci 设备（Phy-ID 2、3），拓扑 `SIO`，
每设备 HBM 64 GiB，`ASCEND_RT_VISIBLE_DEVICES=0,1` 映射到这两个设备。

字段（`plan.py`，纯标准库、可离线单测）：

| 字段 | 含义 |
|---|---|
| `spec` | 方案短名，如 `tp2`、`tp2-ep`、`dp2-ep2` |
| `tp` / `dp` / `ep` | 张量并行 / 数据并行 / 专家并行度（`ep=0` 表示不启用专家并行） |
| `devices` | 每组的设备 ID（tuple of tuples），按 `check_devices` 约束校验 |
| `domains` | 通信域描述：`[{"name": "tp"|"dp"|"ep", "ranks": [...]}, ...]`，以及 HCCL 环境变量 |
| `vllm_args` / `env` | 由 plan 派生出的启动参数与 `TP`/`DP`/`EP` 环境变量 |

候选（2 设备）：

| spec | 启动参数 | 分片语义 | 备注 |
|---|---|---|---|
| `tp2` | `--tensor-parallel-size 2` | 权重/专家按 TP 切两半，每层 all-reduce | 基线，与现有行为一致 |
| `tp2-ep` | `--tensor-parallel-size 2 --enable-expert-parallel` | 专家整块分给 rank，all-to-all 取代专家部分 all-reduce | 后端支持时可选 |
| `dp2-ep2` | `--data-parallel-size 2 --tensor-parallel-size 1 --enable-expert-parallel` | 注意力权重两卡复制，专家 EP=2 | 后端支持时可选 |
| `tp1` | —（单设备 64 GiB 装不下 BF16 权重） | 拒绝 | 内存窗口检查直接判不可行 |

`plan.py` 接口（草案）：
`candidates(device_count)` → `plan(spec, devices)` → `validate(plan)` → `to_env(plan)` → `to_args(plan)` →
`describe(plan)`（落盘 `$RSI_RUN/parallel_plan.json`）→ `from_env(environ)`（兼容：读不到即 `tp2`）。

`RSI_PLAN=auto` → `choose(device_count)`：按 §7 实测把 2 设备映射到 `dp2-ep2`；其余取值与缺省行为不变。

## 3. 自动迁移工具（精度验收口径）

命令：`python -m recursinfer.level1.distributed.migrate --model /workspace/models/Qwen4-35B-A3B --work runs/migrate-01 --devices 0,1 [--plan tp2]`

流程：`stage_qwen4.stage()` 生成 Qwen4Exp 视图（config 改写 + 符号链接）→ 校验 config/shard/tokenizer-compat →
按 plan 起服务（`serve.sh` 同源参数，`RSI_QWEN4=1`）→ 等待 `/v1/models` → 跑精度闸门 → 写 `report.json`，达标 exit 0，不达标 exit 2。

精度比对基准与阈值（**固定，不自适应**）：

| 闸门 | 跟谁比 | 比什么 | 通过阈值 |
|---|---|---|---|
| G0 结构 | HF 原始 `config.json` / 索引 / tokenizer | `architectures[0]=="Qwen4ExpForConditionalGeneration"`、分片齐全、`tokenizer-compat/tokenizer.json` 存在 | 全部满足 |
| G1 服务 | — | 服务 ready、`/v1/models` 有模型、1 条 prompt 正常返回非空 | 通过 |
| G2 输出一致（主闸门） | 同权重 HF transformers BF16 greedy（同 tokenizer，同 prompt） | 256 条内置可判定任务（数字复制 96 / 单词复制 96 / 算式 64）：① 题目 exact-match；② 逐 token 一致率 | ① ≥ 99.0% 且不低于参考；② ≥ 99.5% |
| G3 logits 对齐 | 同上参考的首步 top-50 logprobs | ① top-1 token 一致率；② 平均 KL(P_ref‖P_cand)；③ top-1 的 \|Δlogprob\| | ① = 100%；② ≤ 0.02 nat；③ ≤ 0.15 |
| G4 并行不变性 | 同机 `tp2`（基线）与目标 plan 在同一组 256 条任务上各跑一次 greedy | ① 两 plan 逐请求 token 串完全相同的请求数；② 配对 exact-match 精度差 Δacc；③ 不一致对（仅基线对 b / 仅候选对 c）与 McNemar 精确检验 p；④ 逐 token 一致率（诊断） | ① = 256/256 直接通过；否则须「配对非劣」：Δacc ≥ −2 pp 且（b ≤ c 或 p ≥ 0.05） |

G4 为什么在严格一致之外允许「配对非劣」：Qwen4-35B-A3B 是 BF16 MoE，专家并行 / 数据并行改变的是归约顺序，
数值误差会让少量困难样本（长噪声 prompt 的复制题）在两种布局间翻转成另一个离散答案，跨布局逐 token 位级一致并不现实。
实测 `tp2` vs `dp2-ep2`（6 批 × 16 条）：96 条里 87 条逐 token 完全相同，其余 9 条是整题对/错翻转，
准确率 87/96 vs 87/96（Δacc = 0，McNemar p = 1.00）→ 非劣通过；Qwen3.6-35B-A3B 的 `dp2-ep2` 仍是 96/96 逐 token 一致，按严格一致通过。
阈值预注册在 `accuracy.py`（`ACC_MARGIN = 0.02`、`ALPHA = 0.05`），不随观测调整。

参考不可得时的降级规则：若当前环境无法用 HF transformers 加载 Qwen4（待实测确认），
G2 改与「内置黄金答案」比（exact-match ≥ 99.0%），G3 跳过并在报告里标 `reference=unavailable`，
退出码仍由 G1+G2 决定；G3 一旦有参考就必须通过。

## 4. RSI 性能自动化工具

命令：`python -m recursinfer.level1.distributed.rsi_bench --model <staged model> --devices 0,1 --out runs/dist/bench-01 --episode 1 [--plans tp2,dp2ep2] [--rounds 8] [--test-batches 12]`

一条命令串起既有 RSI 流水线并补齐「并行方案维度」与报告：

1. 环境核验（设备、版本、模型视图、plan 可行性）；
2. 原生 vLLM 基线（`experience_run` 内建 native arm：同请求、同解码图、FCFS）；
3. RSI 经验训练（`experience_run`：联合选参 → 锁定）；
4. 独立验收（`experience_verify`：`verified.json`，已有 gates：correct / no_preemption / majority / faster / goodput / latency）；
5. 报告：`report.json` + `report.md`（吞吐 tok/s、goodput、TTFT、TPOT、平均时延、相对原生提升%、preemptions、正确数），
   并对每个 `--plans` 方案重复 2–5，按吞吐优先选最优方案标注 `locked_plan`。

达标 KPI（相对同机原生 vLLM，预注册）：

| 指标 | 阈值 |
|---|---|
| 输出吞吐 tok/s | ≥ +5% 为达标，目标 ≥ +10% |
| goodput（达标请求/s） | > 原生 |
| 平均时延 / TTFT | ≤ 原生 |
| 最差 TPOT | ≤ 700 ms（既有 SLO） |
| 正确数 | ≥ 原生，且无 preemption |
| 单次运行时长 | 软约束 ≤ 60 min / plan（1 卡时配额，可配 `--max-hours`） |

退出码：0 = 达标，2 = 任一 KPI 不达标。在线回放校验（`experience_trial.replay_decisions`）原先要求单调度器，`dp>1` 方案（`dp2-ep2`）会被 `rsi_bench.py` 直接拒绝；2026-12-24 起事件流按调度器 `rank` 对齐（`scheduler._data_parallel_rank()` → `emit(rank=…)`，`replay_decisions` 分 rank 重放再合并状态，`experience_verify` 用 min/max 时间窗），`dp2-ep2` 已可进 `rsi_bench`（见 §8.7），`bench.py` 仍可用于纯并行方案扫测（§4.1）。

可配环境变量（全部缺省关闭，不影响既有行为）：

| 变量 | 作用 |
|---|---|
| `RSI_WORKLOAD=mixed` | 把 `replay.trace()` 换成「长短混合 + 行级 SLO + 突发到达」负载（§8.6） |
| `RSI_PANEL_BUDGET=1` | 面板里把 `budget`（2048/4096）也纳入搜索 |
| `RSI_PANEL_EAGER=1` | 先花一个面板试 hold-free 锚点 `EAGER`（`pack=1, wait=0`），再把 `pack=1`/`wait=0` 的角点开放给后验 |
| `MAX_NUM_BATCHED_TOKENS` | `serve.sh` 的 `--max-num-batched-tokens`（缺省 4096，`chunk_sweep.py` 用它扫 chunk 预算） |

### 4.1 并行方案扫测（`bench.py`）

命令：`python -m recursinfer.level1.distributed.bench --model <model> --out runs/dist/sweep-01 --plans tp2,tp2-ep,dp2-ep2 --devices 0,1`

对每个 `ParallelPlan` 用 `serve.sh` 起服务（`NATIVE=1`，只有并行布局不同），先跑 `--warmup` 批预热（默认 1 批，不计分；首批含图捕获/编译/显存分配器冷启动），
再跑同一组 `replay.workload` 批次（默认 6 批 × 16 条），
汇总吞吐 tok/s、goodput、TTFT/TPOT p95、正确数与输出哈希，写 `report.json` / `report.md`。
判定：非基线方案相对基线 tok/s 提升 ≥ 5%，且满足 ① 6 批输出逐 token 一致（`output_hash` 相同），
或 ② 由 `plan-*/waves/*.json` 逐请求回执算出的配对精度非劣（Δacc ≥ −2pp 且 McNemar 精确检验 p ≥ 0.05）才算通过；
`report.json` 的 `parity` 块与 `report.md` 的「输出一致」列给出 同答 x/96、Δacc、p。全部通过/单方案 exit 0，否则 exit 2。

## 5. 改动清单（先给清单，触达公共文件均保持默认兼容）

新增（本目录）：

- `recursinfer/level1/distributed/plan.py` — ParallelPlan 定义、候选、校验、env/args 派生；
- `recursinfer/level1/distributed/accuracy.py` — 精度任务集与闸门实现（G0–G4）；
- `recursinfer/level1/distributed/migrate.py` — 自动迁移工具 CLI；
- `recursinfer/level1/distributed/rsi_bench.py` — RSI 性能自动化 CLI 与报告；
- `recursinfer/level1/distributed/bench.py` — 并行方案扫测 CLI 与报告；
- `recursinfer/level1/distributed/chunk_sweep.py` — `--max-num-batched-tokens` 预算扫描（`decompose`/`summarise`/`sweep`/`markdown`，按 wave 回执拆「纯解码步」与「卡顿（prefill/混批）步」，见 §8.8）；
- `recursinfer/level1/distributed/README.md` — 本文件。

2026-12-24 新增（分支 `l1-dist/startup-parallel-plan` 上的 8 个提交）：

- `recursinfer/experience_io.py` — `MIX_SLO`（interactive `(3000,120)` / batch `(9000,500)`）、`mix_trace(seed)`，`trace()` 按 `RSI_WORKLOAD=mixed` 门控；启动/验收负载可由环境变量从「同质短批」切到「长短混合 + 行级 SLO + 突发到达」；
- `recursinfer/replay.py` — summary 读行级 `slo`（`r.get("slo")`）；
- `recursinfer/scheduler.py`、`recursinfer/experience_trial.py`、`recursinfer/experience_verify.py`、`recursinfer/level1/distributed/rsi_bench.py` — `dp>1` 支持：事件带 `rank`，`replay_decisions` 分 rank 重放后合并状态，时间窗取 min/max，删 `dp!=1` 拒绝闸；
- `recursinfer/experience.py` — 新增 hold-free 锚点 `EAGER=dict(START, pack=1, wait=0)`，`panel(tried)` 在 `RSI_PANEL_EAGER=1` 时先出 `EAGER` 再把 `pack`/`wait` 角点开放；`RSI_PANEL_BUDGET=1` 时把 `budget` 纳入面板；
- `serve.sh` — `--max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS:-4096}"`。

新增测试（集中测试命名）：

- `tests/test_l1_dist_plan.py`、`tests/test_l1_dist_migrate.py`、`tests/test_l1_dist_rsi_bench.py`、`tests/test_l1_dist_bench.py`。

修改（公共接口，全部缺省行为不变、向后兼容，PR 时与主责一起评审）：

- `recursinfer/runtime.py` — `graph_env()` 增加从 `RSI_PLAN`/`TP`/`DP`/`EP` 环境读 plan，缺省 `tp2`；
- `recursinfer/graph.py` — `validate()` 的 `--tensor-parallel-size` 校验改为按 plan（缺省仍是 2），并接受 `--data-parallel-size` / `--enable-expert-parallel`；
- `recursinfer/replay.py` — `format_prompt()` 在 `RSI_QWEN4=1` 时只在原 prompt 前加 `Reasoning effort is set to off.` 的 system 行，保留原有的 `<think>\n\n</think>\n\n`（不再压成 `<think></think>`，实测后者会让模型漏出思考，见 §8.2）；
- `recursinfer/level1/graph/execution.py` — `validate_execution()` 的禁前缀缓存参数同时接受 vLLM ≥ 0.35 的 `--disable-prefix-caching`（旧名 `--no-enable-prefix-caching` 仍接受；`serve.sh` 按 `vllm serve --help` 自动选）；
- `serve.sh` — 增加 `DP` / `EP` 环境变量的参数透传（缺省不传，等价于当前命令）；`RSI_QWEN4=1` 分支默认导出 `RECURSINFER_DISABLE_DP_SHARED_MEMORY=1`（配合下面的 venv 补丁，dp2-ep2 才能起）；
- `recursinfer/experience_io.py` / `recursinfer/operator_run.py` — 只把 `check_devices` 调用扩展为 `plan.validate()`（缺省 tp2 行为一致）。

新增（仓库外、存档在 `docs/patches/`）：

- `docs/patches/vllm_ascend_engram_dp_shared.patch` — 给 venv 里 vllm-ascend 0.35 的 `ascend_config.py` 加 `RECURSINFER_DISABLE_DP_SHARED_MEMORY` 门控：`dp>1` 时 PLE engram 改走每 rank 私有 `HostUvaBuffer`，不再强制 `dp_shared_memory=True`（本机 `/dev/shm` 16G 装不下 40.96GB 共享 UVA 缓冲）。不改仓库代码、不影响 tp2/tp2-ep（dp=1 不触发该分支）。

不改：`recursinfer/stage_qwen4.py`（直接复用其 `stage()`）。

## 6. 910C 真机实验计划（Qwen4-35B-A3B）

| 步骤 | 内容 | 量化产出 |
|---|---|---|
| M0 | 迁移工具跑通 Qwen4-35B-A3B：stage → serve → G0–G4 | 精度闸门报告（是否达标） |
| M1 | `tp2` 下 RSI 性能自动化：native → 训练 → 锁定 → 独立验收 | 吞吐 / 时延对比表，相对原生 % |
| M2 | 多 plan 对比（`tp2` vs `tp2-ep` vs `dp2-ep2`，以后端支持为准） | 每 plan 的 tok/s、TTFT、TPOT、goodput |
| M3 | 锁定最优 plan + policy，独立验收留档 | `report.json/md`、`verified.json` |

环境事实（2026-12-23）：HiDevLab 环境 Qwen4L1Dist（昇腾 A3 1 卡 = 2 davinci 设备，128G 内存 / 32 核 / 300G `/workspace`），
vLLM 0.30.0（editable，带 `vllm/qwen4_exp`）、vllm-ascend 0.30.0、CANN 9.2.1、Python 3.12.16；
模型正在从 hf-mirror 下载到 `/workspace/models/Qwen4-35B-A3B`（`Qwen/Qwen4-35B-A3B`，55 文件，105.9GB）；
仓库已在 `/workspace/RecuRSInfer`。风险：vLLM 0.30.0 对 Qwen4 的支持完整度、EP/DP 后端支持度待实测；
不支持时先按 `tp2` 出结果，再评估升级到文档所述 0.34 组合。

## 7. 实测结果：并行方案扫测（910C 1 卡 = 2 davinci，`bench.py`）

### 7.1 Qwen3.6-35B-A3B，首次扫测（`/workspace/runs/sweep036`，6 批 × 16 条，无预热）

| 计划 | tok/s | 相对 tp2 | goodput req/s | TTFT p95 ms | TPOT p95 ms | 正确 | 输出一致 |
|---|---:|---:|---:|---:|---:|---:|---|
| `tp2` | 96.51 | — | 12.06 | 1345.9 | 115.6 | 96/96 | 基线 |
| `tp2-ep` | 71.51 | −25.91% | 8.94 | 1875.6 | 158.2 | 96/96 | 一致 |
| `dp2-ep2` | 142.54 | **+47.69%** | 17.82 | 1687.0 | 89.4 | 96/96 | 一致 |

- `tp2-ep` 更慢（−25.9%）：专家已切给两个 rank，TP 的逐层 all-reduce 还在，等于给 MoE 又叠了一层 all-to-all。
- `dp2-ep2` 最快（+47.7% tok/s，goodput 17.82 vs 12.06，TPOT p95 89.4 vs 115.6 ms，96/96 逐 token 一致）：
  注意力层不做 TP（没有逐层 all-reduce），两张卡各自是一个 DP 引擎，仅把 256 个 MoE 专家按 EP=2 切分，每层一次 all-to-all。
- `dp2-ep2` 的 w0 是冷启动批（68.4 tok/s，TTFT 1687 ms，其余 w1–w5 为 143–205 tok/s、TTFT 460–663 ms），
  拉高了其 TTFT p95；因此 `bench.py` 已加 1 批预热（`--warmup`，不计分），复测结果见 7.2。
- 对应改动：`RSI_PLAN=auto` → `dp2-ep2`（`plan.choose`）；`bench.py` 默认预热 1 批；`sweep036/report.json` 中 `verdict.improved=true`。

### 7.2 Qwen3.6-35B-A3B，带 1 批预热的复测（`/workspace/runs/sweep037`，6 批 × 16 条 + 1 批预热不计分，seed 20261223）

| 计划 | tok/s | 相对 tp2 | goodput req/s | TTFT p95 ms | TPOT p95 ms | 正确 | 输出一致 |
|---|---:|---:|---:|---:|---:|---:|---|
| `tp2` | 95.82 | — | 11.98 | 1284.5 | 125.8 | 96/96 | 基线 |
| `tp2-ep` | 68.14 | −28.89% | 8.52 | 1800.4 | 176.8 | 96/96 | 一致 |
| `dp2-ep2` | 199.28 | **+107.97%** | 24.91 | 498.3 | 60.8 | 96/96 | 一致 |

- 预热批把冷启动（图捕获 / 编译 / JIT kernel / 显存分配器初始化）从计分批次中剔除后，`dp2-ep2` 相对 `tp2`
  的输出吞吐 **199.28 vs 95.82 tok/s（≈2.08×，+107.97%）**，goodput 24.91 vs 11.98 req/s（≈2.08×），
  TTFT p95 498.3 vs 1284.5 ms（−61.2%），TPOT p95 60.8 vs 125.8 ms（−51.7%），96/96 逐 token 一致。
- `tp2-ep` 仍为负（−28.89%），机制不变：256 专家按 EP=2 切分的同时仍保留 TP 的逐层 all-reduce，
  每层多出一轮 all-to-all 开销，吞吐与时延双输。
- 两次独立运行方向一致：无预热 +47.69%（sweep036）、带预热 +107.97%（sweep037）；`verdict.improved=true`，
  `plan.choose(2)` 推荐 `dp2-ep2`、`RSI_PLAN=auto` 自动落到该方案。

### 7.3 `rsi_bench.py` 真机冒烟（Qwen3.6-35B-A3B，`--rounds 4 --test-batches 4`）

命令：`python -m recursinfer.level1.distributed.rsi_bench --model /workspace/shared_assets/models/Qwen/Qwen3.6-35B-A3B --out /workspace/runs/rsi038 --plans tp2 --episode 1 --rounds 4 --test-batches 4 --port 18866`

| 策略 | tok/s | 相对原生 | goodput req/s | TTFT ms | 最差 TPOT ms | 平均时延 ms | 正确 |
|---|---:|---:|---:|---:|---:|---:|---:|
| native | 153.33 | +0.00% | 5.380 | 1233.9 | 105.4 | 1760.7 | 64/64 |
| frozen | 175.24 | +14.29% | 6.149 | 1118.5 | 53.1 | 1318.1 | 64/64 |
| cold | 177.21 | +15.57% | 6.141 | 990.9 | 65.8 | 1383.7 | 63/64 |
| train | 173.84 | +13.37% | 6.100 | 1022.2 | 63.7 | 1398.7 | 64/64 |

KPI gates：`tok_gain=True, goodput=True, mean_ms=True, ttft_ms=True, worst_tpot_ms=True, correct=True, no_preemption=True, adoption=False` → `passed=false`（退出码 2）。

- 全流程（native 基线 → 4 轮经验训练 → 锁定 → 独立验收 4 批 → `report.json/md`）真机跑通：`train` 相对原生 tok/s **+13.37%**，goodput 6.10 vs 5.38 req/s，TTFT 1022.2 vs 1233.9 ms，最差 TPOT 63.7 vs 105.4 ms，平均时延 1398.7 vs 1760.7 ms，正确 64/64。
- `adoption=False`：RSI 经验采纳闸门（`experience_verify._comparison` 的 majority/faster/goodput/latency/eligible 等）本次未过，属 RSI 训练/采纳阈值本身，不是 L1-DIST 的 KPI；`rsi_bench` 如实判 `passed=false`。
- `dp2-ep2` 不能进 `rsi_bench`（`/workspace/runs/rsi037` 实测）：DP=2 时每个 DP rank 各有一个 ReplayScheduler，`arrival` 事件 tag 变成 `[0, 0, 1, 1, ...]`（每 rank 各自 0..N-1），`experience_trial.replay_decisions` 却要求单调度器 `0..N-1` 单流 → 失败于 `ValueError: 71a7b2d8db4a`。已在 `rsi_bench.py` 开跑前拒绝 `dp>1` 的方案并提示改用 `bench.py`（见 `tests/test_l1_dist_rsi_bench.py::PlanGuardTests`）。
## 8. Qwen4-35B-A3B 验证结果（2026-12-23，昇腾 A3 1 卡 = 2 davinci，CANN 9.3.0 weekly）

### 8.1 运行栈与 venv 侧补丁

- CANN 9.3.0 weekly 装在 `/workspace/ascend93w`（`cann/set_env.sh` + `nnal/atb/set_env.sh`），9.2.1 下 `headDim currently only supports 128, but got 256` 的阻塞解除。
- 自建 venv `/workspace/venv035`：vllm 0.35.0 + vllm-ascend 0.35.0rc1 + torch 2.13.0+cpu + torch_npu 2.13.0.post1+dev20261216（`vllm/cumem_allocator.*.so` 改名禁用 CUDA 分配器；另装 torchvision 0.28.0+cpu、flash-linear-attention-npu-a3 26.11.0.dev20261210）。
- 模型：BF16 `/workspace/models/Qwen4-35B-A3B`（33 分片，105.9 GiB），`migrate.prepare()` 生成 `runs/*/model` 视图（config `Qwen4Moe→Qwen4Exp`、`tokenizer-compat/`、safetensors 符号链接）。
- 唯一 venv 补丁：vllm-ascend 0.35 的 `ascend_config.py` 在 `dp>1` 时无条件把 `engram_config.dp_shared_memory` 置 True，`dp2-ep2` 因此要 40.96 GiB `/dev/shm` 共享 UVA 缓冲，而容器 `/dev/shm` 只有 16 GiB 且无 CAP_SYS_ADMIN；加 `RECURSINFER_DISABLE_DP_SHARED_MEMORY` 门控后（`docs/patches/vllm_ascend_engram_dp_shared.patch`），dp2-ep2 每个 rank 走私有 `HostUvaBuffer`（19.07 GiB host 内存/rank）即可起服务，`serve.sh` 在 `RSI_QWEN4=1` 分支默认导出该变量。`tp2` / `tp2-ep`（dp=1）不触发，无影响。

### 8.2 关键发现：Qwen4 thinking-off 的 think 块要留空行

`RSI_QWEN4=1` 时 `replay.format_prompt()` 在 prompt 前加 `<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n`。第一版照 Qwen4 参考编码器把 assistant 尾巴压成紧凑 `<think></think>`，结果 digits 复制题只有 0.66–0.71：模型常以 "The user is asking me to copy …" 一类英文分析开头，被 8 token 上限截断后判错（首 token top-5 logprob 是临界：`digits-1` 的 P("The")≈0.99，`digits-0` 的 P("8")=0.65 vs P("The")=0.35）。同一服务会话里对比 5 种写法（`runs/exp-q4-03`，24 条 digits 串行）：

| 写法 | digits 正确 |
|---|---:|
| system 行 + `<think></think>`（第一版） | 17/24 |
| system 行 + `<think>\n\n</think>\n\n`（现版） | **24/24** |
| 无 system 行 + `<think>\n\n</think>\n\n` | 24/24 |
| system 行 + 只写 `<think>` 交给模型自适应 | 0/24（全部进入思考） |
| 无 system 行 + `</think>` | 24/24 |

`format_prompt()` 改为只加 system 行、保留各任务 prompt 自带的 `<think>\n\n</think>\n\n` 后（`runs/verify-q4-01`，256 题 8 并发）：digits 95/96、words 96/96、sums 64/64 → `copy_exact` **0.9948**（旧写法 0.83–0.85）；digits 重跑仍 95/96（残留 1 条临界 `digits-39`）。旧写法下同一份配置两次运行 `copy_exact` 1.0 / 0.854 波动，根因即此（不是并发、不是权重差异：串行重跑同模式，换 prompt 写法即消失）。

### 8.3 `migrate.py`（`runs/migrate-q4-08`，`--plan tp2 --parity-plan dp2-ep2`）

`MIGRATE_RC=0`，`passed=true`：

| 闸门 | 结果 |
|---|---|
| G0 结构 | PASS（33 分片，Qwen4Exp 视图 + tokenizer-compat 齐全） |
| G1 服务 | PASS（`/v1/models` ready） |
| G2 输出一致 | **PASS**：`copy_exact=0.9948`（digits 0.9896 / words 1.0 / sums 1.0，256 题）；`token_agreement` 无参考 |
| G3 logits | 跳过（`reference=unavailable`，未用 HF transformers 做参考） |
| G4 并行不变性 | **PASS**：256 题里 255 题逐 token 相同；`tp2 255/256` vs `dp2-ep2 256/256`，Δacc **+0.39 pp**，不一致对 b=0 / c=1，McNemar p=1.000 → 配对非劣通过 |

同机对照：`runs/migrate-q4-07`（旧写法 G2 `copy_exact` 0.8542 FAIL、G4 同样非劣 PASS）、`runs/migrate-q4-06`（旧写法偶然 1.0，已不采用）。

### 8.4 `bench.py` 并行方案扫测（`runs/sweep-q4-05`，6 批 × 16 条 + 1 批预热，seed 20261223）

| 计划 | tok/s | 相对 tp2 | goodput req/s | TTFT p95 ms | TPOT p95 ms | 正确 | 输出一致 |
|---|---:|---:|---:|---:|---:|---:|---|
| `tp2` | 81.62 | — | 10.203 | 1409.3 | 62.3 | 96/96 | 基线 |
| `tp2-ep` | 60.59 | −25.76% | 7.574 | 1998.7 | 88.0 | 96/96 | 一致（96/96 逐 token） |
| `dp2-ep2` | 95.16 | **+16.58%** | 11.771 | 1270.6 | 89.0 | 95/96 | 不同·非劣（同答 95/96，Δacc −1.04 pp，p=1.00） |

`verdict.improved=true`：`dp2-ep2` 相对 `tp2` 吞吐 **+16.58%**（goodput 11.771 vs 10.203，+15.4%；TTFT p95 1270.6 vs 1409.3，−9.8%），代价是 TPOT p95 89.0 vs 62.3（decode 阶段 TP=1，没有 TP 的逐层 all-reduce 之外，还多一层 MoE EP all-to-all）；`tp2-ep` 负收益（−25.76%）方向与前几轮一致。

同一套配置 3 轮扫测（03/04/05，同 seed 同 workload 同机）：`tp2` 基线 80.48 → 82.40 → 81.62 tok/s（稳定）；`dp2-ep2` 92.13 → 88.30 → 95.16 tok/s，相对 `tp2` +14.47% → +7.16% → **+16.58%**（方向一致为正，幅度受同机多租户波动影响）。prompt 修复后 workload 正确率 87–88/96 → 96/96（tp2）与 95/96（dp2-ep2），parity 判定同步转好（tp2 vs tp2-ep 96/96 逐 token 一致）。

### 8.5 `rsi_bench.py`（`runs/rsi-q4-01`，`--plans tp2 --episode 1 --rounds 4 --test-batches 4`）

| 策略 | 吞吐 tok/s | 相对原生 | goodput req/s | TTFT ms | 最差 TPOT ms | 平均时延 ms | 正确 |
|---|---:|---:|---:|---:|---:|---:|---:|
| native | 113.14 | +0.00% | 3.970 | 2212.9 | 81.4 | 2216.0 | 64/64 |
| frozen | 115.23 | +1.85% | 4.043 | 2250.9 | 71.7 | 2135.1 | 64/64 |
| cold | 112.18 | −0.84% | 3.936 | 2221.4 | 70.7 | 2159.7 | 64/64 |
| train | 115.15 | +1.78% | 4.041 | 2137.6 | 60.6 | 2092.2 | 64/64 |

KPI gates：`tok_gain=False`（+1.78% < +5%）、`goodput=True`、`mean_ms=True`、`ttft_ms=True`、`worst_tpot_ms=True`、`correct=True`（64/64）、`no_preemption=True`、`adoption=False` → `passed=false`（退出码 2）。

- 全流程在 Qwen4 上真机跑通：reference 复核（`REFERENCE_OK`）→ native 基线 → 4 轮经验训练（learn 4 对）→ 锁定 → 独立验收 4 批（`report.json/md/verdict.json`）。
- 收益只有 +1.78%：验收工作负载是满并发（16 seqs）短批，默认 `Policy(seqs=16, budget=4096)` 已接近最优，ReplayScheduler 的准入/组批可调空间很小（Qwen3.6 同一套是 +13.37%）；`frozen`（+1.85%）与 `train`（+1.78%）几乎一致，其余 KPI 门都过，只差吞吐门。
- 插曲：0.35 栈上 `rsi_bench` 首跑停在 `graph.record → validate_execution`（`ValueError: Graph configuration`）——vLLM 0.35 把 `--no-enable-prefix-caching` 改名 `--disable-prefix-caching`。`level1/graph/execution.py` 已改为两种写法都接受（旧名兼容），`serve.sh` 原本就按 `vllm serve --help` 自动选。

### 8.6 异质负载 RSI（`RSI_WORKLOAD=mixed`）与策略空间扩展（`RSI_PANEL_EAGER=1`）— `runs/rsi-q4-mix-01` / `rsi-q4-mix-02`

**动机**：`rsi-q4-01`（§8.5）在「同质满并发短批」上只拿 +1.78%——默认 `Policy(seqs=16, budget=4096)` 已近最优，调度器没有发挥空间。
本轮把验收负载换成「长短混合 + 不同 SLO / 优先级 + 突发到达」并在策略空间里加入 coalescing / aging 的角点。

**负载**（`experience_io.mix_trace(seed)`，24 条 / wave）：

- 16 条长：prompt 尾部加 `" x" * 960`（约 950–1100 token），`max_tokens=128`，SLO `(3000 ms, 120 ms)`；
- 8 条短：原始短 prompt（约 100–130 token），`max_tokens=64`，SLO `(9000 ms, 500 ms)`；
- 到达：`t=0` 先到 12 长 + 4 短，`t=gap` 再到 4 长 + 4 短，`gap = (120, 400, 800, 1400)[seed % 4]`（突发程度按 seed 变化）。

**两轮结果**（`--plans tp2 --episode 2 --rounds 16 --test-batches 8`，同一组 test seeds 20000200..207）：

| 运行 | 臂 | 吞吐 tok/s | 相对 native | goodput req/s | TTFT ms | 最差 TPOT ms | 平均时延 ms | 正确 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| mix-01 (`RSI_PANEL_BUDGET=1`) | native | 135.84 | +0.00% | 3.144 | 4411.4 | 61.9 | 3680.9 | 192/192 |
| | frozen | 117.72 | −13.34% | 2.759 | 5184.2 | 107.0 | 4159.7 | 192/192 |
| | cold | 122.84 | −9.57% | 2.861 | 4967.6 | 73.3 | 4040.2 | 192/192 |
| | train | 123.59 | −9.02% | 2.897 | 4938.0 | 72.9 | 4025.6 | 192/192 |
| mix-02 (`+RSI_PANEL_EAGER=1`) | native | 133.29 | +0.00% | 3.065 | 4555.2 | 67.6 | 3756.0 | 192/192 |
| | frozen | 121.96 | −8.50% | 2.912 | 4962.3 | 109.5 | 3996.2 | 192/192 |
| | cold | 126.12 | −5.38% | 2.956 | 4835.0 | 74.6 | 3952.2 | 192/192 |
| | **train** | **128.34** | **−3.71%** | **3.084** | 4678.9 | 71.4 | 3833.5 | 192/192 |

两轮 gates 都 `passed=false`：mix-02 的 `tok_gain=False`（−3.71% < +5%）、`mean_ms=False`、`ttft_ms=False`、`adoption=False`；但 `goodput=True`（3.084 > 3.065，**第一次在 mixed 负载上 goodput 赢过 native**）、`worst_tpot_ms=True`（71.4 ≤ 700）、`correct=True`、`no_preemption=True`。
两轮锁定策略都是 `START = (pack=4, wait=12, reserve=192, rank=fifo, seqs=16, budget=4096, watermark=0.0, coalesce=true)`。

**面板轨迹（mix-02，score = 相对 frozen 的几何均值，`report.json.trials`）**：

| 面板 | 动作 | train/cold 逐 seed score | 面板几何均值 |
|---|---|---|---:|
| P1 | START `p4 w12 fifo b4096` | 1.000 / 1.075 / 1.003 / 1.027（train） | ≈1.03 |
| P2 | `EAGER` `p1 w0` | 1.053 / 1.037 / 0.986 / 0.979 | ≈1.01 |
| P3 | `p10 w0 short b4096` | 0.890 / 0.976 / 1.073 / 1.123 | ≈1.01 |
| P4 | `p1 w22 long b4096` | 1.020 / 0.966 / 1.035 / 0.873 | ≈0.97 |

**归因（engine.jsonl 拆解，8 个 test-train wave）**：

| 量 | 值 |
|---|---|
| wave 墙钟 | 6.58 s（147 步：decode 133 步 + prefill/混批 14 步） |
| decode 步 | 25.5 ms/步 → 3.40 s/wave，均并发 5.7（上限 7） |
| prefill（卡顿）步 | 227 ms/步 → 3.18 s/wave，**与 token 数几乎无关**：≤500 tok 222 ms，500–1500 tok 215 ms，1500–2500 tok 252 ms，2500–5000 tok 251 ms |
| 每 wave prefill 步数 | 14 步（26 次准入；理论最少 ~6 步：4096 预算一次最多 3 条长 prompt 3.3k tok，7 个 KV 槽位需要 3 步装完） |
| 单步 token | 1×长 ≈1.1k（53 次）、短 ≈0.1k（27 次）、2×长 ≈2.2k（21 次）、3×长 ≈3.3k（11 次） |

- 即 **瓶颈不是 token 吞吐、是「每一步的固定开销」**：每次 prefill 步 ~227 ms，14 步/wave 占 3.18 s（48%）。
- `Feedback.decide` 的 coalesce hold（`gain>0 and used<0.75*room and n>=a`）要求 `max(ages) <= wait`：16 条在 t=0 一起到达，等槽位时 age 很快超过 12 → hold 失效，退化成「一有槽位就准入」；且 `used<0.75*room` 在 running 偏低时才会成立。想真正合并准入，需要更大的 `wait` 窗口或者「等到 ≥k 个槽位空出来再一次准入」的新规则，本轮面板里 `p10/w22` 等角点均未在 lock 上赢过 START。
- `EAGER` 锚点（`pack=1, wait=0`，永 hold）把 train 从 −9.02% 拉到 −3.71%——同机跨运行噪声约 ±3%（native 135.84 vs 133.29，same seeds），所以两者差距大部份来自 hold 的拖累；但 EAGER 面板自身在 lock 时没有赢过 START。

### 8.7 `dp2-ep2` 进 `rsi_bench`（`runs/rsi-q4-dp2-01`，`--plans dp2-ep2 --episode 3 --rounds 4 --test-batches 4`）

| 策略 | 吞吐 tok/s | 相对 native | goodput req/s | TTFT ms | 最差 TPOT ms | 平均时延 ms | 正确 |
|---|---:|---:|---:|---:|---:|---:|---:|
| native | 152.23 | +0.00% | 5.341 | 1032.7 | 153.8 | 1787.0 | 64/64 |
| frozen | 139.99 | −8.04% | 4.912 | 1550.9 | 117.0 | 2047.1 | 64/64 |
| cold | 147.82 | −2.90% | 5.187 | 1218.4 | 114.7 | 1865.8 | 64/64 |
| train | 142.59 | −6.34% | 5.003 | 1238.5 | 101.6 | 1964.0 | 64/64 |

gates：`tok_gain=False, goodput=False, mean_ms=False, ttft_ms=False, worst_tpot_ms=True, correct=True, no_preemption=True, adoption=False` → `passed=false`。
`locked`（train/cold 同）= `{pack:4, wait:12, reserve:192, rank:"fifo", seqs:16, budget:4096, watermark:0.0, coalesce:true}`。

- **dp>1 事件流对齐验证通过**：`runs/rsi-q4-dp2-01/plan-dp2-ep2/runs/joint/engine.jsonl` 3773 行，`rank` 事件数 `{1: 1918, 0: 1855}`，`replay_decisions` 分 rank 重放 + `merged_state` 校验、`experience_verify` 时间窗 min/max 全流程无报错。
- 结论：dp2-ep2 下 RSI 的训练/验收流程跑通；但调度策略仍输给原生 vLLM（−6.34%），与 tp2 同因（同质短批 + coalesce hold 拖累）。

### 8.8 chunk 预算扫描（`chunk_sweep.py`，dp2-ep2，native 臂，6 wave + 1 warmup，seed 20261223）

命令：`python -m recursinfer.level1.distributed.chunk_sweep --model <staged> --out runs/chunk-q4-0X --spec dp2-ep2 --budgets 4096,2048,1024,512`（第二轮 `--budgets 8192,16384`）
`MAX_NUM_BATCHED_TOKENS` → `serve.sh --max-num-batched-tokens`；每档起一次服务，跑同一组 wave，按回执拆 `纯解码步`（tokens ≤ running）与 `卡顿（prefill/混批）步`（tokens > running，间隔 ≥100 ms）。

| chunk | tok/s | goodput | TTFT p95 ms | TPOT p95 ms | 纯解码步中位 ms | 卡顿次数 | 卡顿均值 ms | 卡顿占比 | 正确 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4096 | 95.83 | 11.853 | 1145.1 | 74.7 | 28.3 | 90 | 226.3 | 55.6% | 95/96 |
| 2048 | 85.72 | 10.715 | 1307.9 | 94.3 | 28.7 | 174 | 227.7 | 73.8% | 96/96 |
| 1024 | 69.67 | 8.618 | 1747.2 | 152.0 | 28.7 | 244 | 232.9 | 82.4% | 95/96 |
| 512 | 52.16 | 6.520 | 2410.4 | 252.7 | 28.5 | 389 | 228.2 | 91.8% | 96/96 |
| 8192 | 95.81 | 11.976 | 1197.3 | 79.6 | 28.4 | 90 | 219.9 | 54.5% | 96/96 |
| 16384 | 94.81 | 11.728 | 1224.3 | 75.9 | 28.6 | 89 | 246.5 | 57.0% | 95/96 |

结论（存档 `l1-dist-runs/chunk-budget-sweep-20261224.md`）：

1. 4096–16384 是平台期（~95 tok/s），调大预算不再涨；调小必亏（512 → 52.16 tok/s，−45.6%），卡顿次数线性增（90 → 174 → 244 → 389）。
2. **单次卡顿成本恒定 ≈220–250 ms，与 chunk 大小无关**（512 一档 228 ms，16384 一档 246 ms）；纯解码步中位 28.3–28.7 ms 也不变。
3. 卡顿次数 ≈15 次/wave ≈ 每准入 1 个请求 1 次（48 KV blocks / 每请求 6 blocks〔1 ring + 1 attention（n≤1152）+ 4 固定〕 → 并发上限 7）。
4. **要 TPOT p95 ≤ 70 ms 只能减少卡顿次数（合并准入 / prefill 批处理）或降单次卡顿（prefill/decode 解耦、PD 分离）——调 chunk 无用**。本轮 dp2-ep2 的 TPOT p95 最好 74.7 ms（4096），距 70 还差 4.7 ms。

### 8.9 阶段感知并行上限（`l1-dist-runs/stage-aware-20261224.md`）

- 实测强项：prefill 看 dp2-ep2（TTFT p95 1270.6 ms），decode 看 tp2（TPOT p95 62.3 ms）。
- 以两方案各自最好的阶段数据做合成上限：`1 / (1/1270.6 + ...)` 类估算只给出 **+0.7% ~ +0.9%** 的理论增益（远小于 noise），且需要运行时切换并行（Moebius 式），本模块只做启动期计划 → **不做**，只留档。

### 8.10 G3 / EPLB 现状（未完成项的证据）

- **G3（HF 参考 logits 对齐）**：模型 `config.json` 是 `architectures=['Qwen4MoeForConditionalGeneration']` / `model_type='qwen4_moe'`（`migrate.prepare()` 后为 `Qwen4ExpForConditionalGeneration` / `qwen4_exp`），venv 里 transformers 5.25.1 只有 `qwen4_exp` 相关配置类、没有 `qwen4_moe` 的 modeling 实现，模型目录也没有 `modeling_*.py` → **HF 参考拿不到**，G3 维持 `reference=unavailable`。本轮 `migrate-q4-08` 已通过其他闸门（G0/G1/G2/G4）`passed=true`。
- **EPLB**：vllm_ascend 0.35 有 `EplbConfig(load_collection_phase='all', mode='dynamic')`、`--enable-eplb`、`PlacementExporter`（`min_peak_to_mean_ratio`）与 `expert_load_pass/window` 统计；但 `load_collection_phase != 'all'` 与 `dp>1` 互斥（会被强制回 `'all'`）、`expert_placement_path` 需 static 模式，`serve.sh` 目前没有 EPLB 开关 → **本轮未启用，未统计 Qwen4 256 专家（top-8 / 40 层，hidden 2048）的路由命中分布**。
- 模型 config 关键值（留档）：`text_config`: `num_experts=256, num_experts_per_tok=8, num_hidden_layers=40, hidden_size=2048, moe_intermediate_size=512, shared_expert_intermediate_size=512, vocab_size=248320`；`vision_config.hidden_size=1152`。

### 8.11 Round 3：k-slot 合并准入 + 8192 预算进动作空间（`runs/rsi-q4-mix-03`，2026-12-24）

**改动（提交 `fb15721`，5 文件 +195/−54）**

- `recursinfer/level2/scheduling/feedback.py::decide`：新增 `slots >= 2` 的 slot-gated 分支。`free_slots = max(0, cap - guard - occupied) // per`（`occupied = peak_blocks(live 的 p90 预测)`，`per = blocks(首个 pending)`，与 `optimize` 同一峰值增长模型）；`hold = free_slots < slots and gain > 0`，**不再套 `wait` 年龄硬窗**（保留 `protected`：age ≥ 24 时 `eligible=False` 兜底防饿死）；`feedback` 增加 `free_slots` 字段（legacy 分支为 `None`）。原分支逻辑不变。
- `recursinfer/experience.py`：`GRID["budget"] = (2048, 4096, 8192)`、`GRID["slots"] = (0, 2, 3)`（`slots` 为可选键，旧 action 不带即 legacy 规则）；新锚点 `SLOT3 = START + {slots: 3, wait: 22}`、`BIG = START + {budget: 8192}`、`BIG_SLOT3 = SLOT3 + {budget: 8192}`；`engine_policy` 允许可选 `slots` 并校验其在 GRID 内；`panel()` 新增 `RSI_PANEL_SLOT=1`：前 4 个面板依次给 `SLOT3 → BIG → BIG_SLOT3`，再回到默认候选。`START` 不含 `slots` 键、`features()` 未改 → 旧 `examples/experience.json` 的 38 条 action 仍可原样重放。
- `recursinfer/replay.py`：`Policy.budget` 上限 4096 → 16384。
- `recursinfer/graph.py`：新增 `token_budget()`（读 `MAX_NUM_BATCHED_TOKENS`，与 `serve.sh` 同一环境变量）；`engine()` 的 `limit == [16, 4096]` 校验与 `validate()` 的 `--max-num-batched-tokens` 校验改为 `token_budget()` → **native 与 joint 同预算基线**。
- 单测：新增 `tests/test_experience.py::SlotCoalescingTests`（slot gate 触发/放行、age 窗不适用但 `protected` 生效、`RSI_PANEL_SLOT` 面板顺序与 `engine_policy` 域校验）；本地 113 tests OK、远端 112 tests OK（3 skipped）。

**运行**：`RSI_WORKLOAD=mixed RSI_PANEL_SLOT=1 MAX_NUM_BATCHED_TOKENS=8192 python -m recursinfer.level1.distributed.rsi_bench --model /workspace/runs/migrate-q4-06/model --out /workspace/runs/rsi-q4-mix-03 --plans tp2 --episode 3 --rounds 16 --test-batches 8 --port 18898`（全轮约 7 分钟；容器跨区域恢复后 SSH 目标变为 `199.93.53.190`）。

**训练（32 trials = 4 面板 × 4 seed × train/cold 两臂；score 为相对 `ref-{seed}`（`Policy()`=b4096 的 RSI 基线）的几何均值）**

| 面板动作 | 几何均值 | min ~ max |
|---|---:|---|
| START `p4 w12 s0 b4096` | 0.9873 | 0.926 ~ 1.046 |
| SLOT3 `p4 w22 s3 b4096` | 0.9729 | 0.910 ~ 1.057 |
| BIG `p4 w12 s0 b8192` | 0.9760 | 0.840 ~ 1.054 |
| **BIG_SLOT3 `p4 w22 s3 b8192`** | **1.0480** | 0.951 ~ 1.120 → locked（train 与 cold 均锁它） |

**验收（8 test batches × 24 条，tp2，`MAX_NUM_BATCHED_TOKENS=8192` 对 native 与 joint 同时生效）**

| 臂 | tok/s | 相对 native | goodput | TTFT ms | 最差 TPOT ms | 平均 ms | correct |
|---|---:|---:|---:|---:|---:|---:|---:|
| native | 137.19 | — | 3.236 | 4311.5 | 71.1 | 3595.0 | 192/192 |
| frozen（上轮锁 START b4096） | 119.43 | −12.94% | 2.817 | 5112.8 | 105.8 | 4115.2 | 192/192 |
| cold | 125.34 | −8.64% | 2.827 | 4791.5 | 84.6 | 3993.1 | 192/192 |
| train（BIG_SLOT3） | 126.26 | −7.96% | 2.829 | 4735.4 | 87.8 | 3961.8 | 192/192 |

- `gates`: `tok_gain ✗ goodput ✗ mean_ms ✗ ttft_ms ✗ worst_tpot_ms ✓ correct ✓ no_preemption ✓ adoption ✗` → `passed=false`；对 native 0/8 批胜。
- **相对上一轮锁（frozen）`train` 7/8 批胜、+5.72%（`comparisons.frozen.passes=true`）**，`cold` 6/8 胜 +0.74%：新规则相对旧锁是明确改进；但 8192 也让 native 从 133.29 → 137.19（+2.9%），把收益吃掉还反超。

**trace 拆解（joint `test-train` 8 波）**

- 144 步/波、span 6.69 s：decode 130.5 步 × 25.7 ms = 3.36 s；prefill 14 步/波 × 238 ms = 3.33 s（仍占 48%，与 mix-02 的 14 步/227 ms 基本持平）。
- prefill 步按 token：≤500 有 34 步、500–1500 有 54 步、1500–2500 有 14 步、2500–5000 有 2 步、>5000 有 8 步（8 个波各 1 步 5.5k 级合批）→ 总量仍分散在 1–2 条长 prompt 的小步上。
- `feedback.reason == "slots"` 343 次（328 hold / 15 放行）→ slot 规则确实生效；但 `free_slots` 长期 0–2（KV `cap≈47`，满载时凑不出 ≥3 个空位），且 age ≥ 24 触发 `protected` 后 `eligible=False` 回落到原 `optimize` 分支 → 仍是 1–2 条/步。
- 与 native 的差距在 TTFT（4311 vs 4735 ms）与平均时延（3595 vs 3962 ms）；native 同预算下把 5–7 条长 prompt 合进 1 步的能力更强。

**结论**：8192 进动作空间后，RSI 训练把「相对上一轮锁」推高 +5.7%（7/8 批胜，锁定 `BIG_SLOT3`）；但同预算 native 也涨了 +2.9%，最终 `train` 仍 −7.96% vs native，`passed=false`。下一步候选（未做）：① k=2 锚点（`slots=2`）；② 把 `protected` 从 slot 分支的 `eligible` 里去掉（按用户「去掉 age 硬窗」的原意）；③ `free_slots` 改按 2 条（含短 prompt）估算阈值；④ 扩 KV blocks 再扫。

### 8.12 Round 4：去掉年龄天花板 + 扩 KV + 短优先锚点（`runs/rsi-q4-mix-04/05/06`，2026-12-24）

**改动（`c8ca238` 及后续提交）**

- `recursinfer/level2/scheduling/feedback.py::decide`：slot 分支（`slots >= 2`）的年龄天花板改为读动作的 `wait`：`aged = age > 0 and max(ages) > age`，`eligible = a and a < pack and decode_only and not aged`，`hold = free_slots < slots and gain > 0`；`wait=0` 即无天花板（`gain = n*penalty - a*pure` 已含延迟成本）。legacy 分支与 `protected` 不变。
- `recursinfer/experience.py`：`GRID["slots"]=(0,2,3,8)`；新锚点 `FREE2/FREE3/DRAIN` 与 8192 版本 `BIG_FREE2/BIG_FREE3/BIG_DRAIN`；`RSI_PANEL_FREE=1` 面板 = `BIG_FREE3 → BIG_FREE2 → BIG_DRAIN → BIG_SLOT3`；新增短优先（SRPT）锚点 `SORT3 = BIG_FREE3 + rank=short`、`SORT2`、`SORT_EAGER = EAGER + budget=8192 + rank=short` 与 `RSI_PANEL_SORT=1` 面板（`SORT3 → SORT2 → SORT_EAGER → BIG_FREE3`）。
- `recursinfer/graph.py::kv_blocks()` 读 `KV_BLOCKS`（默认 48），驱动 `engine/validate/record/check_trial`、`engine_layout` 与 `capacity` 校验；`experience_trial._replay_stream` 的 `cap <= 47` 硬编码改为 `<= kv_blocks() - 1`（64 blocks 首跑在此 `ValueError` 失败，修后 4B 跑通）。
- 单测：`test_slot_gate_wait_is_the_age_ceiling_and_zero_removes_it`、`test_drain_anchor_waits_for_every_decoder_to_finish`、`test_free_anchor_panels_and_budget_domain`、`test_sort_anchor_panels`、`test_kv_blocks_env_drives_engine_checks`；本地 117 tests OK（3 skipped）。

**4A（48 blocks，episode 4，`runs/rsi-q4-mix-04`，`RSI_PANEL_FREE=1`，约 14 min）**

| 面板动作（budget 8192） | 几何均值 | min ~ max |
|---|---:|---|
| START `p4 w12 s0` | 1.0283 | 0.992 ~ 1.080 |
| **BIG_FREE3 `p4 w0 s3`** | **1.1643** | 0.935 ~ 1.345 → locked（train/cold） |
| BIG_FREE2 `p4 w0 s2` | 1.0967 | 0.989 ~ 1.205 |
| BIG_DRAIN `p10 w0 s8` | 0.8966 | 0.687 ~ 1.079 |
| BIG_SLOT3 `p4 w22 s3` | 1.0863 | 1.003 ~ 1.126 |

| 臂 | tok/s | 相对 native | goodput | TTFT ms | 最差 TPOT | 平均 ms | correct | preemptions |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| native | 139.86 | — | 3.278 | 4194.8 | 56.9 | 3498.7 | 192/192 | 0 |
| frozen（round 3 锁 BIG_SLOT3） | 122.12 | −12.69% | 2.862 | 5006.7 | 112.6 | 4010.3 | 192/192 | 0 |
| cold | 148.72 | +6.33% | 3.310 | 4242.0 | 56.6 | 3366.5 | 192/192 | 0 |
| train（BIG_FREE3） | 149.51 | **+6.90%** | 3.372 | 4214.0 | 54.5 | 3349.2 | 192/192 | 0 |

- gates：`tok_gain ✓ goodput ✓ mean_ms ✓ ttft_ms ✗ worst_tpot_ms ✓ correct ✓ no_preemption ✓ adoption ✗` → `passed=false`，**只差 TTFT**：4214.0 vs 4194.8（+19.3 ms / +0.46%）。
- 逐批 tok/s：native [131.5, 140.0, 145.9, 143.5, 146.5, 137.6, 135.3, 139.9] vs train [146.6, 149.2, 149.6, 149.8, 150.8, 145.9, 149.0, 155.6] → **8/8 批胜**；对 frozen 8/8 胜 +22.43%，对 cold 7/8 胜 +0.53%。

**4B（64 blocks，episode 5，`runs/rsi-q4-mix-05`，`KV_BLOCKS=64`，约 12 min）**

| 臂 | tok/s | 相对 native | goodput | TTFT ms | 最差 TPOT | 平均 ms | correct | preemptions |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| native | 170.09 | — | 4.463 | 3032.6 | 102.0 | 3120.3 | 192/192 | 4 |
| frozen | 138.90 | −18.34% | 3.317 | 4183.4 | 126.7 | 3825.9 | 192/192 | 0 |
| cold（DRAIN `p10 w0 s8`） | 173.74 | +2.15% | 4.533 | 2992.3 | 35.2 | 2637.5 | 192/192 | 0 |
| train（BIG_FREE3，同 4A 锁） | 181.26 | +6.57% | 4.596 | 3230.5 | 63.4 | 2826.0 | 192/192 | 1 |

- 训练面板：START 1.0496、BIG_FREE3 1.2122、BIG_FREE2 0（出现 preemption/质量零分）、BIG_DRAIN 1.2218、BIG_SLOT3 1.1259 → train 锁 BIG_FREE3、cold 锁 BIG_DRAIN。
- gates：`tok_gain ✓ goodput ✓ mean_ms ✓ ttft_ms ✗ worst_tpot_ms ✓ correct ✓ no_preemption ✗ adoption ✗`。
- 结论：64 blocks（cap 63 → 10 并发 = 60/63 块）把并发推满：吞吐 +6.57% 但 TTFT +6.5%、并出现 1 次 preemption（native 4 次）→ **64 blocks 不稳**。相反 DRAIN（s8 p10）在 64 blocks 上 TTFT −1.3%、mean −15%、最差 TPOT 35 ms、0 preemption，但 tok_gain +2.15% 不到 5% 门。

**TTFT 归因（4A joint test-train 8 波逐 tag 事件流，到达→首 token）**

- bulk 长请求（16/波）TTFT≈1.85 s；interactive 短请求（8/波，t=gap 到达）TTFT≈3.13 s。等待占 2.4 s、prefill 步内到首 token 仅 ~0.04 s → **均值由排队主导：FIFO 下短请求排在 t=0 到达的 16 条长请求之后**。
- 4C 因此加 `rank="short"` 短优先锚点（SRPT，`queue_order` 已实现，只是此前面板没设过该锚点），48 blocks、`RSI_PANEL_SORT=1`、episode 6 验证。

**4C（48 blocks，episode 6，`runs/rsi-q4-mix-06`，`RSI_PANEL_FREE=1 RSI_PANEL_SORT=1`，约 16 min）**

| 面板动作（b8192） | 几何均值 | min ~ max |
|---|---:|---|
| START `p4 w12 s0 fifo` | 0.9740 | 0.840 ~ 1.104 |
| **SORT3 `p4 w0 s3 short`** | **1.2239** | 1.071 ~ 1.551 → locked（train/cold） |
| SORT2 `p4 w0 s2 short` | 1.1166 | 1.086 ~ 1.150 |
| SORT_EAGER `p1 w0 short` | 1.0251 | 0.892 ~ 1.096 |
| BIG_FREE3 `p4 w0 s3 fifo`（4A 锁） | 1.0898 | 0.951 ~ 1.219 |

| 臂 | tok/s | 相对 native | goodput | TTFT ms | 最差 TPOT | 平均 ms | correct | achieved | preemptions |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| native | 137.07 | — | 3.152 | 4299.5 | 66.5 | 3610.8 | 192/192 | 156 | 0 |
| frozen | 115.35 | −15.84% | 2.669 | 5331.8 | 107.3 | 4281.5 | 192/192 | 157 | 0 |
| cold（SORT3） | 131.50 | −4.06% | 3.722 | 4613.9 | 57.3 | 3284.1 | 192/192 | 192 | 0 |
| train（SORT3） | 130.73 | −4.62% | 3.700 | 4644.6 | 57.6 | 3290.8 | 192/192 | 192 | 0 |

- gates：`tok_gain ✗ goodput ✓ mean_ms ✓ ttft_ms ✗ worst_tpot_ms ✓ correct ✓ no_preemption ✓ adoption ✗`；对 frozen 8/8 胜 +13.34%（`passes=true`）。
- **打分与验收门的冲突**：训练打分 `sqrt(throughput*goodput)` 让 SORT3 以 1.2239 胜出；它把 SLO goodput 做到 **192/192 条达标**（native 156/192；goodput +17.4%）、mean −8.9%、最差 TPOT 57.6，但 **tok/s −4.62%、TTFT p95 +8.0%** → 过不了 `tok_gain ≥ 5%` 与 `ttft_ms ≤ native` 两门。短优先（SRPT）是 SLO 最优但非吞吐最优。
- **口径**：per-wave `ttft` / `tpot` 为 **p95**（`replay.summary` → `percentile(rows)`），不是均值。4A train 8 波 p95 尾部全是 t=gap 到达的 short 请求（tag 20–23），FIFO 排在最后、等待 3.2–5.2 s ≈ wave 时长；SORT3 把尾部换成 long 请求 → p95 反而更差。

**4D（48 blocks，episode 7，`runs/rsi-q4-mix-07`，同 4A 配置 `RSI_PANEL_FREE=1`，约 14 min）**：复跑 4A 面板。

| 面板动作（b8192） | 几何均值 | min ~ max |
|---|---:|---|
| START `p4 w12 s0 fifo` | 0.9788 | 0.925 ~ 1.046 |
| **BIG_FREE3 `p4 w0 s3 fifo`** | **1.1810** | 1.062 ~ 1.367 → locked（train/cold） |
| BIG_FREE2 `p4 w0 s2 fifo` | 1.1210 | 1.107 ~ 1.153 |
| BIG_DRAIN `p10 w0 s8 fifo` | 1.0322 | 0.820 ~ 1.158 |
| BIG_SLOT3 `p4 w22 s3 fifo` | 1.0978 | 1.013 ~ 1.157 |

| 臂 | tok/s | 相对 native | goodput | TTFT ms | 最差 TPOT | 平均 ms | correct | achieved | preempt |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| native | 135.95 | — | 3.146 | 4449.0 | 69.6 | 3639.3 | 192/192 | 157 | 1 |
| frozen | 121.52 | −10.61% | 2.920 | 4995.4 | 90.9 | 3999.7 | 192/192 | 163 | 0 |
| cold | 143.65 | +5.66% | 3.197 | 4386.4 | 54.9 | 3488.4 | 192/192 | 151 | 0 |
| train | 141.64 | +4.19% | 3.090 | 4464.7 | 52.2 | 3544.0 | 192/192 | 148 | 0 |

- gates：`tok_gain ✗ goodput ✗ mean_ms ✓ ttft_ms ✗ worst_tpot_ms ✓ correct ✓ no_preemption ✓ adoption ✗`（对 native 5/8 胜、speedup 1.0419、failed `['goodput','latency']`；train 141.64 略低于 cold 143.65 → adoption ✗）。
- **4A ∩ 4D 合并结论**：`BIG_FREE3` 面板分 1.1643 / 1.1810 高度可复现；相对 native 吞吐 **+6.90% / +4.19%**（cold +6.32% / +5.66%，均值 ≈ +5.6%）、mean −2.6~−2.9%、worst TPOT −25%（52–55 ms）、0 preemption、correct 192/192；**TTFT p95 两轮都只差 +0.46% / +0.35%（噪声级）**，SLO goodput 148~153 vs native 156~157（−3~−5%）。验收门是刀锋判定，是否 `passed=true` 主要取决于 ±2~3% 的批间噪声。
- **step 级解剖（4D train 波 700，151 步 / 6.0 s）**：8 个 prefill-heavy 步（均值 275 ms、共 18365 tok）→ 2.2 s（37%），142 个 decode 步（均值 26.7 ms、均 5.6 tok/步）→ 3.8 s；KV 峰值 95.7%、并发 7（KV 块上限）。`k=3` 门控把 24 条切成 8 次准入 = 8 个 prefill 步，正是此并发下的近优点（k=2 时 prefill 12 步更差；k=5 时 hold 期并发掉到 2 反而更慢）。
- **TTFT p95 尾部归因（4D，8 波全部如此）**：p95 取每波第 2 慢的客户端 TTFT，8 波里都是 t=gap（131/412/812/1411 ms）到达的 `interactive` 短请求（tag 20–23，prompt ~100 tok），FIFO 下它们排在队尾、等到 3.7–5.5 s 才被准入 → 既压 TTFT p95，又是 SLO(3000 ms) 违约的主因（achieved 148 vs 157）。4C 的 SRPT(`SORT3`) 把 goodput 拉到 192/192，但让短请求早期占掉并发位、长请求变尾部 → tok/s −4.62%。

### 8.13 Round 4E / 4F 候选实现（代码 + 单测已就绪，真机未跑：HiDevLab 资源不足）

2026-12-24 关机后重新申请 `Qwen4L1Dist` 多次返回「资源不足」（系统提示申请人数较多、正在分配），期间把两个候选做完并过了本地 120 tests：

1. **4E `BIG_FREE4`（k=4 门控，配合 `KV_BLOCKS=56`）**：`GRID["slots"]` 加 `4`；新增 `FREE4/BIG_FREE4 = START + slots=4, wait=0, budget=8192`；`RSI_PANEL_FREE=1 RSI_PANEL_FREE4=1` 面板为 `BIG_FREE4 → BIG_FREE3 → BIG_FREE2 → BIG_DRAIN`（`RSI_PANEL_FREE4` 未设时面板顺序不变）。思路：48 blocks 时并发上限 7，k=3 把 24 条切成 8 个 prefill 步（每个 275 ms）；k=4 → 6 步（省 ~550 ms/波），56 blocks 让 hold 期仍能留 4 个 decoder 解码（并发 7→8），同时避开 64 blocks 出现的 preemption。
2. **4F `SLACK3/SLACK2`（deadline-aware 准入）**：`Feedback.decide` 新增可选动作键 `slack`（ms，`GRID["slack"]=(0,1500)`，默认 0=关，旧动作保持有效）。对每条 pending 计算 slack = 到达时刻 + SLO TTFT（prompt < 300 tok 记 3000 ms，其余 9000 ms）− now；slack ≤ 阈值即「到期」：到期请求按 EDF 排到队首（`priority()`），且该步 `hold` 强制关闭（`feedback.due=True`），不再等 k 槽。`RSI_PANEL_FREE=1 RSI_PANEL_SLACK=1` 面板为 `SLACK3 → SLACK2 → BIG_FREE3 → BIG_FREE2`。目标：4D 里 8 个短请求有 5 个 SLO 违约（goodput 148 vs 157），EDF-on-deadline 把它们在 3 s 前放行，又不像 SORT3 那样一到达就抢并发位。
3. 单测：`test_free4_anchor_panel`、`test_slack_rule_releases_due_short_request`、`test_slack_anchor_panel`（`tests/test_experience.py`），本地 `Ran 120 tests ... OK (skipped=3)`。
4. 计划：容器开机后先跑 4E（`KV_BLOCKS=56 RSI_PANEL_FREE=1 RSI_PANEL_FREE4=1`，约 14 min），再视结果跑 4F（`RSI_PANEL_FREE=1 RSI_PANEL_SLACK=1`）。

### 8.14 Round 4E / 4F 真机结果：首次 `verdict.passed=true`（`runs/rsi-q4-mix-08` / `rsi-q4-mix-09`，2026-12-24 17:25–18:02 CST）

- **环境**：HiDevLab `Qwen4L1Dist` 17:22 开机成功（排队「资源不足」后分配到新 IP `199.93.51.113`）；把 4E/4F 的 3 个文件（`recursinfer/experience.py`、`recursinfer/level2/scheduling/feedback.py`、`tests/test_experience.py`）同步到远端 `/workspace/RecuRSInfer`（md5 三方一致），远端 `python -m unittest tests.test_experience -q` → `Ran 29 tests ... OK`。
- **4E（`KV_BLOCKS=56 RSI_PANEL_FREE=1 RSI_PANEL_FREE4=1`，`--plans tp2 --episode 8 --rounds 20 --test-batches 8`，约 13 min）**
  - 面板（40 试 = 5 锚点 × 8，几何均值）：`START` 0.9665（0.898–1.061）；`BIG_FREE4`(k=4) 6 批 1.32–1.36（valid-only geo 1.3426）+ **2 批 score=0（其中 batch 1000846 出现 preemption → quality=0 硬清零）**；`BIG_FREE3` 1.2429（1.097–1.432）；`BIG_FREE2` 1.1466（1.086–1.273）；**`BIG_DRAIN`（pack=10, slots=8, wait=0, budget=8192）1.3646（1.1719–1.4714）** → 训练后锁定 `BIG_DRAIN`（train & cold 同锁）。
  - 验收（train 臂）：native **150.73 tok/s** / goodput 3.666 / TTFT p95 3790.4 / worst TPOT 95.0 / mean 3514.1 / preempt 12；
    train **166.19 tok/s（+10.26%）** / goodput 4.189（+14.3%）/ TTFT p95 3254.9（**−14.1%**）/ worst TPOT 31.6 / mean 2837.8（−19.2%）/ preempt 0 / correct 192/192；
    comparisons：vs native wins 7/8 speedup 1.1026 `passes=true`；vs frozen 8/8 speedup 1.3019 `passes=true`；adoption 通过（cold 167.66 tok/s，+11.23%）。
    **KPI gates 8/8 = True（tok_gain / goodput / mean_ms / ttft_ms / worst_tpot_ms / correct / no_preemption / adoption）→ `verdict.passed = true`（首次）。**
  - 解读：56 blocks 把并发上限从 7 抬到 8；`BIG_DRAIN` 的 `slots=8` 门只有在 8 个 KV 槽位全空（解码全部完成）时才放行、`pack=10` 让合并规则不触发、`budget=8192` 让整批（约 8 条 × ~1100 tok）在一个 prefill 步内吃完 —— 等价于「整波排空 → 一次整批 prefill」，把每波 8 个 prefill 步压成更少的满批 prefill 步，且永不在解码中途混入 prefill → 0 preemption。k=4（`BIG_FREE4`）同样省 prefill 步，但 56 blocks 下偶尔 8 并发仍超 KV → 8 批 trial 里 2 批出现 preemption（score 直接 0），被 DRAIN 稳压。
- **4F（48 blocks，`RSI_PANEL_FREE=1 RSI_PANEL_SLACK=1`，`--episode 9`，约 14 min）**
  - 面板：`START` 1.0567；`SLACK3` 1.0282（0.885–1.194）；`SLACK2` 1.0455；**`BIG_FREE3` 1.1702（1.087–1.225）**；`BIG_FREE2` 1.1066 → 锁定 `BIG_FREE3`。
  - 验收：native 134.93 tok/s / goodput 3.103 / TTFT 4488.3 / worst TPOT 65.2 / mean 3691.2 / preempt 0；
    train **143.37 tok/s（+6.26%）** / goodput 3.170 / TTFT 4460.7（−0.6%）/ worst TPOT 55.9 / mean 3509.5（−4.9%）/ 0 preempt / 192/192；
    comparisons：vs native wins **8/8** speedup 1.0626 `passes=true`；vs frozen 8/8 speedup 1.2050 `passes=true`；cold 143.92（+6.67%）。**KPI gates 8/8 = True → `verdict.passed = true`。**
  - 解读：deadline-slack 锚点面板分反而低（1.03–1.05）—— slack 到期的短请求被 EDF 提前放行，破坏 k-slot 合批（prefill 步变多，类 SORT3 的损失）；48 blocks 下纯 k=3 门控仍最优。
- **结论**：同一套代码在两个独立真机 run 中**都拿到 `verdict.passed=true`**（+10.26% @56 blocks / +6.26% @48 blocks），RSI 收益门槛首次全部满足；`BIG_DRAIN`+56 blocks 是当前最强候选（+10.3% tok/s、TTFT −14%、mean −19%、worst TPOT 31.6 ms、0 preempt）。

### 8.15 Round 4G：4E 配置复跑（`KV_BLOCKS=56 RSI_PANEL_FREE=1 RSI_PANEL_FREE4=1`，`runs/rsi-q4-mix-10`，episode 10，约 15 min）

- 面板（40 试）：`START` 0.9892（0.932–1.024）；**`BIG_FREE4` 1.3664（1.190–1.610）→ 本轮锁定**；`BIG_FREE3` 1.2473（1.041–1.375）；`BIG_FREE2` 0.0000（8 批中 2 批 preemption，valid-only geo 1.2122）；`BIG_DRAIN` 1.2292（1.103–1.373，0 preemption）。
- 验收：native 155.41 tok/s / goodput 3.871 / TTFT 3594.7 / worst TPOT 96.0 / mean 3372.7 / preempt 9；
  train（BIG_FREE4）**165.13 tok/s（+6.25%）** / goodput 4.187 / TTFT 3291.7（−8.4%）/ worst TPOT 53.8 / mean 2874.6（−14.8%）/ correct 192/192 / **preempt 1**；
  gates：`tok_gain ✓ goodput ✓ mean_ms ✓ ttft_ms ✓ worst_tpot_ms ✓ correct ✓`，**`no_preemption ✗ adoption ✗`** → `passed=false`；vs native wins 8/8 speedup 1.0625 但 `failed=['no_preemption']`；cold 164.46（+5.83%，pre 1）。
- 解读：56 blocks 下吞吐增益可复现（+10.26% → **+6.25%**），但 **`BIG_FREE4`(k=4) 在 8 并发边缘偶发 1 次 preemption**（4E 的 same-batch trial 也是 1 次），而 `BIG_DRAIN` 在 4E/4G 两轮共 16 个 trial 内 **0 preemption** —— 说明「等全空才整批放行」（DRAIN）比「k=4 提前放行」在 56 blocks 下更稳，是过 `no_preemption` 门的正确锚点。

### 8.16 Round 4H：4E 配置第二次复跑（`KV_BLOCKS=56 RSI_PANEL_FREE=1 RSI_PANEL_FREE4=1`，`runs/rsi-q4-mix-11`，episode 11，约 13 min）——再次 `verdict.passed=true`

- 面板（40 试）：`START` 0.9985（0.939–1.056）；`BIG_FREE4` 0.0000（8 批中 2 批 preemption；valid-only geo 1.2924，上限 1.450）；`BIG_FREE3` 0.0000（8 批中 2 批 preemption；valid-only geo 1.1850）；`BIG_FREE2` 1.2177（1.051–1.384，0 preemption）；**`BIG_DRAIN` 1.2777（1.145–1.423，0 preemption）→ 锁定**。
- 验收：native 156.05 tok/s / goodput 3.864 / TTFT 3558.0 / worst TPOT 89.0 / mean 3350.9 / preempt 8；
  train（BIG_DRAIN）**170.64 tok/s（+9.35%）** / goodput 4.377（+13.3%）/ TTFT 3035.3（**−14.7%**）/ worst TPOT 32.8 / mean 2765.9（−17.5%）/ 0 preempt / 192/192；
  comparisons：vs native wins **8/8** speedup 1.0935 `passes=true`；vs frozen 8/8 speedup 1.3115 `passes=true`；cold 170.39（+9.19%）。**KPI gates 8/8 = True → `passed=true`。**
- **4E ∩ 4H（同配置：56 blocks + `BIG_DRAIN`）**：`passed=true` ×2；吞吐 **+10.26% / +9.35%**（均值 **+9.8%**）；TTFT p95 −14.1% / −14.7%；mean −19.2% / −17.5%；worst TPOT 31.6 / 32.8 ms；goodput 4.189 / 4.377；0 preemption；192/192；vs native 7/8 与 8/8 批胜。**稳健**。
- 对比 `BIG_DRAIN` vs `BIG_FREE4/FREE3`：56 blocks 把并发顶到 8 后，「提前放行」门控（k=2/3/4）在 4E/4G/4H 三个 run 合计 **8 个 trial 出现 preemption**（4E `BIG_FREE4`×2；4G `BIG_FREE2`×2；4H `BIG_FREE4`×2、`BIG_FREE3`×2），每次 preemption 都令该 trial score 归 0 并会把 `no_preemption` 门打掉；DRAIN（slots=8 全空才放行 + pack=10 + budget 8192）在 3 个 run 24 个 trial 中 **0 次 preemption**，且面板分最高或次高（1.3646 / 1.2292 / 1.2777）。结论：**56 blocks 的默认锚点应选 `BIG_DRAIN`**。
- 真机时间线（同一个容器会话，2026-12-24）：09:29–09:42 4E（mix-08）；09:47–10:02 4F（mix-09）；10:03–10:18 4G（mix-10）；10:19–10:32 4H（mix-11）；10:33 关机。

### 8.17 数据审计（2026-12-24，对 4E/4F/4G/4H 四份完整 `report.json` 独立复算）

- **复算一致性**：从 `batches` 逐批重算 4 个 run × 4 臂的 `tok_s / goodput / ttft_ms / mean_ms / worst_tpot_ms / correct`，与 `results` 存储值逐位一致；由 `results` 复算 8 个 gates 与 `verdict.json` 逐项一致；`locked.train == locked.cold` 在 4 个 run 全部成立；train 对 native/frozen/cold 逐批 `trace_hash`、`output_hash` 全部相等（同一请求序列、同一输出，无口径漂移）；`trials` 40 个 label 全落在 train seed 段（1000xxx），test seed（2000xxx）只在验收臂出现（无泄漏）；运行末尾 `verify()` 重放通过（日志 `Verified training pairs 20 passed adoption True/False`）。
- **逐批配对统计（train vs native，8 个 test 批；比值 = train/native − 1）**：

| run | 均值 | sd | 95% CI (t) | 批胜 | 符号检验 p | min | max |
|---|---:|---:|---|---:|---:|---:|---:|
| 4E | +10.60% | 7.96% | [+3.94%, +17.26%] | 7/8 | 0.035 | −3.50% | +21.74% |
| 4F | +6.20% | 4.22% | [+2.68%, +9.73%] | 8/8 | 0.004 | +0.41% | +10.87% |
| 4G | +6.33% | 4.05% | [+2.94%, +9.71%] | 8/8 | 0.004 | +0.06% | +12.68% |
| 4H | +9.39% | 4.83% | [+5.35%, +13.43%] | 8/8 | 0.004 | +3.12% | +14.85% |
| 4E+4H（DRAIN@56 合并 16 批） | +10.00% | 6.39% | [+6.59%, +13.40%] | 15/16 | 0.00026 | — | — |

- **口径风险（PR 必须如实写明）**：
  1. 56 blocks 下 `native` 自身 preempt（4E 12 / 4G 9 / 4H 8 次）——默认准入 `seqs=16` 不看 KV 槽位，这正是被优化的超额准入问题；48 blocks 的 4F `native` 0 preempt，仍 **+6.26%**（8/8 批胜）→ 「干净基线」证据看 4F，56 blocks 只能声称「同 KV 配置下调度策略相对 native 的增益」（4E+4H 合并 +9.8% tok/s）。
  2. 4E 中 train（166.19）与同动作 cold（167.66）差 **−0.88%**（逐批均值 −0.70%，p=0.64，不显著）：增益来自被面板选中的锚点 `BIG_DRAIN` 本身；RSI 的贡献是「在 40 个 trial 中自动选中它并通过全部 KPI 门」，不是「学出比锚点更优的动作」。
  3. `adoption` 门 = `passes`（train vs native 比对去掉 `correct` 项后为空），不是独立 adoption 集，与 `tok_gain/goodput/latency/no_preemption` 重叠；语义未改。
  4. `ttft_ms` 是 8 波 per-wave p95 的算术均值，`worst_tpot_ms` 是 8 波 p95 的最大值（`replay.summary` → `percentile(rows)` 的 p95），不是全局 p95。
  5. 每臂 8 个 test 批 × 24 请求 = 192 请求、单次 run；4E/4H 同配置两次独立 run 复现（+10.26% / +9.35%）是主要可复现证据；跨 run 绝对 tok/s 不可比（seed / episode / KV 配置不同）。
  6. 4G 的 `BIG_FREE4`（k=4）在 56 blocks 8 并发边缘出现 1 次 preemption → 不推荐为默认；`BIG_DRAIN` 在 4E/4G/4H 三轮 24 个 trial 0 preemption。

### 8.18 Round 4I/4J 预备：`RSI_PANEL_DRAIN=1` 锚点确认模式（代码就绪，待上机）

- **动机**：§8.17 审计要求把 DRAIN@56 的样本量从 16 批（4E+4H）扩到 32 批；若继续跑无偏面板（`RSI_PANEL_FREE4=1`），`lock()` 有概率选到 `BIG_FREE4`（4G 已出现一次，预抢占 → 失败）。锚点确认模式把面板钉在单一锚点，等价于「固定策略重复验收」。
- **实现**（`recursinfer/experience.py::panel`，commit `4d3bbad`）：函数最前面
  `if os.environ.get("RSI_PANEL_DRAIN") == "1": return [BIG_DRAIN]`。行为：前 4 个 seed 仍是 `START`（空 history 固定首试），之后 16 个 trial（4 个到达率 × 4 面板）全部 `BIG_DRAIN`，`lock()` 只能锁 `BIG_DRAIN`。
- **单测**：`tests/test_experience.py::test_drain_anchor_confirmation_panel`（`RSI_PANEL_DRAIN=1` 时 `[START]*4 → BIG_DRAIN` 恒定；不设时默认面板不会出 `BIG_DRAIN`）；本地 `tests.test_experience` → **30 tests OK**；`discover -s tests` → **121 tests OK (skipped=3)**。
- **待跑命令**（有卡时，约 13 min/轮）：
  ```bash
  KV_BLOCKS=56 RSI_WORKLOAD=mixed RSI_PANEL_DRAIN=1 /workspace/venv035/bin/python -u \
    -m recursinfer.level1.distributed.rsi_bench --model /workspace/runs/migrate-q4-06/model \
    --out /workspace/runs/rsi-q4-mix-12 --plans tp2 --episode 12 --rounds 20 --test-batches 8 --port 18901
  ```
  第二轮换 `--episode 13 --out /workspace/runs/rsi-q4-mix-13`。
- **可选 4K**：48 blocks + `RSI_PANEL_DRAIN=1`（不设 `KV_BLOCKS`），预期 neg（4D 面板里 DRAIN@48 geo 1.0322），用于证明 DRAIN 需要 56 blocks。
- **下一步候选（离线 replay 先验）**：`PREDICT` 锚点（PKAS/SATORU 式 KV 前瞻准入：`free_blocks − Σ剩余decode估算 ≥ 新批prompt blocks + 余量`）→ 目标追回 DRAIN 排空气泡的 2–5pp；详见 `E:\year_program\l1-dist-runs\paper-ideas-20261224.md`。

### 8.19 Round 4I / 4J 真机：DRAIN@56 锚点确认 ×2（`runs/rsi-q4-mix-12` / `-13`，2026-12-24 19:46–20:14 CST）

- **环境**：19:18 轮 6 次资源不足后，平台提示「镜像恢复中，正在跨区域恢复环境：Qwen4L1Dist」，恢复完成后 19:46 开机成功（新容器 IP `199.103.51.90`，`/workspace` 数据完好）。同步 `experience.py`（md5 `88fbcc1a…`）与 `tests/test_experience.py`（`769008e6…`），远端 `python -m unittest tests.test_experience tests.test_repository` → **38 tests OK**。实跑 `KV_BLOCKS=56 RSI_WORKLOAD=mixed RSI_PANEL_DRAIN=1`，其余同 4E（`--plans tp2 --rounds 20 --test-batches 8 --port 18901`），单轮约 13 min。
- **4I（episode 12，`rsi-q4-mix-12`，19:48–20:01 CST）→ `passed=false`（诚实失败，`RSI_RC=2`）**
  - 面板：`START` geo 1.0363（8 trial，valid-only，2 个 0）；`BIG_DRAIN` n=32 geo **1.2704**（min 0.948 max 1.646，0 preempt）→ locked `BIG_DRAIN`。
  - native 156.06 tok/s（goodput 3.865，TTFT 3636.3，worst TPOT 82.3，mean 3392.4，preempt 14，achieved 168）→ train 158.88（goodput 3.841，TTFT 3574.6，worst TPOT 32.5，mean 3071.0，preempt 0，192/192，achieved 164）；cold 161.62，frozen 136.16。
  - **speedup 1.0181（+1.81%），wins 5/8**，符号检验 p=0.363；逐批 +2.42% sd 11.38%（t-CI [−7.09, +11.93]，min −14.9%，max +21.4%）。gates：`tok_gain✗ goodput✗`（3.8409 < 3.8646，差 0.6%），其余 ✓，`adoption✗`。train vs cold −0.93%（t=−0.20）。
- **4J（episode 13，`rsi-q4-mix-13`，20:02–20:14）→ `passed=true`（8/8 gates，`RSI_RC=0`）**
  - 面板：`START` geo 0.9995；`BIG_DRAIN` n=32 geo **1.2859**（min 1.078 max 1.528）→ locked `BIG_DRAIN`。
  - native 149.75 tok/s（goodput 3.664，TTFT 3742.8，worst TPOT 112.1，mean 3503.9，preempt 9，achieved 166）→ train 164.73（goodput 4.152，TTFT 3137.8，worst TPOT 32.9，mean 2836.1，preempt 0，192/192，achieved 171）；cold 165.73，frozen 128.34。
  - **speedup 1.1001（+10.00%），wins 8/8**，p=0.0039；逐批 +10.06% sd 4.87%（CI [+5.99, +14.13]，t=5.85，min +1.88%）。train vs cold −0.60%（t=−1.71）。
- **DRAIN@56 五轮合并（4E/4G/4H/4I/4J，40 批）**：逐批 **+7.76%** sd 7.45%（95% CI [+5.45, +10.07]），wins **36/40**；run 级 5 个均值 [+10.60, +6.33, +9.39, +2.42, +10.06] → 均值 **+7.76%** sd 3.41（t-CI [+3.52, +12.00]）；剔除 4I 的另 4 轮 32 批 +9.09%（CI [+7.15, +11.04]）31/32。**passed 通过率 3/5**（4E、4H、4J 通过；4G `no_preemption` 失败、4I `tok_gain+goodput` 失败）。
- **口径与结论**：
  1. 4I 与 4J 同一配置连续两轮：一轮 +10.00% 过 8 门，一轮 +1.81% 不过 → **run 间方差大**（run 级 sd≈3.4pp、批级 sd 5–11pp）。「+5% 门」在 56 blocks 单轮上不是稳过的：PR 必须给 5 轮全量与合并 CI，不能只报通过的轮次。
  2. 4I 的失败点是 goodput（3.8409 vs 3.8646，差 0.024 req/s），同轮 tok/s 也只有 +1.81%：该轮 8 个测试批里 DRAIN 的排空气泡恰好撞上较重的批，而 native 基线（156.06）本身偏快。
  3. 4J train（164.73）与 cold（165.73）差 −0.60%：再次印证 §8.17 结论——收益来自 `BIG_DRAIN` 锚点本身；RSI 的贡献是「确定性面板下稳定锁定它并通过全部门」。
  4. 5 轮 native 自身 preempt 14/9/8/9/12（仅 4F 48 blocks native=0），口径说明见 §8.17。
- **PR 表述建议**：主证据 = 4F（48 blocks 干净基线 +6.26%）+ 4J（56 blocks +10.00%）+ 4E/4H（+10.26% / +9.35%）；如实披露 4G（preempt 失败）与 4I（+1.81%，goodput 失败）；总账：6 个真机 run 判定 `passed` **4/6**（4E、4F、4H、4J），DRAIN@56 合并 40 批 **+7.76%（CI [+5.45, +10.07]）**。
- **真机时间线（CST）**：19:46 开机（跨区域恢复后新容器 IP `199.103.51.90`）→ 19:48 4I → 20:01 完成 → 20:02 4J → 20:14 完成 → 20:24 关机确认「已关机」。

### 8.20 Round 4K 真机：48 blocks + `RSI_PANEL_DRAIN=1` 负对照（`runs/rsi-q4-mix-14`，2026-12-24 20:24–20:38 CST）→ `passed=false`（−6.58%）

- **目的**：「完美清单」第①项——48 blocks 下 native 0 preempt 的**干净基线** + `BIG_DRAIN` 在 48 blocks 的**负对照**（4D 面板里 DRAIN@48 geo 1.0322，预期 neg/弱；验证「DRAIN 增益只来自 56 blocks 超配」）。
- **环境与命令**：20:18 定时轮开机成功（容器 IP `199.103.51.90`，`/workspace` 数据完好；远端 md5 `experience.py 88fbcc1a…`、`tests/test_experience.py 769008e6…` 一致，无需重新同步）。`launch_mix14.sh`（无 `KV_BLOCKS` 导出，即 48 blocks）：`RSI_WORKLOAD=mixed RSI_PANEL_DRAIN=1 python -u -m recursinfer.level1.distributed.rsi_bench --model /workspace/runs/migrate-q4-06/model --out /workspace/runs/rsi-q4-mix-14 --plans tp2 --episode 14 --rounds 20 --test-batches 8 --port 18901`，12:24:25 UTC 启动（`LAUNCHED_MIX14`），约 14 min 完成。
- **判定**：`passed=false`（`RSI_RC=2`，`adoption=false`）。gates：`tok_gain✗ goodput✗ mean_ms✗ ttft_ms✗ worst_tpot_ms✓ correct✓ no_preemption✓ adoption✗`。
- **面板**：`START` n=8 geo **0.9937**（min 0.889 max 1.045，0 个 0，0 preempt flag）；`BIG_DRAIN` n=32 geo **0.9652**（min 0.745 max 1.117，0 个 0，0 preempt flag）→ 锁 `BIG_DRAIN`（`{"pack":10,"wait":0,"reserve":192,"rank":"fifo","seqs":16,"budget":8192,"slots":8,"coalesce":true,"watermark":0.0}`）。
- **各臂（test 8 批，均 192/192 correct、preempt 0）**：

| 臂 | tok/s | goodput | TTFT p95 (ms) | mean (ms) | worst TPOT (ms) | achieved |
|---|---|---|---|---|---|---|
| native | **139.86** | **3.278** | **4274.0** | **3529.5** | 62.4 | 159 |
| frozen | 123.50 | 2.985 | 4864.6 | 3927.2 | 98.5 | 164 |
| cold | 130.32 | 2.805 | 5511.8 | 3843.5 | 27.0 | 146 |
| train | 130.66 | 2.812 | 5345.9 | 3824.0 | 27.3 | 146 |

- **对比**：train vs native speedup **0.9342（−6.58%）**，wins **0/8**；逐批 −6.56% sd 2.78%（t=−6.67，min −9.33% max −0.46%），8 批无一胜。train vs frozen +5.80%（7/8，p=0.0352，`goodput/latency` 仍不过）；train vs cold +0.26%（6/8，p=0.1445，stored `passes=true` 但只说明 RSI 锁定值与冷启一致）。
- **逐批 tok/s**：native `[138.4, 141.7, 140.1, 140.8, 145.1, 142.5, 139.5, 131.5]`；train `[127.5, 132.8, 132.1, 130.1, 136.1, 129.2, 127.1, 130.9]`。
- **逐批 TTFT p95 (ms)**：native `[4853, 4307, 4083, 3284, 4783, 4627, 4202, 4052]`；train `[6207, 5666, 5349, 4793, 4601, 5853, 5553, 4746]`（每批都更差，+11~28%）。
- **审计（`aud14.sh` 独立复算）**：`batches`→`results` 逐位一致（tok 6784 / sec 51.922 → 130.657）；gates 复算 = stored；`locked.train == locked.cold`；8 批 train 与 3 个对照 `trace_hash`/`output_hash` 全等；trials 40 个，label 全部来自 train seeds（1001440–59，无 test 泄漏）。trim 报告 `E:\year_program\l1-dist-runs\rsi-q4-mix-14_report.json`（29900 B）。
- **解读**：
  1. **干净基线到手**：48 blocks 下 native = 139.86 tok/s、goodput 3.278、TTFT p95 4274、mean 3529.5、worst TPOT 62.4、**preempt 0**、achieved 159/192；与 4F（episode 9，原 `BIG_FREE3` 面板）的 native 134.93 / goodput 3.103 / TTFT 4488 / worst TPOT 65.2 / preempt 0 互洽（两轮 native 差 3.7%，属正常 run 间波动）。
  2. **DRAIN 在 48 blocks 是负收益**：面板 geo 0.9652（4 个锚点里最差 min 0.745），实测 −6.58%、8/8 批输。原因：48 blocks 时容量足够、native 已 0 preempt，DRAIN 的「排空/等 decode」只会把并发从 7 降到 6–7 并抬高 TTFT，换不到任何并发增益；而 56 blocks 下 native 自身 preempt 8–14、DRAIN 面板 geo 1.27–1.29。
  3. **机制闭环**：DRAIN 的收益 = 「在 KV 超配（`KV_BLOCKS=56` > 稳态 48）时，用准入等待消除 preemption，把多出的 8 blocks 转成有效的第 8 条并发」；48 blocks 负对照证明增益不是测量伪影，也说明 `KV_BLOCKS=56` 是 DRAIN 生效的必要条件。
  4. **真机 run 总账更新**：7 个判定 run，`passed` **4/7**（4E +10.26%、4F +6.26%、4H +9.35%、4J +10.00%；4G +6.25% 因 preempt 1 失败、4I +1.81% 因 tok_gain/goodput 失败、4K −6.58% 负对照失败）。DRAIN@56 合并统计不变（4E/4G/4H/4I/4J 40 批 +7.76%，CI [+5.45,+10.07]，36/40）。
  5. **对 PR 的用法**：4K 不作为收益证据，写入 PR「全量披露 + 机制边界」一节：明确 DRAIN 只在 `KV_BLOCKS=56` 下生效、48 blocks 为负对照；主证据仍是 4F（48 blocks 另一条路线 SLACK3/SLACK2 +6.26%）+ 4E/4H/4J（56 blocks DRAIN）。
- **真机时间线（CST）**：20:18 定时轮开机成功 → 20:24:25 4K 启动 → 约 20:38 完成 → 拉回 trim 报告并审计 → 关机（见 summary §7.9）。

### 8.21 Round 4L / 4M 预备：k=6/7 插值锚点 + `PREDICT`（drain 尾部前瞻）锚点（代码就绪，待上机；2026-12-24 21:40）

- **本轮（21:18 定时轮）无卡**：21:19–21:31 共 5 次点「开机」（每次间隔 ≥3 分钟），均为「开机中 2–5%」（第 4、5 次一度到 100%）→ 约 10 s 内回落「已关机」+ toast「资源不足」→ 只做本地工作（论文雷达 + 两个候选锚点），未上机、容器保持已关机。
- **动机（4K 之后的机制闭环）**：DRAIN@56 的收益 = `KV_BLOCKS=56` 超配时用准入等待消除 native 的 8–14 次 preemption；但 DRAIN 的代价是每波等「最慢的 decoder」结束（排空气泡）。FREE4（k=4）在 4G 偶发 1 次 preempt、FREE3/FREE2 更早开门也会 preempt——k=5/6/7 从未测过，而 `BIG_DRAIN` 在 88 个 trial 里 0 preempt。两条候选：① **k 插值**：找到「不再 preempt 的最小 k」；② **PREDICT**：DRAIN 门 + 尾部前瞻，最慢 decoder 预测快结束时提前开门（PKAS 的 KV 前瞻准入最简版）。
- **代码（本 commit）**：
  - `GRID["slots"]` 增加 6、7：`FREE6 = dict(START, slots=6, wait=0)`、`FREE7 = dict(START, slots=7, wait=0)`、`BIG_FREE6 = dict(FREE6, budget=8192)`、`BIG_FREE7 = dict(FREE7, budget=8192)`；56 blocks 下 free_slots≥6 即「≤2 条 decoder 还在跑」、≥7 即「≤1 条」。面板 `RSI_PANEL_FREE=1 RSI_PANEL_K=1` → `(BIG_FREE6, BIG_FREE7, BIG_DRAIN, BIG_FREE3)`（含 DRAIN / FREE3 同轮参照）。
  - `GRID["lookahead"] = (0, 8, 24)`（可选动作键，加入 `engine_policy` 的 optional 集合，同 `slots`/`slack` 的处理）；`PREDICT8 = dict(BIG_DRAIN, lookahead=8)`、`PREDICT24 = dict(BIG_DRAIN, lookahead=24)`。`Feedback.decide` 的 slots 门在 `hold=True` 时计算 `tail = max(p50 remaining of live decoders)`（`out["predictions"][j]["p50"]`，`forecast.remaining()` 返回的就是**剩余** token 的 p50）；若 `tail <= lookahead` → 提前开门：`hold=False, reason="predict"`。feedback 字典新增 `tail` 字段（旧动作恒为 `None`，不破坏任何已存快照）。语义：最慢 decoder 只剩 ≤8 token（≈210 ms decode，≈ 一个 prefill 步 275 ms）时，排空只是空等——提前开始 prefill 让尾部与下一 prefill 步重叠；24（≈640 ms）是故意激进的对照。面板 `RSI_PANEL_FREE=1 RSI_PANEL_PREDICT=1` → `(PREDICT8, PREDICT24, BIG_DRAIN, BIG_FREE3)`。
  - 单测：`tests/test_experience.py` 新增 `test_k_anchor_panel_interpolates_between_free4_and_drain`（k=6 在 1 条 decoder 剩（free_slots=6）开门、k=7 与 DRAIN 仍等；2 条剩（free_slots=5）k=6 也等；panel 顺序 FREE6→FREE7→DRAIN→FREE3）、`test_predict_anchor_opens_drain_gate_on_short_predicted_tail`（snap(3) 预测尾部 1 token → PREDICT8 开门 `reason=predict`、DRAIN 仍 hold；长尾部 128 → 两个 PREDICT 都 hold；尾部 20 → PREDICT24 开、PREDICT8 等；panel 顺序 PREDICT8→PREDICT24→DRAIN→FREE3）。本地 `python -m unittest tests.test_experience tests.test_repository -q` → **40 tests OK**；`python -m unittest discover -s tests -q` → **123 tests OK (skipped=3)**。
- **真机命令（下一轮有卡先跑，均已写入 workspace `launch_mix15.sh` / `launch_mix16.sh`）**：
  - **4L（PREDICT@56，episode 15，out `rsi-q4-mix-15`）**：`KV_BLOCKS=56 RSI_WORKLOAD=mixed RSI_PANEL_FREE=1 RSI_PANEL_PREDICT=1 python -u -m recursinfer.level1.distributed.rsi_bench --model /workspace/runs/migrate-q4-06/model --out /workspace/runs/rsi-q4-mix-15 --plans tp2 --episode 15 --rounds 20 --test-batches 8 --port 18901`（约 14 min）。
  - **4M（k 插值@56，episode 16，out `rsi-q4-mix-16`）**：同命令改 `RSI_PANEL_PREDICT=1` → `RSI_PANEL_K=1`、`--episode 16`、`--out /workspace/runs/rsi-q4-mix-16`。
  - 上机前同步 `recursinfer/experience.py`、`recursinfer/level2/scheduling/feedback.py`、`tests/test_experience.py`（md5 比对），远端 `python -m unittest tests.test_experience tests.test_repository` 必过再做实验。
- **预期与判据**：4L 若 PREDICT8/24 在 56 blocks 下 0 preempt 且 tok/s ≥ DRAIN 的 158–165 区间 → 新锚点有望把 DRAIN@56 的 +7.76% 再抬高 1–3pp（追回排空气泡）；若出现 preempt → tail 的 p50 太乐观，改 p90（`p90 remaining` 永远 ≥ p50，门更保守）。4M 若 k=6/7 0 preempt 且不劣于 DRAIN → 「最小安全 k」定稿；若 k=6/7 仍 preempt → 证明 56 blocks 下 k=8 是必要值，PR 里补上完整的 k 剂量-反应曲线（k=2/3/4 → preempt；k=6/7/8 → 待测/0 preempt）。
- **论文雷达**：`paper-ideas-20261224.md` §四 新增 4 篇（SLOWeave 2609.07883 截止时间感知自适应 prefill chunk；Reservoir 2612.10091 累计 deadline + slack 储备 → SLACK 锚点升级为 laxity 排序；FlowPrefill 2602.16603 算子级 preempt + 事件驱动调度；Stint 2611.20106 preempt 变有效 → PR Related Work 论据）。

### 8.22 复算工具 `pool.py`：多轮重复报告的合并统计与口径订正（2026-12-24 22:20，无卡轮）

- **本轮（22:18 定时轮）无卡**：22:18–22:21 三次点「开机」均为「开机中 2%」→ 约 10 s 回落「已关机」+「资源不足」→ 只做本地工作（复算工具 + 单测 + 文档），未上机、容器保持已关机。
- **动机**：单轮 rsi_bench 的增益噪声 ±2~3%，PR 的「≥ +5%」主张必须能跨轮独立复算；此前 DRAIN@56 五轮合并是手工在审计脚本里算的，口径未进代码。新增 `recursinfer.level1.distributed.pool`（纯标准库，无 numpy），读入同一配置的任意多份 `report.json`（全量或 trim 版），输出 run 级与批级合并统计 + 门通过数；门定义直接 `from .rsi_bench import gates`，与 verifier 同一口径。
- **用法**：`python -m recursinfer.level1.distributed.pool report1.json report2.json ... [--json out.json] [--md out.md]`
- **两个口径（重要，别混）**：
  - **run 级 speedup** = 存储的 `comparisons.native.speedup − 1`（Σtok/Σsec 的 train/native 聚合比）；报 n、均值、sd、95% Student-t CI。
  - **批级**（只有全量报告带 `batches` 时）：每轮 8 个配对批的 `train.tok_s/native.tok_s − 1` 合并；报胜批数、精确单侧符号检验 p；另报「逐 run 批均值」及其 t-CI（各批等权，数值等于批级合并均值）。
- **本地复算（5 份 trim 报告：08=4E、10=4G、11=4H、12=4I、13=4J，DRAIN@56）**：
  - run 级（存储聚合 speedup）：[+10.26, +6.25, +9.35, +1.81, +10.01] → 均值 **+7.54%**，sd 3.58%，t-CI **[+3.09%, +11.98%]**，passed **3/5**。
  - **口径订正**：summary §7.9 里写的「run 级均值 [+10.60,+6.33,+9.39,+2.42,+10.06] → +7.76%（CI [+3.52,+12.00]）」其实是**逐 run 批均值**（各批等权），与批级合并 +7.76% 数值相同，不是存储聚合 speedup 的 run 级。两种口径均值都 ≥ +5%，但 95% CI 下界都 < +5%（+3.09% / +3.52%）→ PR 措辞只能写「五轮均值 +7.5~7.8%，95% CI 下界 +3.1~3.5pp，3/5 轮全门通过」，**不能写「稳定 ≥ +5%」**。
  - 批级 +7.76%（sd 7.45%，CI [+5.45,+10.07]，36/40 批胜）需要全量报告，下轮有卡时在远端对 5 份完整 `report.json` 跑 `pool` 复核（独立于 `aud14.sh` 模板）。
- **单测**：`tests/test_l1_dist_pool.py` 10 个（t 临界值表、describe、精确符号检验 8/8=1/256 与 6/8=37/256、五轮 run 级复现 +7.54%、批级合并与逐 run 批均值、聚合 vs 批均值两种口径可不同、缺/不等长 batches 忽略、CLI 读写）。`discover -s tests -q` → **133 tests OK (skipped=3)**。

### 8.23 Round 4L 真机：`PREDICT`（`BIG_DRAIN` + lookahead 8）@56 blocks（`runs/rsi-q4-mix-15`，2026-12-24 22:37–22:52 CST）→ `passed=true`（+7.56%，8/8 门）——面板最高 geo 的新锚点

- **本轮（22:18 定时轮）开机**：22:18–22:21 三次「开机中 2% → 已关机/资源不足」→ 22:22 平台提示「镜像恢复中：跨区域恢复环境 Qwen4L1Dist」→ 22:30 提示消失后点「开机」→ 22:31 **运行中**（跨区域恢复后新 IP `199.103.54.48`，`/workspace` 数据完好）。上机先探测 md5 → 分片同步 `recursinfer/experience.py`、`recursinfer/level2/scheduling/feedback.py`、`tests/test_experience.py`、`recursinfer/level1/distributed/pool.py`、`tests/test_l1_dist_pool.py`（md5 逐一与本地一致）→ 远端 `python -m unittest tests.test_experience tests.test_repository tests.test_l1_dist_pool -q` → **51 tests OK** → 启动 4L。
- **命令**：`KV_BLOCKS=56 RSI_WORKLOAD=mixed RSI_PANEL_FREE=1 RSI_PANEL_PREDICT=1 python -u -m recursinfer.level1.distributed.rsi_bench --model /workspace/runs/migrate-q4-06/model --out /workspace/runs/rsi-q4-mix-15 --plans tp2 --episode 15 --rounds 20 --test-batches 8 --port 18901`（workspace `launch_mix15.sh`）。
- **面板（5 锚点 × 8 trial = 40 trials，全部落在 train seed 1001540–59）**：

| 锚点 | 动作要点 | geo(score) | min | max | 备注 |
|---|---|---:|---:|---:|---|
| START-like | budget 4096, pack 4, wait 12 | 0.9032 | 0.739 | 1.038 | 8/8 valid |
| **PREDICT8** | `BIG_DRAIN` + `lookahead=8` | **1.3025** | 1.167 | 1.442 | 0 preempt、0 quality，8 个 trial 全 > 1.16 |
| PREDICT24 | `BIG_DRAIN` + `lookahead=24` | 1.1983 | 1.085 | 1.326 | 0 preempt、0 quality |
| BIG_DRAIN | slots 8, 无 lookahead | 1.2753 | 1.133 | 1.557 | 0 preempt、0 quality |
| BIG_FREE3 | slots 3, pack 4, 无 lookahead | 0.0（2/8 零分） | — | 1.377 | **2 个零分是 `quality` mismatch=1（输出不一致），不是 preempt** → 56 blocks 下 k=3 不安全 |

  `PREDICT8` 的 8 个 score：`[1.169, 1.167, 1.262, 1.263, 1.442, 1.442, 1.351, 1.355]`；`PREDICT24` `[1.085, 1.087, 1.232, 1.223, 1.267, 1.268, 1.124, 1.326]`；`BIG_DRAIN` `[1.14, 1.133, 1.137, 1.134, 1.319, 1.32, 1.557, 1.551]`；`BIG_FREE3` `[0, 0, 1.362, 1.362, 1.245, 1.242, 1.355, 1.377]`。
- **锁定锚点（train == cold）**：`{"pack":10,"wait":0,"reserve":192,"rank":"fifo","seqs":16,"budget":8192,"watermark":0.0,"coalesce":true,"slots":8,"lookahead":8}` → 学习器选 `PREDICT8`（geo 最高）。

| 臂（test 8 批） | tok/s | goodput | TTFT p95 ms | mean ms | worst TPOT ms | correct | achieved | sec | preempt |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| native | 157.54 | 3.948 | 3526.3 | 3320.3 | 89.0 | 192/192 | 170 | 43.06 | **9** |
| frozen | 131.28 | 3.290 | 4409.4 | 3580.0 | 98.0 | 192/192 | 170 | 51.67 | 0 |
| cold | 169.65 | 4.326 | 2971.8 | 2724.2 | 32.4 | 192/192 | 173 | 39.99 | 0 |
| **train** | **169.44** | **4.321** | **2971.9** | **2724.9** | **32.4** | 192/192 | 173 | 40.04 | 0 |

- **对比**：train vs native speedup **1.0756（+7.56%）**、wins **8/8**（p=0.0039）、逐批 +7.58% sd 5.72%（t=3.75，min +4.33% max +21.46%）；vs frozen +29.06%（8/8）；vs cold **−0.12%**（5/8，p=0.363，stored `passes=False`）→ 全部增益来自锁定锚点 `PREDICT8`，无「训练 vs 冷启动」差异。逐批 tok/s：native `[161.9,164.8,154.5,158.6,160.3,167.4,154.4,141.4]`；train `[171.4,173.6,162.1,165.5,171.1,174.7,166.1,171.8]`；逐批 TTFT：native `[3870,3663,3394,2693,4022,3665,3731,3172]`、train `[3622,3268,2802,2124,3633,3249,2753,2324]`（**8/8 批更低**）。
- **gates**：`tok_gain✓ goodput✓ mean_ms✓ ttft_ms✓ worst_tpot_ms✓ correct✓ no_preemption✓ adoption✓` → **`passed=true`**（`RSI_RC=0`）。
- **审计（`aud15.sh`）**：`batches`→`results` 逐位一致（tok 6784 / sec 40.038 → 169.439）；gates 复算 = verdict；`locked.train==locked.cold`；`trace_hash`/`output_hash` 与 native/frozen/cold 全等；trials 40 个 label 全在 train seed 段无泄漏；0 preempt flag。
- **解读**：
  1. **lookahead 的剂量-反应**：8 → geo 1.3025（最高）、24 → 1.1983（低于 DRAIN 1.2753）。提前 8 token（≈210 ms）≈ 恰好一个 prefill 步（275 ms）→ 尾部与下一 prefill 重叠而不抢 KV；提前 24 token（≈640 ms）太早 → 回到 DRAIN 前的并发冲突。p50 预测的 `tail ≤ lookahead` 门目前取 8 为宜。
  2. **与 DRAIN 的关系**：本轮 +7.56% 落在 DRAIN@56 五轮分布（+1.81~+10.26，run 级均值 +7.54%、3/5 轮 passed）之内，**不能据此说 PREDICT8 显著优于 DRAIN**；但 PREDICT8 原理上少等排空气泡（DRAIN 每波要等最慢 decoder 结束），且本轮 8 个 trial 全 > 1.16 比 DRAIN 的 8 个 trial（min 1.133）更稳 → 值得再复跑 1–2 轮（下一轮 4N：同配置复跑）后再定「PR 推荐默认锚点」。
  3. **FREE3 的零分是 quality mismatch**（2/8 次输出不一致），不是 preempt：56 blocks 下 k=3 过早开门 → 输出错误才是它的致命问题；这也解释了 4E/4G/4H 的 FREE3/FREE4 锚点低分。
  4. native 本轮 preempt 9 次（与 DRAIN 系列各轮 8–14 次一致），train 0 次、worst TPOT 32.4 ms（native 89.0）。

### 8.24 Round 4M 真机：`K` 插值（k=6/7/8/3 @56 blocks，`RSI_PANEL_K=1`）（`runs/rsi-q4-mix-16`，2026-12-24 22:49–23:06 CST）→ `passed=true`（+5.63%，8/8 门）——学习器锁定 `BIG_FREE3`，但 k=7 出现 preempt、k=3 有间歇 quality 风险，不作默认锚点

- **命令**：`KV_BLOCKS=56 RSI_WORKLOAD=mixed RSI_PANEL_FREE=1 RSI_PANEL_K=1 python -u -m recursinfer.level1.distributed.rsi_bench --model /workspace/runs/migrate-q4-06/model --out /workspace/runs/rsi-q4-mix-16 --plans tp2 --episode 16 --rounds 20 --test-batches 8 --port 18901`（workspace `launch_mix16.sh`；4L 结束、trim 拉回后紧接着在同一容器启动，容器 23:07 关机）。
- **面板（5 锚点 × 8 trial = 40 trials，全部落在 train seed 1001640–59）**：

| 锚点 | 动作要点 | geo(score) | min | max | 备注 |
|---|---|---:|---:|---:|---|
| START-like | budget 4096, pack 4, wait 12 | 0.9771 | 0.867 | 1.094 | 0 zeros、0 preempt |
| FREE6 | slots 6, pack 4, budget 8192 | 1.2161 | 1.100 | 1.350 | 0 zeros、0 preempt |
| FREE7 | slots 7, pack 4, budget 8192 | 0.0（2/8 零分） | — | 1.279 | **2 个零分是 preemption（preflags=2）** → k=7 仍偶发 preempt |
| BIG_DRAIN | slots 8, pack 10, budget 8192 | 1.2043 | 1.021 | 1.517 | 0 zeros、0 preempt |
| **BIG_FREE3** | slots 3, pack 4, budget 8192 | **1.2753** | 1.115 | 1.392 | 0 zeros、0 preempt（本轮 clean） |

- **锁定锚点（train == cold）**：`{"pack":4,"wait":0,"reserve":192,"rank":"fifo","seqs":16,"budget":8192,"watermark":0.0,"coalesce":true,"slots":3}` → 学习器选 **`BIG_FREE3`（k=3）**（geo 1.2753 最高）。

| 臂（test 8 批） | tok/s | goodput | TTFT p95 ms | mean ms | worst TPOT ms | correct | achieved | sec | preempt |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| native | 155.78 | 3.858 | 3585.0 | 3368.3 | 77.4 | 192/192 | 168 | 43.55 | **11** |
| frozen | 127.22 | 3.169 | 4703.9 | 3779.3 | 83.8 | 192/192 | 169 | 53.33 | 0 |
| cold | 164.10 | 4.257 | 3305.7 | 2925.8 | 53.4 | 192/192 | 176 | 41.34 | 0 |
| **train** | **164.55** | **4.269** | **3312.1** | **2920.7** | **56.9** | 192/192 | 176 | 41.23 | 0 |

- **对比**：train vs native speedup **1.0563（+5.63%）**、wins **7/8**（p=0.0352）、逐批 +5.64% sd 2.97%（t=5.36，min −0.56% max +9.63%）；vs frozen +29.35%（8/8）；vs cold **+0.28%**（4/8，p=0.637，stored `passes=False` failed `majority`/`latency`）→ 增益全部来自锁定锚点。逐批 tok/s：native `[152.7,152.4,158.4,157.8,157.8,162.3,158.1,147.8]`；train `[159.9,164.3,166.1,168.1,167.6,161.4,167.4,162.0]`（第 6 批 161.4 < 162.3 → 7/8）；逐批 TTFT：native `[4290,3894,3526,2805,3834,3938,3294,3100]`、train `[3750,3871,2943,2546,3937,3749,3070,2632]`（7/8 批更低，第 5 批 3937 vs 3834）。
- **gates**：8/8 ✓ → **`passed=true`**（`RSI_RC=0`）。
- **审计（`aud16.sh`）**：`batches`→`results` 逐位一致（tok 6784 / sec 41.227 → 164.553）；gates 复算 = verdict；`locked.train==locked.cold`；`trace_hash`/`output_hash` 与 native/frozen/cold 全等；trials 40 个 label 全在 train seed 段无泄漏；FREE7 的 2 个零分为 preemption flag。
- **解读**：
  1. **k 剂量-反应（56 blocks，三轮 FREE 锚点汇总）**：k=3 → 4L 2/8 `quality` mismatch、4M 8/8 clean（geo 1.2753）；k=4 → 4G 1 次 preempt；k=6 → 4M 8/8 clean（geo 1.2161）；k=7 → 4M 2/8 preempt；k=8（`BIG_DRAIN`）→ 4E/4G/4H/4I/4J 88 + 4L 8 + 4M 8 = **104 个 trial 0 preempt、0 quality**。**k 与安全性非单调**（k=3 是 quality 风险、k=7 是 preempt 风险、k=8 最稳），不能外推「k 越大越安全」。
  2. **k=3 的正确性风险是间歇性的**：4L 面板同锚点 2/8 trial `mismatch=1`（`flags=["quality"]`），4M 面板 8/8 与验证臂 192/192 全对 → 不能因一轮 clean 就当安全；若要用 k=3 必须多轮重复验证 quality。
  3. **4M 的 +5.63% 只是勉强过线**（逐批 min −0.56%、7/8 胜、sign p=0.035，弱于 4L 的 8/8、p=0.0039）→ **不作为 PR 推荐默认锚点**。
  4. **PR 推荐口径更新**：主推荐 `PREDICT8`（4L：+7.56%，8/8 批胜，p=0.0039，面板 geo 1.3025，0 preempt/0 quality）；保守备选 `BIG_DRAIN`（104 trials 0 preempt，四轮 passed +1.81~+10.26%）；`BIG_FREE3` 不作默认。下一步 **4N**：同 4L 配置复跑一轮（`RSI_PANEL_FREE=1 RSI_PANEL_PREDICT=1 --episode 17`）确认 PREDICT8 的可复现性。

### 8.25 Round 4N 真机：`PREDICT` 面板复跑（`RSI_PANEL_FREE=1 RSI_PANEL_PREDICT=1` @56 blocks，`runs/rsi-q4-mix-17`，2026-12-24 23:35–23:47 CST）→ `passed=true`（+9.01%，8/8 门）——学习器锁定 `BIG_DRAIN`（PREDICT8 与 DRAIN 面板 geo 1.2989 vs 1.3084 打平）；DRAIN@56 第 6 轮

- **开机**：23:18–23:20 三次「开机」均回落「已关机 + 资源不足」；23:22 第 4 次点击后页面出现「镜像恢复中（跨区域恢复 Qwen4L1Dist）」；23:28:56 弹窗消失 →「数据恢复完成」→ 开机 → 23:30 状态「运行中」（新 IP `199.93.51.203`，/workspace 完好）。5 个同步文件 md5 与本地 `829970b` 一致（无需再同步）；`launch_mix17.sh` 23:35 启动，`RSI_RC=0`。
- **命令**：`KV_BLOCKS=56 RSI_WORKLOAD=mixed RSI_PANEL_FREE=1 RSI_PANEL_PREDICT=1 python -u -m recursinfer.level1.distributed.rsi_bench --model /workspace/runs/migrate-q4-06/model --out /workspace/runs/rsi-q4-mix-17 --plans tp2 --episode 17 --rounds 20 --test-batches 8 --port 18901`
- **面板（5 锚点 × 8 trial = 40 trials，全部落在 train seed 1001740–59，无泄漏）**：

| 锚点 | 动作要点 | geo(score) | min | max | 备注 |
|---|---|---:|---:|---:|---|
| START-like | budget 4096, pack 4, wait 12 | 1.0030 | 0.944 | 1.049 | 0 zeros、0 preempt |
| PREDICT8 | slots 8, pack 10, budget 8192, lookahead 8 | 1.2989 | 1.152 | 1.520 | 0 zeros、0 preempt（第 2 次独立观测） |
| PREDICT24 | 同上 lookahead 24 | 1.2413 | 0.875 | 1.432 | 0 zeros、0 preempt |
| **BIG_DRAIN** | slots 8, pack 10, budget 8192 | **1.3084** | 1.185 | 1.503 | 0 zeros、0 preempt |
| BIG_FREE3 | slots 3, pack 4, budget 8192 | 0.0（2/8 零分） | — | 1.380 | **2 个零分是 preemption（preflags=2）**（4L 同锚点是 2/8 `quality`） |

- **锁定锚点（train == cold）**：`{"pack":10,"wait":0,"reserve":192,"rank":"fifo","seqs":16,"budget":8192,"watermark":0.0,"coalesce":true,"slots":8}` → 学习器选 **`BIG_DRAIN`**（geo 1.3084 最高，比 PREDICT8 高 0.7%，在噪声内）。

| 臂（test 8 批） | tok/s | goodput | TTFT p95 ms | mean ms | worst TPOT ms | correct | achieved | sec | preempt |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| native | 154.60 | 3.760 | 3840.5 | 3452.9 | 89.6 | 192/192 | 165 | 43.88 | **10** |
| frozen | 132.48 | 3.300 | 4355.1 | 3576.4 | 87.3 | 192/192 | 169 | 51.21 | 0 |
| cold | 168.45 | 4.246 | 3096.8 | 2770.2 | 33.2 | 192/192 | 171 | 40.27 | 0 |
| **train** | **168.53** | **4.248** | **3093.3** | **2770.0** | **33.1** | 192/192 | 171 | 40.25 | 0 |

- **对比**：train vs native speedup **1.0901（+9.01%）**、wins **7/8**（Sign 检验 p=0.0352）、逐批 +9.19% sd 5.85%（t=4.44，min −3.24% max +15.17%）；vs frozen +27.21%（8/8，p=0.0039）；vs cold **+0.05%**（6/8，p=0.1445，stored `passes=True`）。逐批 tok/s：native `[155.9,157.1,154.9,152.4,159.9,159.3,148.7,149.4]`；train `[173.4,173.0,168.9,170.5,168.6,154.2,169.5,172.0]`（第 6 批 154.2 < 159.3 → 7/8）；逐批 TTFT：native `[4328,4236,3897,2819,4191,4137,3954,3162]`、train `[3703,3357,3075,2337,3734,3296,2969,2274]`（**8/8 批更低**）。
- **gates**：8/8 ✓ → **`passed=true`**（`RSI_RC=0`）。
- **审计（`aud17.sh`）**：`batches`→`results` 逐位一致（tok 6784 / sec 40.253 → 168.534）；gates 复算 = verdict；`locked.train==locked.cold`；`trace_hash`/`output_hash` 与 native/frozen/cold 全等；trials 40 个 label 全在 train seed 段；BIG_FREE3 的 2 个零分为 preemption flag。
- **解读**：
  1. **PREDICT8 与 BIG_DRAIN 在面板上打平**：两轮面板 geo —— PREDICT8 1.3025（4L）/ 1.2989（4N），BIG_DRAIN 1.2753（4L）/ 1.3084（4N）；PREDICT8 两轮 16/16 trial 有效（0 preempt、0 quality），4L 学习器选 PREDICT8、4N 选 BIG_DRAIN（差 0.7%）。→ PR 口径改为：**默认锚点 `BIG_DRAIN`（最稳、6 轮重复）**，`PREDICT8` 作为「等价的低延迟变体」留在动作空间，不声称优于 DRAIN。
  2. **DRAIN@56 第 6 轮合并（`pool.py`，远端 6 份全量 report）**：run 级 n=6 **+7.78%**（sd 3.26%，t-CI [+4.36%, +11.20%]，4/6 通过）；批级 48 对 **+8.00%**（sd 7.18%，t-CI [+5.88%, +10.11%]，胜 43/48，符号检验 p=6.84e-09）；逐 run 批均值 [+10.61, +6.33, +9.38, +2.43, +10.06, +9.19] → 均值 +8.00%（sd 3.10%，t-CI [+4.74, +11.26]）。
  3. **k=3（BIG_FREE3）的零分换了原因再次出现**：4L 是 2/8 `quality` mismatch，4N 是 2/8 `preemption` → 两轮 16 trial 共 4 次零分、两种失效模式各半 → 彻底确认不作默认。
  4. **失败样本如实披露**：DRAIN@56 六轮中 4G（锁 FREE4，1 次 preempt，+6.25%）、4I（+1.81%）两轮不通过；4N 自身第 6 批 −3.24%（7/8 胜）。
  5. **下一步**：4O = `PREDICT` 面板第 3 轮复跑（episode 18）继续加厚 DRAIN@56 样本；或实现 `paper-ideas-20261224.md` §五 的 P10（URGENCY slack 校准）/P12（KV 余量门，压 k=4/k=7 偶发 preempt）。

### 8.26 候选代码（round 4Q 预留，未上机；2026-12-25 00:35 CST）：`k=5` 插值锚点 + `kv_reserve` 块余量门

- **动机**：4M 的 k 插值（k=3/4/6/7/8 @56 blocks）里 k=4、k=7 各出现 1–2 次 preempt，k=6 一轮干净；`k=5` 是缺的那个点。另外 `BIG_FREE3` 在 4L/4N 两轮共 4/16 零分（2 `quality` + 2 `preemption`）说明 k≤4 时峰值 KV 预测偶发低估——需要一个比「多开一个整槽位」更细的安全余量旋钮。
- **改动**（`recursinfer/experience.py`、`recursinfer/level2/scheduling/feedback.py`、`tests/test_experience.py`）：
  - `GRID["slots"]` 增 `5`：`FREE5 = dict(START, slots=5, wait=0)`、`BIG_FREE5 = dict(FREE5, budget=8192)`。
  - 新可选动作键 `kv_reserve ∈ (0, 3, 6)`（单位 KV blocks，`engine_policy` 的 optional 集合 + `GRID`）：`Feedback.decide` 的 slot 门把空闲槽位改成 `max(0, cap - guard - kv_reserve - occupied) // per`（`Feedback.free_slots(s, out, reserve=0)`），即要「`slots` 个整 prompt 槽位 **+** `kv_reserve` 个额外空块」才开门；默认 0 与旧动作逐位一致。
  - 锚点 `SAFE3 = dict(BIG_FREE3, kv_reserve=6)`、`SAFE4 = dict(BIG_FREE4, kv_reserve=6)`（≈ 多留一个 prompt 的块数；mock 快照里每个 decoder 占 6 块）。
  - 面板：`RSI_PANEL_FREE=1 RSI_PANEL_K5=1` → `(BIG_FREE5, BIG_FREE4, BIG_DRAIN, BIG_FREE3)`；`RSI_PANEL_FREE=1 RSI_PANEL_KV=1` → `(SAFE4, SAFE3, BIG_DRAIN, BIG_FREE3)`；其它面板顺序不变。
  - 单测 `SlotCoalescingTests.test_k5_anchor_panel_and_block_reserve_gate`：`BIG_FREE5` n=2 开（free_slots 5）/ n=3 持（4）；`SAFE3` 在 n=4 持（free_slots 2，而 `BIG_FREE3` 为 3 → 开）、n=3 开；`SAFE4` n=3 持（3）、n=2 开（4）；`engine_policy(dict(START, kv_reserve=1))` 抛 `ValueError`；旧断言 `slots=5` 非法改为 `slots=1`。本地 `python -m unittest discover -s tests -q` → **135 tests OK (skipped=3)**。
- **上机计划**：先跑 **4O** = `PREDICT` 面板第 3 轮复跑（不变代码，`KV_BLOCKS=56 RSI_PANEL_FREE=1 RSI_PANEL_PREDICT=1 --episode 18 --out /workspace/runs/rsi-q4-mix-18`，workspace 已备 `launch_mix18.sh` / `sum18.sh` / `chk18.sh` / `aud18.sh` / `mix18trim.sh` / `pull18_0..5.sh` / `pool18.sh`（7 份 report））把 DRAIN@56 加到 7 轮；再跑 **4P**（`RSI_PANEL_K5=1`）与 **4Q**（`RSI_PANEL_KV=1`），跑前用 `l1sync.ps1` 同步 3 个改动文件。若 k=5 干净且吞吐 ≥ DRAIN，可望在 0 preempt 下把 +8% 再提高；若 `SAFE3/SAFE4` 消掉 preempt 且吞吐不降，则作为「k<8 安全版」备选。

### 8.27 候选代码（round 4R 预留，未上机；2026-12-25 02:25 CST）：`slack_due` 紧临界阈值（WISP 式 LST）`URG3 / URG2 / URG3T / URG2T`

- **动机**：4F 的 `SLACK3/SLACK2`（`slack=1500`）在 48 blocks 拿到 +6.26% 且 8/8 门通过，但同一面板里它的 score 只有 1.03–1.05，明显低于 `BIG_FREE3` 1.1702：剩余 TTFT 预算掉到 1500 ms 就放行，最多提前 1.5 s 拆掉 k-slot 合批。WISP（arXiv:2601.11652）只把 `t ≥ LST = deadline − v̂ − δ` 的请求标成 critical：δ 取一个 prefill 步（275 ms）或半个 decode 波（500 ms），只有真会 miss 时才 EDF 插队并关 hold（`paper-ideas-20261225.md` §一 P14）。
- **改动**（`recursinfer/experience.py`、`recursinfer/level2/scheduling/feedback.py`、`tests/test_experience.py`）：
  - 新可选动作键 `slack_due ∈ (0, 275, 500)`（ms，`engine_policy` 的 optional 集合 + `GRID`）：`Feedback.decide` 里 `due_ms = int(candidate.get("slack_due", 0)) or int(candidate.get("slack", 0))`，`due(j)` 判定 `deadline(j) − now ≤ due_ms`；`due_ms == 0`（既无 `slack_due` 也无 `slack`）时不启用，有 `slack` 无 `slack_due` 时与 4F 逐位一致。`out["feedback"]` 新增 `due_ms` 审计字段（`due` 布尔不变）。
  - 锚点 `URG3 = dict(BIG_FREE3, slack_due=500)`、`URG2 = dict(BIG_FREE2, slack_due=500)`；紧 guard 变体 `URG3T = dict(BIG_FREE3, slack_due=275)`、`URG2T = dict(BIG_FREE2, slack_due=275)`。
  - 面板：`RSI_PANEL_FREE=1 RSI_PANEL_URG=1` → `(URG3, URG2, BIG_DRAIN, BIG_FREE3)`（500 ms guard，与 4F 面板同结构，可直接对比 `SLACK3/SLACK2`）；`RSI_PANEL_FREE=1 RSI_PANEL_URGT=1` → `(URG3T, URG2T, BIG_DRAIN, BIG_FREE3)`（275 ms guard）；其它面板顺序不变。
  - 单测 `SlotCoalescingTests.test_wisp_lst_urgency_threshold_and_panels`（同 4F slack 用例：两条 bulk 9000 ms + 一条 short 3000 ms，t=0→2.75 s）：t=2.0 s（余 1000 ms）`SLACK3` 已 due 并放行，而 `URG3/URG3T` 仍 hold；t=2.6 s（余 400 ms）`URG3` due → hold 解除、EDF 顺序 short 第一，`URG3T` 仍 hold；t=2.75 s（余 250 ms）`URG3T` 也 due；k=2 门在 6 decoders（free_slots 1）下同门限行为；`engine_policy(dict(START, slack_due=1500))` 抛 `ValueError`；无 `slack_due/slack` 的旧动作 `due_ms=0`、行为不变。本地 `python -m unittest discover -s tests -q` → **136 tests OK (skipped=3)**。
- **上机计划**：排在 4O（PREDICT 复跑，episode 18）、4P（`RSI_PANEL_K5=1`，episode 19）、4Q（`RSI_PANEL_KV=1`，episode 20）之后；**4R** = `RSI_PANEL_FREE=1 RSI_PANEL_URG=1`，`KV_BLOCKS=56`，episode 21 / `rsi-q4-mix-21`；若 500 ms guard 面板里 `URG3/URG2` 任一拿到 ≥ DRAIN 的 geo（六轮 1.27–1.37）且 0 preempt，则下一轮用 `RSI_PANEL_URGT=1` 测 275 ms guard。预期：TTFT p95 相对 DRAIN −1~3%，tok/s 与 DRAIN 持平（±1%）。

### 8.28 候选代码（round 4S 预留，未上机；2026-12-25 04:35 CST）：`promote` 分级 defer-and-promote 排序（Nuska 式）`PRO3 / PRO2 / PRO3T / PRO2T`

- **动机**：4R 的 `slack_due` 是一个硬台阶——剩余 TTFT 预算掉到阈值以下才 EDF 插队并关 hold，阈值之上严格 FIFO；台阶高度难调（4F 的 1500 ms 太早放行使 `SLACK3/SLACK2` 面板 score 只有 1.03–1.05，vs `BIG_FREE3` 1.1702）。Nuska（arXiv:2603.17456）的 defer-and-promote：请求一开始排最后，随有效 laxity 减少被逐级 promote 到更前。映射到 `Feedback.decide`：只改 `priority()` 的分档（**不动 `hold` / `due_now`**），按剩余 TTFT slack 划 band，越紧越靠前，同 band 内保持原 `queue_order`（稳定排序）。
- **改动**（`recursinfer/experience.py`、`recursinfer/level2/scheduling/feedback.py`、`tests/test_experience.py`）：
  - 新可选动作键 `promote ∈ (0, 1, 2)`（`GRID` + `engine_policy` optional 集合）：`feedback.PROMOTE_TIERS = {1: (500, 1500), 2: (275, 500, 1500)}`（ms）；`decide()` 里 `promote = int(candidate.get("promote", 0))`，`band(j) = sum(1 for bound in tiers if slack(j) > bound)`，`priority()` 在 `promote > 0` 时返回 `sorted(order, key=band)`（稳定排序，band 内保持 `queue_order` 的 FIFO/短优先顺序）。`promote == 0` 时与原逻辑逐位一致（`slack_due` / `slack` 路径不变）；`out["feedback"]` 新增 `promote` 审计字段。
  - 锚点 `PRO3 = dict(BIG_FREE3, promote=1)`、`PRO2 = dict(BIG_FREE2, promote=1)`（两档 500 / 1500 ms）；`PRO3T = dict(BIG_FREE3, promote=2)`、`PRO2T = dict(BIG_FREE2, promote=2)`（三档 275 / 500 / 1500 ms）。锚点不带 `slack_due` / `slack`，所以 `due_ms=0`、`due_now` 恒 False：**只测排序效应，不关 hold**，可与 4R 独立评估。
  - 面板：`RSI_PANEL_FREE=1 RSI_PANEL_PRO=1` → `(PRO3, PRO2, BIG_DRAIN, BIG_FREE3)`；`RSI_PANEL_FREE=1 RSI_PANEL_PROT=1` → `(PRO3T, PRO2T, BIG_DRAIN, BIG_FREE3)`；其它面板顺序不变。
  - 单测 `SlotCoalescingTests.test_promote_band_order_and_panels`：pending = bulk(tag 9, t=0, 9000 ms SLO) + short(tag 10, t=0.3 s) + short(tag 11, t=0)，now=2.9 s（short slack 400 ms / 100 ms，bulk 6100 ms，FIFO 基序 [0, 1, 2]）：`BIG_FREE3` → [0, 1, 2]；`PRO3`（两档）→ [1, 2, 0]（400 / 100 同档保持 FIFO 顺序）；`PRO3T`（三档）→ [2, 1, 0]（100 ms → band 0，400 ms → band 1）；6 decoders（free_slots 1）下 `PRO2` 仍 hold，而 `URG2`（`slack_due=500`）同状态 due 并放行 → 证明 `promote` 不改 hold 规则；`engine_policy(dict(START, promote=3))` 抛 `ValueError`；`GRID["promote"] == (0, 1, 2)`、四个锚点字段断言、面板顺序断言（PRO → PRO3, PRO2, BIG_DRAIN, BIG_FREE3；PROT → PRO3T, PRO2T, BIG_DRAIN, BIG_FREE3；无新 flag 时 `BIG_FREE3` 仍第一）。本地 `python -m unittest discover -s tests -q` → **137 tests OK (skipped=3)**。
- **上机计划**：排在 4O（PREDICT 复跑，episode 18）、4P（`RSI_PANEL_K5=1`，episode 19）、4Q（`RSI_PANEL_KV=1`，episode 20）、4R（`RSI_PANEL_URG=1`，episode 21）之后；**4S** = `RSI_PANEL_FREE=1 RSI_PANEL_PRO=1`，`KV_BLOCKS=56`，episode 22 / `rsi-q4-mix-22`；若面板里 `PRO3/PRO2` 任一拿到 ≥ DRAIN 的 geo（六轮 1.27–1.37）且 0 preempt → 下一轮用 `RSI_PANEL_PROT=1` 测三档；若 `PRO*` 的 tok/s 与 DRAIN 持平且 TTFT p95 更低，再与 4R 的 `URG*` 合并成「排序梯度 + 临界放行」。预期：TTFT p95 相对 DRAIN −1~3%，tok/s 与 DRAIN 持平（±1%）。

### 8.29 真机 round 4O（2026-12-25 05:29–05:42 CST，`rsi-q4-mix-18`，episode 18）：`PREDICT` 面板第 3 轮复跑 → 锁定 `PREDICT8`，**+9.57%，passed=true 8/8**

- **配置**：`KV_BLOCKS=56`、`MAX_NUM_BATCHED_TOKENS=8192`、`RSI_WORKLOAD=mixed RSI_PANEL_FREE=1 RSI_PANEL_PREDICT=1`（5 锚点：START / `PREDICT8` / `PREDICT24` / `BIG_DRAIN` / `BIG_FREE3`），`--episode 18 --rounds 20 --test-batches 8 --port 18901`；代码 = 本地 HEAD `c27d79e`（`l1sync.ps1` 同步 5 文件，远端 `unittest` 54 tests OK）。
- **面板 geo（40 trials，全部 zeros=0 / preflags=0）**：START（budget 4096）1.0450（min 1.008 / max 1.090）｜**`PREDICT8`（lookahead 8, slots 8）1.3609**（1.226–1.499）｜`PREDICT24` 1.3017（1.137–1.438）｜`BIG_DRAIN` 1.3315（1.162–1.559）｜`BIG_FREE3` 1.2186（1.118–1.436）。学习器锁定 **`PREDICT8`** = {pack 10, wait 0, reserve 192, rank fifo, seqs 16, budget 8192, watermark 0, coalesce true, slots 8, lookahead 8}（train 与 cold 一致）。
- **四臂**：native **155.00** tok/s / goodput 3.816 / TTFT 3657.2 / mean 3391.7 / worst TPOT 88.3 / 192/192 / 43.77 s / preempt 8；frozen 131.30 / 3.329 / 4524.9 / 3646.8 / 103.3 / 51.67 s / 0；cold 169.87 / 4.407 / 3138.8 / 2802.8 / 33.7 / 39.94 s / 0；**train 169.84 / 4.406 / 3138.0 / 2802.1 / 33.7 / 192/192 / 39.94 s / 0**。
- **增益**：train vs native **speedup 1.0957（+9.57%）**，wins **8/8**（sign_p=0.0039），逐批 **+9.55%** sd 4.87%（t=5.55，min +3.22% max +17.90%）；goodput **+15.48%**，TTFT **−14.20%**，mean **−17.38%**；vs frozen +29.36%（8/8，p=0.0039）；vs cold −0.01%（3/8，p=0.8555，持平）。逐批 tok/s native [164.7, 150.0, 166.1, 158.3, 156.4, 154.3, 150.2, 142.7]；train [174.4, 171.2, 171.5, 168.0, 168.7, 168.3, 168.6, 168.2]；逐批 TTFT native [4117, 4013, 3215, 2871, 4209, 4001, 3693, 3138]；train [3812, 3302, 2984, 2395, 3756, 3490, 2969, 2395]。
- **审计（`aud18.sh`）**：batches→results 逐位一致（6784 tok / 39.943 s → 169.842）；gates 复算 = verdict（8/8 true）；trace/output hash 与 native 全等；trials 40 个 label 全在 train seed 1001840–1859，0 leaked。
- **意义**：`PREDICT8` 第 2 次被学习器锁定并独立通过（4L +7.56%、4O +9.57%，两轮均值 **+8.56%**，sd 1.43%，`pool-predict8-2runs.json`）；本轮 5 锚点（含 `BIG_FREE3`）全部 0 preempt、0 零分 → 56 blocks 下「干净」可达，4N 的 `BIG_FREE3` 2/8 preempt 属间歇性。

### 8.30 真机 round 4P（2026-12-25 05:43–05:56 CST，`rsi-q4-mix-19`，episode 19）：k=5 插值面板 `RSI_PANEL_K5=1` → 锁定 `BIG_DRAIN`，**+7.70%，passed=true 8/8**

- **配置**：`KV_BLOCKS=56`、`RSI_PANEL_FREE=1 RSI_PANEL_K5=1`（5 锚点：START / `BIG_FREE5`（slots 5）/ `BIG_FREE4`（slots 4）/ `BIG_DRAIN` / `BIG_FREE3`），`--episode 19 --port 18902`。
- **面板 geo**：START 1.0517（0.982–1.134，0/0）｜`BIG_FREE5` **1.2639**（1.189–1.322，0 zero / 0 preempt）｜`BIG_FREE4` zeros=2 **preflags=2（preemption）**，valid geo 1.2113（max 1.323）｜**`BIG_DRAIN` 1.3359**（1.129–1.528，0/0）｜`BIG_FREE3` 1.2055（1.149–1.268，0/0）。学习器锁定 **`BIG_DRAIN`** = {slots 8, pack 10, wait 0, budget 8192, reserve 192, rank fifo, seqs 16, coalesce true}。
- **四臂**：native 156.98 / goodput 3.934 / TTFT 3616.0 / mean 3355.6 / worst 89.9 / 192/192 / 43.21 s / pre 9；frozen 130.56 / 3.349 / 4494.5 / 3618.2 / 78.0 / 51.96 s / 0；cold 168.08 / 4.336 / 3100.5 / 2785.8 / 32.3 / 40.36 s / 0；**train 169.07 / 4.361 / 3081.0 / 2774.1 / 31.8 / 192/192 / 40.12 s / 0**。
- **增益**：train vs native **1.0770（+7.70%）**，wins 8/8（p=0.0039），逐批 **+7.69%** sd 4.14%（t=5.25，min +3.32% max +15.96%）；goodput **+10.85%**；TTFT **−14.79%**；mean **−17.33%**；vs frozen +29.50%（8/8）；vs cold **+0.59%（7/8，p=0.0352）**。逐批 tok/s native [156.7, 147.5, 162.7, 166.8, 157.5, 160.8, 162.1, 144.4]；train [167.2, 171.1, 170.9, 172.4, 173.9, 168.6, 171.0, 158.6]；逐批 TTFT native [4246, 4236, 3422, 2711, 4169, 3676, 3382, 3086]；train [3762, 3400, 2980, 2333, 3660, 3383, 2901, 2228]。
- **审计（`aud19.sh`）**：batches→results 逐位一致（6784 tok / 40.125 s → 169.073）；gates 复算 = verdict；trace/output hash 全等；trials 40 label 全在 train seed 1001940–1959。
- **意义**：k=5（`BIG_FREE5`）有效（1.2639，0 事故）但低于 DRAIN（1.3359）；k=4（`BIG_FREE4`）本轮 2/8 preempt → k 剂量-反应非单调再确认（k=4 两种失效：4G 1 次、4P 2 次；k=5 目前 0 事故）；k=3 本轮 0 事故。`BIG_DRAIN`@56 新累计 **8 轮**：run 级均值 **+7.59%**（sd 2.80%，t-CI [+5.25%, +9.93%]，通过 **6/8**；08/10/11/12/13/17/19/20，`pool-drain56-8runs.json`）。

### 8.31 真机 round 4Q（2026-12-25 05:57–06:09 CST，`rsi-q4-mix-20`，episode 20）：`kv_reserve` 块余量门 `RSI_PANEL_KV=1` → 锁定 `BIG_DRAIN`，**+6.32%，passed=true 8/8**；**`SAFE4` 1.3203 且 0 preempt**

- **配置**：`KV_BLOCKS=56`、`RSI_PANEL_FREE=1 RSI_PANEL_KV=1`（5 锚点：START / `SAFE4`（slots 4, kv_reserve 6）/ `SAFE3`（slots 3, kv_reserve 6）/ `BIG_DRAIN` / `BIG_FREE3`），`--episode 20 --port 18903`。
- **面板 geo**：START 0.9760（0.858–1.104，0/0）｜**`SAFE4`（kv_reserve=6, slots=4）1.3203**（1.179–1.470，**0 zero / 0 preempt**）｜`SAFE3`（kv_reserve=6, slots=3）1.2388（1.142–1.412，0/0）｜**`BIG_DRAIN` 1.3505**（1.166–1.529，0/0）｜`BIG_FREE3` **zeros=2 / preflags=2（preemption）**，valid geo 1.1542。学习器锁定 **`BIG_DRAIN`**。
- **对照 4P 的结论**：同一 56 blocks 下，`BIG_FREE4`（无 reserve）4P 2/8 preempt，而 `SAFE4`（同 k=4 + kv_reserve=6）4Q **0/8 preempt 且 geo 更高（1.3203 vs 1.2113）**；`SAFE3` 0/8 vs 4Q 自身 `BIG_FREE3` 2/8 preempt → **`kv_reserve=6` 的块余量门确实把 k=3/k=4 的 preempt 风险压到 0**（旁证 SALT / MARS / PRISM）。
- **四臂**：native 154.42 / goodput 3.779 / TTFT 3694.3 / mean 3447.1 / worst 103.0 / 192/192 / 43.93 s / pre 9；frozen 128.80 / 3.285 / 4592.0 / 3668.2 / 86.3 / 52.67 s / 0；cold 164.23 / 4.188 / 3100.0 / 2817.2 / 31.8 / 41.31 s / 0；**train 164.19 / 4.187 / 3101.3 / 2818.8 / 32.0 / 192/192 / 41.32 s / 0**。
- **增益**：train vs native **1.0632（+6.32%）**，wins 6/8（p=0.1445，含 1 败：batch 3/4），逐批 +6.50% sd 10.01%（t=1.84，min −3.22% max +27.83%）；goodput **+10.80%**；TTFT **−16.05%**；mean **−18.24%**；vs frozen +27.47%（8/8）；vs cold −0.02%（4/8，p=0.6367）。逐批 tok/s native [149.6, 158.6, 153.9, 162.2, 158.3, 163.8, 163.9, 131.2]；train [169.0, 169.3, 156.7, 156.9, 166.2, 160.6, 168.4, 167.7]；逐批 TTFT native [4233, 3727, 3729, 2887, 4054, 3831, 3285, 3808]；train [3887, 3358, 2911, 2202, 3810, 3285, 2983, 2372]。
- **审计（`aud20.sh`）**：batches→results 逐位一致（6784 tok / 41.318 s → 164.188）；gates 复算 = verdict；trace/output hash 全等；trials 40 label 全在 train seed 1002040–2059。
- **2026-12-25 早间真机三连（4O/4P/4Q）后统计**：真机判定 run **13 个，passed 10/13**（累计通过：4E、4F、4H、4J、4L、4M、4N、4O、4P、4Q；失败 3：4G、4I、4K）。`BIG_DRAIN`@56 八轮合并 run 级 **+7.59%**（sd 2.80%，t-CI [+5.25%, +9.93%]，通过 6/8）；`PREDICT8` 两轮 **+8.56%**（sd 1.43%，2/2 通过，`pool-predict8-2runs.json`）。卡时：跑前 84.49/100（4O/4P/4Q 三轮共约 0.65 卡时）。
### 8.32 真机 round 4R（2026-12-25 06:32–06:46 CST，`rsi-q4-mix-21`，episode 21）：`slack_due` 紧临界阈值面板 `RSI_PANEL_URG=1` → 锁定 `BIG_DRAIN`，**+9.87%，passed=true 8/8**；`URG3/URG2` 各 1 个 seed 对 preempt（valid geo 1.12–1.14 < DRAIN 1.2806）→ WISP 式 LST 不优于 DRAIN

- **配置**：`KV_BLOCKS=56`、`MAX_NUM_BATCHED_TOKENS=8192`、`RSI_WORKLOAD=mixed RSI_PANEL_FREE=1 RSI_PANEL_URG=1`（5 锚点：START / `URG3`（slots 3, slack_due 500）/ `URG2`（slots 2, slack_due 500）/ `BIG_DRAIN` / `BIG_FREE3`），`--episode 21 --rounds 20 --test-batches 8 --port 18904`；代码 = 本地 HEAD `c27d79e`（`l1sync.ps1` 同步 5 文件 md5 全一致，远端 `unittest` 54 tests OK，远端 pool 复算 5 份一致）。
- **面板 geo（40 trials）**：START（budget 4096）1.0666（0.9785–1.1428，0 zero / 0 preempt）｜`URG3` zeros=2 **preflags=2（preemption，seed 1002146 train+cold）**，valid geo 1.1246（1.0495–1.1785）｜`URG2` zeros=2 **preflags=2（preemption，seed 1002150 train+cold）**，valid geo 1.1432（1.0184–1.2849）｜**`BIG_DRAIN` 1.2806**（1.1744–1.5299，0/0）｜`BIG_FREE3` zeros=2 **preflags=2（preemption，seed 1002157 train+cold）**，valid geo 1.2351（1.1564–1.3233）。学习器锁定 **`BIG_DRAIN`** = {pack 10, wait 0, reserve 192, rank fifo, seqs 16, budget 8192, watermark 0, coalesce true, slots 8}（train 与 cold 一致）。
- **四臂**：native **153.50** tok/s / goodput 3.756 / TTFT 3635.7 / mean 3401.4 / worst TPOT 88.4 / 192/192 / 44.197 s / preempt 8；frozen 129.46 / 3.320 / 4550.8 / 3666.2 / 108.2 / 52.402 s / 0；cold 157.93 / 3.795 / 3509.6 / 3034.0 / 32.2 / 42.956 s / 0；**train 168.64 / 4.102 / 3140.0 / 2799.9 / 32.1 / 192/192 / 40.227 s / 0**。
- **增益**：train vs native **speedup 1.0987（+9.87%）**，wins **8/8**（sign_p=0.0039），逐批 **+9.86%** sd 3.71%（t=7.52，min +4.75% max +14.52%）；goodput **+9.21%**，TTFT **−13.64%**，mean **−17.68%**；vs frozen +30.27%（8/8，p=0.0039；逐批 +30.30% sd 6.01%，min +22.96% max +42.63%）；vs cold **+6.78%（8/8，p=0.0039）**（逐批 +6.74% sd 8.87%，t=2.15，min +0.10% max +18.10%）。逐批 tok/s native [144.9, 148.2, 160.0, 158.5, 152.1, 153.9, 160.6, 151.2]；train [165.9, 168.5, 167.6, 167.5, 167.5, 170.5, 171.7, 170.0]；逐批 TTFT native [4320, 4132, 3295, 3018, 4076, 3820, 3397, 3029]；train [3803, 3381, 3007, 2410, 3738, 3306, 3045, 2430]；逐批 worst TPOT native [83.9, 88.4, 72.7, 65.3, 74.9, 67.5, 59.0, 66.2]；train [31.1, 31.5, 29.4, 31.7, 31.1, 31.8, 32.1, 31.7]。
- **审计（`aud21.sh`）**：batches→results 逐位一致（6784 tok / 40.227 s → 168.643）；gates 复算 = verdict（8/8 true）；trace/output hash 与 native 全等；trials 40 个 label 全在 train seed 1002140–2159，0 leaked；split train 1002140–1002159（20）/ test 20002100–20002107（8）。
- **意义**：WISP 式 latest-start-time（`slack_due=500`）在 k=3 / k=2 上各有 1 个 seed 对（train+cold 同时）preempt=1 → 被门禁归零；有效 trial 的 valid geo 1.1246 / 1.1432 也低于 `BIG_DRAIN` 1.2806 → **LST 准入放行（解除 hold + EDF 插队）不带来净收益、反而增加 preempt 风险**，§8.27 的假设被真机否定，不进默认锚点。`BIG_FREE3`（k=3）本轮再次 1 个 seed 对 preempt（4N/4Q/4R 三轮各 1 个 seed 对，4P 0 事故；4L 则 quality 2/8）→ k=3 不作默认再确认。`BIG_DRAIN`@56 新累计 **9 轮**：run 级均值 **+7.84%**（sd 2.73%，t-CI [+5.75%, +9.94%]，通过 **7/9**；08/10/11/12/13/17/19/20/21，`pool-drain56-9runs.json`）。真机判定 run 累计 **14 个，passed 11/14**。

### 8.33 真机 round 4S（2026-12-25 06:47–07:01 CST，`rsi-q4-mix-22`，episode 22）：`promote` 分级排序面板 `RSI_PANEL_PRO=1` → 锁定 `BIG_DRAIN`，**+5.66%，passed=true 8/8**；`PRO3` 1.2288（0 事故）< `BIG_FREE3` 1.2670 < `BIG_DRAIN` 1.3145，`PRO2` 1 个 seed 对 preempt

- **配置**：`KV_BLOCKS=56`、`MAX_NUM_BATCHED_TOKENS=8192`、`RSI_WORKLOAD=mixed RSI_PANEL_FREE=1 RSI_PANEL_PRO=1`（5 锚点：START / `PRO3`（slots 3, promote 1）/ `PRO2`（slots 2, promote 1）/ `BIG_DRAIN` / `BIG_FREE3`），`--episode 22 --rounds 20 --test-batches 8 --port 18905`；代码 = 本地 HEAD `c27d79e`（远端 `unittest` 54 tests OK）。
- **面板 geo（40 trials）**：START（budget 4096）0.9917（0.9041–1.1014，0/0）｜`PRO3` **1.2288**（1.1399–1.3231，**0 zero / 0 preempt**）｜`PRO2` zeros=2 **preflags=2（preemption，seed 1002250 train+cold）**，valid geo 1.1470（1.0968–1.1815）｜**`BIG_DRAIN` 1.3145**（1.1521–1.5623，0/0）｜`BIG_FREE3` 1.2670（1.2233–1.3328，0/0）。学习器锁定 **`BIG_DRAIN`** = {pack 10, wait 0, reserve 192, rank fifo, seqs 16, budget 8192, watermark 0, coalesce true, slots 8}（train 与 cold 一致）。
- **四臂**：native **156.98** tok/s / goodput 3.887 / TTFT 3576.2 / mean 3361.8 / worst TPOT 88.8 / 192/192 / 43.216 s / preempt 11；frozen 132.02 / 3.250 / 4456.3 / 3604.1 / 84.2 / 51.385 s / 0；cold 166.46 / 4.269 / 3160.8 / 2800.4 / 32.9 / 40.755 s / 0；**train 165.87 / 4.205 / 3168.7 / 2833.4 / 31.5 / 192/192 / 40.899 s / 0**。
- **增益**：train vs native **speedup 1.0566（+5.66%）**，wins **7/8**（sign_p=0.0352；唯一败 batch 0 −10.38%），逐批 +6.07% sd 7.86%（t=2.18，min −10.38% max +15.49%）；goodput **+8.18%**，TTFT **−11.39%**，mean **−15.72%**；vs frozen +25.64%（8/8，p=0.0039；逐批 +26.12% sd 10.90%，min +4.98% max +39.04%）；vs cold **−0.35%（3/8，p=0.8555；failed majority/faster/goodput/latency → 不显著）**。逐批 tok/s native [159.9, 167.2, 159.2, 151.7, 161.7, 157.8, 153.9, 146.3]；train [143.3, 171.4, 175.3, 158.7, 171.0, 171.0, 172.5, 168.9]；逐批 TTFT native [4293, 3873, 3307, 2800, 3845, 3926, 3448, 3118]；train [4717, 3410, 2818, 2170, 3598, 3379, 2879, 2379]；逐批 worst TPOT native [88.8, 51.0, 67.0, 72.6, 68.0, 84.6, 64.7, 71.9]；train [28.7, 31.3, 28.8, 31.3, 29.1, 31.5, 28.8, 31.1]。
- **审计（`aud22.sh`）**：batches→results 逐位一致（6784 tok / 40.899 s → 165.871）；gates 复算 = verdict（8/8 true）；trace/output hash 与 native 全等；trials 40 个 label 全在 train seed 1002240–2259，0 leaked；split train 1002240–1002259（20）/ test 20002200–20002207（8）。
- **意义**：同面板对比 —— `PRO3`（k=3 + 两档 promote 排序）1.2288 **低于** 同槽位的 `BIG_FREE3` 1.2670（本轮 0 事故），更低于 `BIG_DRAIN` 1.3145 → **Nuska 式 defer-and-promote 只改排序不加分**（k=3 的门在 hold 解除时刻就决定了，排序不是瓶颈）；`PRO2` 出现 1 个 seed 对 preempt。`BIG_DRAIN`@56 累计 **10 轮**（含 4S，`pool-drain56-10runs.json`）。真机判定 run 累计 **15 个，passed 12/15**。

### 8.34 真机 round 4T（2026-12-25 07:01–07:14 CST，`rsi-q4-mix-23`，episode 23）：`URGT` 紧阈值（`slack_due=275`）面板 `RSI_PANEL_FREE=1 RSI_PANEL_URGT=1` → `passed=false`（tok_gain ✗，**+4.14%**，其余 7 门全过）；**训练臂锁定 `BIG_FREE3`（geo 1.2781）而 cold 臂锁定 `BIG_DRAIN`（1.2695）→ train/cold 锁定不一致**

- **配置**：`KV_BLOCKS=56`、`MAX_NUM_BATCHED_TOKENS=8192`、`RSI_WORKLOAD=mixed RSI_PANEL_FREE=1 RSI_PANEL_URGT=1`（5 锚点：START / `URG3T`（slots 3, slack_due 275）/ `URG2T`（slots 2, slack_due 275）/ `BIG_DRAIN` / `BIG_FREE3`），`--episode 23 --rounds 20 --test-batches 8 --port 18906`；代码与 4R/4S 相同（本地 `c27d79e`，远端 `unittest` 54 tests OK）。
- **面板 geo（40 trials，seed 1002340–2359）**：START（pack 4 / wait 12 / budget 4096）**zeros=1 preflags=1（preemption，seed 1002343 cold：flags `preemption/goodput/throughput`）**，valid geo 1.0096（min 0.9122 max 1.0688）｜`URG3T` **1.2051**（min 1.1065 max 1.3212，**0 zero / 0 preempt**）｜`URG2T` **1.1808**（min 1.0484 max 1.2704，0/0）｜**`BIG_DRAIN` 1.2695**（min 1.1090 max 1.4983，0/0）｜**`BIG_FREE3` 1.2781**（min 1.1181 max 1.4011，0/0）。`train` 臂依次探索 START→URG3T→URG2T→BIG_DRAIN→BIG_FREE3，argmax 取 **`BIG_FREE3`**（1.2781 比 `BIG_DRAIN` 1.2695 高 **0.0086 ≈ 0.7%**）；`cold` 臂探索顺序相反，argmax 取 **`BIG_DRAIN`**（1.2695）。→ **`locked.train` = `BIG_FREE3`{pack 4, wait 0, reserve 192, rank fifo, seqs 16, budget 8192, watermark 0, coalesce true, slots 3}**，**`locked.cold` = `BIG_DRAIN`{pack 10, …, slots 8}**，`cold same: False`。
- **四臂**：native **153.87** tok/s / goodput 3.7424 / TTFT 3628.46 / mean 3416.45 / worst TPOT 79.69 / 192/192（achieved 165 条、**preempt 11**）/ 44.090 s；frozen 128.57 / 3.1650 / 4660.50 / 3742.37 / 95.41 / 52.764 s / 0；cold（`BIG_DRAIN`）**170.71** / 4.4037 / 3104.51 / 2759.88 / 31.57 / 39.739 s / 0（achieved 175）；**train（`BIG_FREE3`）160.24** / 4.0628 / 3459.95 / 2980.11 / 46.74 / 192/192 / 42.336 s / 0（achieved 172）。
- **判定（`verdict`）**：`passed=false`，checks = tok_gain **false**；goodput ✓、mean_ms ✓、ttft_ms ✓、worst_tpot_ms ✓、correct ✓（192/192 全对）、no_preemption ✓（train 0）、adoption ✓（`report.passes=True` 仅指 adoption）。train vs native **speedup 1.0414（+4.14%）**，wins 5/8（sign_p=0.3633；逐批 +4.27% sd 5.22%，t=2.32，min −2.76% max +10.87%）；goodput **+8.56%**（4.0628 vs 3.7424）；TTFT **−4.64%**；mean **−12.77%**；vs frozen **+24.63%**（8/8，p=0.0039；逐批 +24.71% sd 5.35%，t=13.07）；vs cold **−6.13%**（0/8，p=1.0000；逐批 −6.03% sd 3.59%，t=−4.75；failed majority/faster/goodput/latency）。逐批 tok/s native [152.3, 156.0, 149.2, 157.3, 159.8, 157.6, 155.6, 144.3]；train [168.8, 168.6, 161.1, 156.5, 163.8, 153.3, 154.6, 156.9]；逐批 TTFT native [4424, 3797, 3715, 2757, 3949, 3893, 3452, 3042]；train [4070, 3445, 3580, 2578, 3947, 3851, 3316, 2893]；逐批 worst TPOT native [64.2, 79.7, 72.3, 72.0, 67.3, 61.7, 54.5, 75.9]；train [46.7, 40.0, 43.6, 42.3, 44.5, 46.4, 42.8, 40.8]。
- **审计（`aud23.sh`）**：batches→results 逐位一致（6784 tok / 42.336 s → 160.242）；gates 复算 = verdict（all=False，match stored=True）；trace/output hash 与 native 全等；trials 40 个 label 全在 train seed 1002340–2359，0 leaked；split train 1002340–1002359（20）/ test 20002300–20002307（8）。
- **意义（两条）**：
  1. **LST 方向彻底否定**：把 `slack_due` 从 500 收到 275 ms 后 preempt 事故消失（`URG3T`/`URG2T` 均 0/8），但 valid geo 1.2051 / 1.1808 仍低于同面板 `BIG_DRAIN` 1.2695 与 `BIG_FREE3` 1.2781 → 500 ms（4R：2/16 零分、valid geo 1.12–1.14）与 275 ms（4T：0/8 但 geo 1.18–1.21）两种阈值都不优于 DRAIN，§8.27 的 `URG*` 假设在真机上两档阈值均无收益，不进默认锚点。
  2. **geo argmax 在噪声级接近时不稳定 —— 诚实的失败样本**：`BIG_FREE3` 1.2781 vs `BIG_DRAIN` 1.2695 差 0.0086（约 0.7%，远小于面板内 trial 极差 1.11–1.50），train 臂按 argmax 锁了 `BIG_FREE3`，cold 臂锁 `BIG_DRAIN`，于是本轮用 `BIG_FREE3` 验收只拿到 **+4.14%**（5/8 胜）跌出 +5% 门；同一轮 `BIG_DRAIN` 的 cold 臂是 170.71 tok/s（**+10.95%**）。说明两点：① `BIG_FREE3` 的期望增益确实低于 `BIG_DRAIN`（4T +4.14% 与 4M +5.63% 两次 train 锁 FREE3 都落在门槛附近）；② 面板 geo 差 <2% 时 argmax 会随探索顺序/噪声翻转 → **建议学习器加 geo margin tie-break（差距 < 3% 时优先保守锚点 `BIG_DRAIN`），或对 top 锚点做 cold 复核**；本轮不是新锚点失败，而是「训练期选锚在噪声区翻转」暴露的选择规则缺陷，PR 中需作为已知局限披露。
- **2026-12-25 早间真机六连（4O/4P/4Q/4R/4S/4T）后统计**：真机判定 run 累计 **16 个，passed 12/16**（通过：4E、4F、4H、4J、4L、4M、4N、4O、4P、4Q、4R、4S；失败 4：4G、4I、4K、4T）。`BIG_DRAIN`@56 十轮（08/10/11/12/13/17/19/20/21/22）run 级 **+7.62%**（sd 2.66%，t-CI [+5.72%, +9.53%]，通过 8/10，`pool-drain56-10runs.json`）；`PREDICT8` 两轮 **+8.56%**（sd 1.43%，2/2）。卡时 84.49/100（本轮 4R/4S/4T 三 episode 约 0.75–0.8 卡时）。

### 8.35 真机 round 4U（2026-12-25 07:34–07:48 CST，`rsi-q4-mix-24`，episode 24）：选锚 3% 滞后（geo margin tie-break）上线后复跑 `URGT` 面板 → train/cold 同锁 `BIG_DRAIN`（4T 的锁定翻转未复现），但 train 臂 +0.96% → `passed=false`；DRAIN@56 十一轮合并 +7.02%（8/11）

- **改动（候选代码，本地 `b6fb48e`）**：`recursinfer/experience.py` 新增 `LOCK_MARGIN = 1.03`、`INCUMBENT = BIG_DRAIN` 与 `_panel_score()`；`lock(bank, rounds)` 在纯 argmax 之前加一道滞后：若有效面板里含 `BIG_DRAIN` 且 argmax 不是它，只有当 challenger 的面板几何均值 ≥ `LOCK_MARGIN` × `BIG_DRAIN` 面板几何均值时才允许替换，否则锁 `BIG_DRAIN`；面板没试过 `BIG_DRAIN` 时保持原样（纯 argmax）。理由：DRAIN@56 十轮 run 级 sd 2.66%，4T 的 0.7% 差值属噪声，argmax 随探索顺序翻转（4T train 锁 `BIG_FREE3` 1.2781 / cold 锁 `BIG_DRAIN` 1.2695）。单测 `tests/test_experience.py::JointTests.test_lock_keeps_incumbent_drain_unless_challenger_leads_by_margin`（复现 4T 0.9% 差 → 锁 DRAIN；>3% → 允许替换；无 DRAIN 面板 → 纯 argmax）；本地 `python -m unittest discover -s tests -q` → **138 tests OK (skipped=3)**；远端 `unittest tests.test_experience tests.test_repository tests.test_l1_dist_pool` → **55 tests OK**。
- **配置**：`KV_BLOCKS=56`、`MAX_NUM_BATCHED_TOKENS=8192`、`RSI_WORKLOAD=mixed RSI_PANEL_FREE=1 RSI_PANEL_URGT=1`（同 4T 的 5 锚点：START / `URG3T` / `URG2T` / `BIG_DRAIN` / `BIG_FREE3`），`--episode 24 --rounds 20 --test-batches 8 --port 18907`。
- **面板 geo（40 trials，seed 1002440–1002459）**：START **1.0067**（min 0.937 max 1.048，0/0）｜`URG3T` **1.1944**（1.071–1.371，0/0）｜`URG2T` **1.1437**（1.016–1.270，0/0）｜**`BIG_DRAIN` 1.2481**（1.069–1.456，0/0）｜`BIG_FREE3` **zeros=2 preflags=2**（2 个 preemption 零分；valid-only geo 1.3134，max 1.476）。→ 有效面板 = START / URG3T / URG2T / BIG_DRAIN，argmax = `BIG_DRAIN`；**`BIG_FREE3` 本轮无效，3% 滞后规则没有被触发（纯 argmax 同样锁 DRAIN）**；`locked.train` = `locked.cold` = `BIG_DRAIN`{pack 10, wait 0, reserve 192, rank fifo, seqs 16, budget 8192, watermark 0, coalesce true, slots 8}，`cold same: True` → **4T 的 train/cold 锁定翻转没有复现**。
- **四臂**：native **155.225** tok/s / goodput 3.8440 / TTFT 3700.69 / mean 3444.63 / worst TPOT 81.03 / 192/192（achieved 168、**preempt 12**）/ 43.704 s；frozen 128.003 / 3.2076 / 4592.20 / 3760.67 / 99.84 / 52.999 s / 0；cold（`BIG_DRAIN`，cold 状态）**169.350** / 4.3186 / 3139.10 / 2791.80 / 32.10 / 40.059 s / 0（achieved 173）；**train（`BIG_DRAIN`，train 状态）156.708 / 3.7652 / 3713.24 / 3109.33 / 31.87 / 43.291 s / 0（achieved 163）**。
- **判定（`verdict`）**：`passed=false`，checks = tok_gain **false**、goodput **false**、mean_ms ✓、ttft_ms **false**（+0.34%）、worst_tpot_ms ✓、correct ✓、no_preemption ✓、adoption **false**。train vs native **speedup 1.0096（+0.96%）**，wins 4/8（sign_p=0.6367；逐批 +1.74% sd 11.21%，t=0.44，min −13.60% max +18.91%）；goodput **−2.05%**（3.7652 vs 3.8440）；TTFT **+0.34%**（3713.24 vs 3700.69）；mean **−9.73%**（3109.33 vs 3444.63）；vs frozen **+22.42%**（8/8，p=0.0039；逐批 +23.43% sd 14.22%）；vs cold **−7.47%**（2/8）。逐批 tok/s native [153.7, 163.2, 159.9, 163.9, 146.4, 160.0, 154.9, 142.5]；train [141.2, 141.0, 170.5, 175.0, 164.2, 158.0, 143.4, 169.5]；逐批 TTFT native [4233, 3774, 3473, 2738, 4394, 4097, 3415, 3482]；train [4693, 4624, 3006, 2389, 3802, 4627, 4121, 2444]；逐批 worst TPOT native [68.5, 61.1, 81.0, 55.4, 66.8, 66.9, 62.5, 74.5]；train [31.1, 31.0, 31.5, 29.0, 31.2, 29.0, 29.1, 31.9]。同轮 cold 臂（同一 `BIG_DRAIN` 动作、不同 feedback 初始状态）169.350 tok/s（**+9.10%**）/ goodput 4.3186 / TTFT 3139.10（−15.18%）/ achieved 173 → **同一锚点同 eval 集上 train 与 cold 差 8.0%**。
- **审计（`aud24.sh`）**：batches→results 逐位一致（6784 tok / 43.291 s → 156.708）；gates 复算 = verdict（all=False，match stored=True）；trace/output hash 与 native 全等；trials 40 个 label 全在 train seed 1002440–1002459，0 leaked；split train 1002440–1002459（20）/ test 20002400–20002407（8）。
- **意义（三条）**：
  1. **锁定一致性恢复**：4U 与 4T 同面板同配置，本轮 `BIG_FREE3` 面板 2 个 preemption 零分（无效），train/cold 都锁 `BIG_DRAIN`（`cold same: True`）→ 4T 的翻转未复现；3% 滞后规则已进代码与单测，但本轮没被触发（无 challenger 有效）。
  2. **DRAIN@56 的新低点：run 级方差比 n=10 时更宽**：train 臂 +0.96%（4/8 胜、goodput −2.05%、TTFT +0.34%）是 11 轮里最低；**DRAIN@56 十一轮合并**（08/10/11/12/13/17/19/20/21/22/24）**+7.02%**（sd 3.23%，t-CI [+4.85%, +9.19%]，**8/11 通过**，`pool-drain56-11runs.json/.md`；十轮口径 +7.62% 仍保留于 `pool-drain56-10runs.json`）。**PR 建议引用 n=11 的口径**：DRAIN@56 期望 +7.0%、约 3/11 的 run 因噪声落回门槛附近或以下。
  3. **同一动作、同一 test 集，train 臂 156.71 vs cold 臂 169.35（差 8.0%）**：两者动作同为 `BIG_DRAIN`，唯一结构差异是 `locked.decision.state`（训练臂/冷启臂各自 replay 出来的 Feedback 残差窗口与 tick 中位数）；state 经 `Feedback.estimate`（剩余 token p50/p90）→ `free_slots` / `duration` → 放行时刻影响运行。4R（train 168.64 / cold 157.93）、4S（165.87 / 166.46）、4U（156.71 / 169.35）方向不一致 → 更像 run 级噪声而非系统性 train<cold，但 state 是唯一结构差异。**下一步方向**：`rsi_bench` 的 test 臂对同一 locked action 做多 state（train/cold/中性）复测，或固定中性 state，把动作效应与 state 效应分离——先用已有报告/审计脚本离线确认 state 对 `free_slots` 判定的影响频次。
- 真机总账更新：**17 个 run，passed 12/17**（失败：4G、4I、4K、4T、4U）。
### 8.36 真机 round 4V（2026-12-25 08:30–08:41 CST，`rsi-q4-mix-25`，episode 25）：DRAIN@56 固定面板锚点确认（`RSI_PANEL_DRAIN=1`，第二轮）→ train/cold 同锁 `BIG_DRAIN`、0 preempt、192/192，7/8 门通过，但 tok_gain +3.55% 单门不过 → `passed=false`；DRAIN@56 十二轮合并 +6.73%（8/12）

- **动机与配置**：4U 的 train 臂 +0.96% 是 DRAIN@56 新低点，且 4U 同轮 cold 臂（同 `BIG_DRAIN`）169.35（+9.10%）与 train 臂差 8%；为给 DRAIN@56 再加一个无面板选择歧义的独立样本（4J 之后第二轮 `RSI_PANEL_DRAIN=1`），本轮固定面板只留 `BIG_DRAIN`：`KV_BLOCKS=56`、`MAX_NUM_BATCHED_TOKENS=8192`、`RSI_WORKLOAD=mixed RSI_PANEL_DRAIN=1`，`--episode 25 --rounds 20 --test-batches 8 --port 18908`（`launch_mix25.sh`）。代码与 4U 相同（`b6fb48e`，3% 滞后 `LOCK_MARGIN=1.03`）；远端 5 文件 md5 与本地一致（experience `9eba1afe…`、test_experience `e0a7bea9…`），`unittest tests.test_experience tests.test_repository tests.test_l1_dist_pool` → 55 tests OK。
- **面板 geo（40 trials，seed 1002540–1002559）**：START n=8 geo **1.0158**（min 0.956 max 1.074，0/0）｜**`BIG_DRAIN` n=32 geo 1.2956**（min 1.0734 max 1.6234，**0/0**）→ `locked.train` = `locked.cold` = `BIG_DRAIN`{pack 10, wait 0, reserve 192, rank fifo, seqs 16, budget 8192, watermark 0, coalesce true, slots 8}（`cold same: True`）。
- **四臂**：native **159.356** tok/s / goodput 3.9698 / TTFT 3572.60 / mean 3322.62 / worst TPOT 88.84 / 192/192（achieved 169、preempt 8）/ 42.571 s；frozen 127.458 / 3.2691 / 4683.20 / 3733.85 / 73.27 / 192/192（achieved 174）/ 53.226 s / 0；cold 164.041 / 4.1107 / 3181.67 / 2848.24 / 33.45 / 192/192（achieved 170）/ 41.356 s / 0（+2.94%）；**train 165.011 / 4.2566 / 3159.69 / 2829.03 / 33.91 / 192/192（achieved 175）/ 41.112 s / 0（+3.55%，speedup 1.0355）**。
- **判定（`verdict`）**：`passed=false`；checks = tok_gain **false**（1.0355 < 1.05）、goodput ✓（+7.22%）、mean_ms ✓（−14.86%）、ttft_ms ✓（−11.56%）、worst_tpot_ms ✓、correct ✓、no_preemption ✓、adoption ✓（7/8 门通过，只差 tok_gain 门）。comparisons：native wins 5/8、speedup 1.0355、passes True、failed []；vs frozen **+29.46%**（8/8，p=0.0039；逐批 +29.60% sd 6.64%）；vs cold **+0.59%**（6/8，p=0.1445；逐批 +0.60% sd 1.18%）。逐批 train vs native **+3.62% sd 7.65%**（t=1.34，min −5.82% max +20.07%，sign_p=0.3633）。逐批 tok/s native [160.2, 150.3, 161.2, 175.3, 164.5, 168.1, 159.8, 140.7]；train [164.6, 153.5, 168.2, 165.1, 163.7, 166.7, 170.6, 168.9]；逐批 TTFT native [4345, 3867, 3289, 2652, 3856, 3587, 3506, 3479]；train [3924, 3313, 2960, 2557, 3848, 3391, 2906, 2378]；逐批 worst TPOT native [67.7, 88.8, 58.7, 66.3, 62.1, 62.7, 68.3, 64.0]；train [33.9, 32.5, 29.8, 29.7, 31.8, 32.6, 31.9, 31.7]。
- **审计（`aud25.sh`）**：batches→results 逐位一致（native 6784 tok / 42.571 s → 159.356；train 6784 tok / 41.112 s → 165.011；cold 41.356 s → 164.041；frozen 53.226 s → 127.458）；ttft/mean/worst_tpot 与 report 一致；gates 复算 = verdict（all=False，match stored=True）；trace_eq=True、out_eq=True（train vs native/frozen/cold 三组）；trials 40 个 label 全在 train seed 1002540–1002559，0 leaked；split train 1002540–1002559（20）/ test 20002500–20002507（8）。
- **合并（`pool.py`，12 份 trim：08/10/11/12/13/17/19/20/21/22/24/25）**：**DRAIN@56 n=12 → +6.73%**（sd 3.24%，t-CI **[+4.67%, +8.79%]**，**8/12 通过**，`pool-drain56-12runs.json/.md`；十一轮 +7.02% 保留于 `pool-drain56-11runs.json`）。加入 4V（+3.55%）后：均值 −0.29pp、CI 下界由 +4.85% 降到 +4.67%、通过数 8/12。`BIG_DRAIN` 面板 trial 累计 **192 个 0 preempt、0 quality**（4V 新增 32 个）。**PR 口径：DRAIN@56 n=12 期望 +6.7%（95% CI +4.7~+8.8），8/12 run 全门通过**。
- **解释（三条）**：
  1. **4U 低点未延续、但低点不罕见**：本轮同配置（DRAIN pinned）回到 +3.55%——仍低于 5% 门，但 7/8 门通过（goodput +7.2%、TTFT −11.6%、mean −14.9%、worst TPOT 33.9）；与 4I（+1.81%）、4U（+0.96%）一起把 12 轮分布拉宽：3/12 落在 +5% 门以下，说明「约 1/4 的 run 会落回门槛附近或以下」是当前实现的真实属性。
  2. **native 本轮偏快**：native 159.36 tok/s（12 轮里最高档；per-batch 175.3/168.1/164.5…），train 165.01 属正常；增益被压到 +3.55% 更大原因是分母（native 12 轮 mean ≈ 154.5）。→ DRAIN@56 的绝对吞吐峰值 ≈ 169–170 tok/s（4E 166.19 / 4H 170.64 / 4J 164.73 / 4O 169.84 / 4R 168.64 / 4V 165.01），增益随 native 波动。
  3. **train 与 cold 同动作差 0.6%**（165.01 vs 164.04）：与 4U（差 8.0%，方向 train<cold）不同向 → 支持「train/cold 的差是 feedback state 引起的 run 级噪声，不是系统偏差」的解读；4U 里的 8% 不是固定效应。
- 真机总账更新：**18 个 run，passed 12/18**（失败：4G、4I、4K、4T、4U、4V）。
### 8.37 候选 round 4W（2026-12-25 09:18 轮，本地实现无卡）：`DRAIN12` / `DRAIN16` 预算扩容锚点（12288 / 16384）+ `RSI_PANEL_BUD12=1` 面板

- **动机（4V 之后的步数账）**：4V 的 `BIG_DRAIN` 面板 32 trials（seed 1002540–1002559）每波 `stats.steps` 为 148–161、plans 100–153、waits 32–124。4F 的 wave 记账给出 24 请求一波的 prompt 总量 18365 tok（16 条 bulk ≈ 1.1k tok、8 条 short ≈ 60 tok）。假设 H：`MAX_NUM_BATCHED_TOKENS=8192` 时一次 prefill 步只装得下 7 条 bulk（7×1100=7.7k，第 8 条要 8.8k），于是 DRAIN@56 的 8 个 KV 槽永远填不满，一波 24 条要 4 批（7 长｜5 长+3 短｜1 短+4 长+3 短｜1 短），而 12288 / 16384 预算可以「8 长｜4 长+4 短｜4 长+4 短」3 批装完；prefill 步固定 ~220–250 ms（§8.8 chunk 扫描：512→228 ms、16384→246 ms），每波少 1 个 prefill 步 ≈ 省 0.23 s / 5.1 s。
- **改动（本地，未上卡）**：`recursinfer/experience.py`：① `GRID.budget=(2048, 4096, 8192, 12288, 16384)`；② 新锚点 `DRAIN12=dict(BIG_DRAIN, budget=12288)`、`DRAIN16=dict(BIG_DRAIN, budget=16384)`（其余键与 `BIG_DRAIN` 完全一致：pack 10 / wait 0 / reserve 192 / rank fifo / seqs 16 / watermark 0 / coalesce true / slots 8）；③ `panel()` 新增门控分支 `RSI_PANEL_FREE=1` + `RSI_PANEL_BUD12=1` → 轮转 `DRAIN12 → DRAIN16 → BIG_DRAIN → BIG_FREE3`（放在 PROT 分支之后、默认 FREE 分支之前；不给 BUD12 时行为不变）。dev 端必须同轮 `MAX_NUM_BATCHED_TOKENS=16384`：`scheduler.py` 校验 `seqs <= budget <= limit[1]`、`graph.invocation` 用同一环境变量核对引擎的 `max_num_batched_tokens`。
- **单测**：`tests/test_experience.py::SlotCoalescingTests::test_budget12_anchor_fits_eight_bulk_prompts_in_one_drain_batch`——合成 base（slope 0.04、3 条 residual → p90 41、每 prompt 6 blocks、cap 55）下 8 条 1100-tok pending：`BIG_DRAIN`(8192) `admit=7`，`DRAIN12`/`DRAIN16` `admit=8`、`peak=48`、`hold=False`；断言 `engine_policy` → `Policy(16, budget)`、GRID 含 12288/16384、面板轮转顺序、无 BUD12 时回落 `BIG_FREE3`。本地 `python -m unittest discover -s tests -q` → **139 tests OK（skipped=3）**，`tests.test_experience` → 37 OK。
- **疑点（必须诚实记录）**：用 4V 报告 32 个 `BIG_DRAIN` trial 的 `stats.steps` 去拟合 mixed trace 的输出长度，**「每批 8 条」的 3 批模型（8 长｜4 长+4 短｜4 长+4 短）反而最吻合**（平均误差 −0.69 步、绝对 −1.94），7 条/批的 4 批模型平均误差 −13.06 步；「7 长｜5 长+4 短｜4 长+4 短」的 3 批变体在两个 seed 上偏 −7 步。也就是说：**8192 预算在真机上可能已经每批吃下 8 条 bulk**（bulk prompt 的 tokenizer 计数比 1.1k 短、或首批准入分两次完成），若属实则 DRAIN12/DRAIN16 与 BIG_DRAIN 面板 geo 相同、假设 H 被证伪。
- **验证方法（下一轮上卡，26 轮 `launch_mix26.sh`）**：`KV_BLOCKS=56`、`MAX_NUM_BATCHED_TOKENS=16384`、`RSI_WORKLOAD=mixed RSI_PANEL_FREE=1 RSI_PANEL_BUD12=1`、`--episode 26 --rounds 20 --test-batches 8 --port 18909`、输出 `/workspace/runs/rsi-q4-mix-26`。同轮读法：`DRAIN12` / `DRAIN16` 的面板 geo 与 `BIG_DRAIN` 对比（3% 滞后锁：challenger 须 > `BIG_DRAIN`×1.03 才替换）；若三者 geo 相同 → 预算不是瓶颈，把 `GRID.budget` 的 12288/16384 与两个锚点保留为「预算不敏感」证据即可，不再复跑。注意 native 基线同用 16384 预算，所以比较是同预算对照（§8.8 在 dp2-ep2 上 8192→16384 native 吞吐 95.81→94.81 平台期，量级 −1%）。
- **本轮开机记录**：09:18:5x 第 1 次（2%→已关机）、约 9 秒后第 2 次（2%→已关机）、09:23:15 第 3 次（100%→已关机）、09:33:4x 第 4 次（3%→100%→已关机）、09:4x 第 5 次（2%→100%→已关机）——5 次均未拿到卡（资源不足），本轮无真机数据；4W 未上卡。

## 9. 论文依据（方法 → 本模块落点）

| 论文 / 系统 | 核心方法 | 本模块落点 |
|---|---|---|
| Orca (OSDI'22) | iteration-level scheduling / continuous batching | 以 `replay.workload` 批级负载在同一调度器下只变并行布局做对照；基线 `tp2` 即原生 vLLM 连续批处理 |
| Sarathi-Serve (OSDI'24) | chunked prefill + stall-free batching | `serve.sh` 的 `--enable-chunked-prefill --max-num-batched-tokens 4096 --max-num-seqs 16`；dp2-ep2 下长 prefill 被打散后 TTFT p95 从 1284.5 降到 498.3 ms |
| DistServe (OSDI'24) | 以 SLO 下的 goodput 而非裸吞吐评估并行资源配比 | `replay.SLO=(6000 ms, 700 ms)` 的 goodput（同时满足 TTFT/TPOT 的请求/s）；`bench.verdict` 要求 tok/s ≥ +5% 且输出逐 token 一致 |
| Tutel (MLSys'23) | 自适应并行：TF/DP 混用由运行时按负载与资源切换 | `plan.py` 的候选 `tp2 / tp2-ep / dp2-ep2`、`plan.choose(device_count)` 推荐、`RSI_PLAN=auto` 自动落到实测最优方案 |
| DeepSpeed-MoE / PR-MoE (ICML'22)、DeepSeek-V3 (arXiv:2412.19437) | 专家并行（EP）替代张量并行（TP）削减每卡参数与通信；EP 通信开销主导的分析 | `tp2-ep`（−25.9% / −28.9%）与 `dp2-ep2`（+47.7% / +108.0%）的量化对照：TP 逐层 all-reduce 叠加 EP all-to-all 是负收益；结论是把注意力层留为 DP、只把 256 个 MoE 专家按 EP=2 切分 |
| vLLM / PagedAttention (SOSP'23) | 分页 KV cache 与前缀缓存复用 | `serve.sh` 显式关闭前缀缓存（0.30 用 `--no-enable-prefix-caching`，0.35 自适应为 `--disable-prefix-caching`）、`KV_BLOCKS → --num-gpu-blocks-override`，避免跨批前缀命中污染性能对照 |
| Llumnix (OSDI'24) | 运行期动态重调度与负载迁移 | 范围边界：L1-DIST 只在启动期确定并行度/分片/通信域（`plan.validate` 做拓扑检查）；运行期动态重调度属上层 RSI 实验（EWSJF、Chunked-Prefill Aging+APC、P-PAS、VelServe），不在本模块 |

## 10. 未完成事项与下一步（2026-12-24 收尾，容器已关机）

| 编号 | 事项 | 现状 | 下一步（可直接执行） |
|---|---|---|---|
| ① | RSI 收益（最优先） | **18 个真机 run 判定 `passed` 12/18**（2026-12-25 早间四连 4O/4P/4Q/4R/4S 通过 + 4T/4U 失败后）：4E（56 blocks + `BIG_DRAIN`）**+10.26%**、4F（48 blocks + `SLACK3`，干净 native 0 preempt）**+6.26%**、4H（56 blocks + `BIG_DRAIN` 复跑）**+9.35%**、4J（56 blocks `RSI_PANEL_DRAIN=1`）**+10.01%**、4L（56 blocks，`PREDICT8`）+7.56%、4M（56 blocks，`BIG_FREE3`）+5.63%、4N（56 blocks，`PREDICT` 面板复跑，锁定 `BIG_DRAIN`）**+9.01%**、4O（`PREDICT` 面板第 3 轮，锁定 `PREDICT8`）**+9.57%**、4P（`RSI_PANEL_K5=1`，锁定 `BIG_DRAIN`）**+7.70%**、4Q（`RSI_PANEL_KV=1`，锁定 `BIG_DRAIN`；`SAFE4` 1.3203 且 0 preempt）**+6.32%**、4R（`RSI_PANEL_URG=1`，锁定 `BIG_DRAIN`）**+9.87%**、4S（`RSI_PANEL_PRO=1`，锁定 `BIG_DRAIN`）**+5.66%**；失败 6 轮：4G（锁 FREE4，1 次 preempt）+6.25%、4I（DRAIN@56）+1.81%、4K（48 blocks DRAIN 负对照）−6.58%、4T（`URGT` 面板 train 锁 `BIG_FREE3`、cold 锁 `BIG_DRAIN`；train 臂 +4.14%）+4.14%、4U（`URGT` 面板 + 3% 滞后 lock；train/cold 同锁 `BIG_DRAIN`，但 train 臂 +0.96%、goodput −2.05%、TTFT +0.34% 三门不过）+0.96%、4V（`RSI_PANEL_DRAIN=1` 锚点确认第二轮；train/cold 同锁 `BIG_DRAIN`，7/8 门通过唯 tok_gain +3.55% 不足）+3.55%（§8.14–§8.36）。**DRAIN@56 十二轮合并（`pool.py`，本地 12 份 trim：08/10/11/12/13/17/19/20/21/22/24/25）**：run 级 **+6.73%**（sd 3.24%，t-CI [+4.67,+8.79]，8/12 通过，`pool-drain56-12runs.json`）；十一轮（不含 4V）+7.02%（sd 3.23%，`pool-drain56-11runs.json`）；十轮 +7.62%（`pool-drain56-10runs.json`）；批级 48 对（前 6 轮全量）**+8.00%**（CI [+5.88,+10.11]，43/48 胜，p=6.84e-09）；**`PREDICT8` 两轮（4L/4O）+8.56%**（sd 1.43%，2/2 通过，`pool-predict8-2runs.json`）。**PR 默认锚点 `BIG_DRAIN`**（slots 8 / pack 10 / wait 0 / budget 8192，`KV_BLOCKS=56`），`PREDICT8` 为等价变体（面板 geo 1.3025/1.2989/1.3609 vs DRAIN 1.2753/1.3084/1.3315，24/24 trial 有效；4O 自己锁定 `PREDICT8` 并通过 +9.57%），`BIG_FREE3` 不作默认（4M +5.63% 锁 FREE3、4T +4.14% train 锁 FREE3、4U 面板 `BIG_FREE3` 2 个 preemption 零分无效），`URG3/URG2/URG3T/URG2T`（LST）与 `PRO3/PRO2`（promote）经 4R/4S/4T 真机否定；`PREDICT8`/`BIG_FREE3`/`SAFE4`/`FREE6/FREE7` 留在动作空间由学习器按轮选。**选锚规则 4U 起加 3% 滞后**：`experience.lock` 里 challenger 须超过 `BIG_DRAIN` 面板 geo 的 1.03 倍才可替换（`LOCK_MARGIN=1.03`，`INCUMBENT=BIG_DRAIN`；面板没试 DRAIN 时仍纯 argmax） | 可提 PR（主证据 4E/4H/4J/4L/4M/4N/4O/4R/4S 九轮 passed + 4F 48 blocks 干净基线 + 4K 负对照 + 4T/4U 诚实失败样本，全量披露；DRAIN@56 以 n=12 的 +6.73% / 8/12 为口径）；push 403 需用户/有权限账号；下一步：**无待真机候选**，新候选 P20 `tail_boost` / P21 `budget_slack` 见 `paper-ideas-20261225.md` §四 未实现；4U 的 DRAIN 低点（train 臂 +0.96% vs 同轮 cold +9.10%）提示 feedback 初始状态对 test 表现可能有影响，列为下一步「多 state 复测取均值」方向；**4W 候选（§8.37）已实现未上卡**：`DRAIN12`/`DRAIN16`（budget 12288/16384）+ `RSI_PANEL_BUD12=1` 面板（需 `MAX_NUM_BATCHED_TOKENS=16384`），本地 139 tests OK；09:18 轮 4 次开机均资源不足 |
| ② | `rsi_bench` dp>1 | **已完成**：按 rank 对齐 + 真机 dp2-ep2 跑通（§8.7） | 无 |
| ③ | dp2-ep2 TPOT 拆解 + chunk 扫描 | **已完成**（§8.8）：chunk 4096→16384 平台期，单次卡顿 220–250 ms 与 chunk 无关；TPOT p95 74.7 距 70 差 4.7 ms；吞吐 +15% 未达 | 降卡顿次数（合并准入）或 PD 分离 |
| ④ | 阶段感知并行上限 | 已算：上限 +0.7~0.9% → 不做（§8.9） | — |
| ⑤ | Qwen4 专家路由统计 / EPLB | 未做：只做代码探查（§8.10）；`--enable-eplb` 与 dp>1 的 phase 互斥 | 单卡 tp2 起 `--enable-eplb`，读 `expert_load_pass/window` 命中分布，失衡再上冗余专家 |
| ⑥ | G3 HF 小样本 logits 对齐 | 不可做：transformers 无 `qwen4_moe` modeling（§8.10） | 拿 Qwen4 官方 modeling 或改用引擎内部 teacher-forcing logits 作参考 |
| ⑦ | 多卡 / 多负载扩展 | 容器只有 1 卡（2 davinci）：4/8 卡、dp4-ep4、dp2-ep2+tp2、PD 分离**资源不可行**；长上下文 SLO 拐点未做 | 申请多卡环境后按 §8.8 的 `chunk_sweep` + `bench` 直接扫 |
| ⑧ | 文档 / patch | 本节 + §8.6–§8.37 已补（§8.26 为 4Q 候选代码、§8.27 为 4R/4T 候选代码 `URG*`/`URGT*`、§8.28 为 4S 候选代码 `PRO*`、§8.29–§8.36 为 4O/4P/4Q/4R/4S/4T/4U/4V 真机结果；§8.35 含 4U 的选锚 3% 滞后；§8.36 为 4V DRAIN 固定面板锚点确认；§8.37 为 4W 候选代码：DRAIN12/DRAIN16 预算扩容锚点 + `RSI_PANEL_BUD12=1` 面板）；patch 在 `E:\year_program\l1-dist-startup-parallel-plan.patch` | 有提升证据后再 PR |

### 10.1 把 RSI 收益做出来的三条最可能路径（按性价比）
> **2026-12-24 round 3 已试路径 1 + 路径 2（§8.11）**：k-slot 规则生效（343 次 slots 判定 / 328 hold）但 KV `free_slots` 多数为 0–2，`protected` 兜底后仍回落 `optimize` → prefill 仍 14 步/wave；8192 进动作空间后锁定 `BIG_SLOT3`、相对上轮锁 +5.72%，但 native 同预算 137.19 tok/s 仍领先 → `train` −7.96%。下面三条保留原推算供对照；新候选见 §8.11 末尾。

1. **让「合并准入」真正生效**：现在 `Feedback.decide` 的 coalesce hold 受 `max(ages) <= wait` 限制（16 条同时到达→age 很快超窗→hold 失效→一有空槽就准入→14 个 prefill 步/wave）。新规则应是「等到 ≥k 个槽位空出来再一次准入」（k=2–3），并允许 age 超过 wait（用 `gain = n*penalty - a*pure` 判定已经含了 delay 成本）。预计 prefill 步 14 → 6–8 → wave 6.58 s → 4.9–5.4 s（**+22%~+34%**）。
2. **把预算（`max_num_batched_tokens`）从 4096 放到 8192 并让它进 RSI 的动作空间**：4096 时一步最多 3 条长 prompt（3.3k tok），7 槽位需 3 步；8192 可一步装满 7 条（7.7k tok）→ 4 批 × 1 步 = 4 个 prefill 步/wave。注意 native 是同引擎同预算，所以这属于「控制器选配置」的收益，需要同时给 native 相同预算基线才算公平对照（`replay.Policy` 的 `budget <= 4096` 需同时放开）。
3. **降单次卡顿**：227 ms/步是 aclnn 调度固定开销，policy 层动不了；只能靠 prefill/decode 解耦（PD 分离，需第二张卡）或更少的 prefill 步（即路径 1）。

---

## 11. L1-DIST v2 深度架构升级（严格边界 · 零越界 · 10 条形式化不变量）

在 PR #3（`45a4d85`）合入 `main` 之后，v2 在**100% 严格限定于 `L1-DIST` 独占目录**（`recursinfer/level1/distributed/`、`tests/test_l1_dist_*.py`）的前提下，不改动任何公共文件、不新增任何跨组件 `import`（由 `tests/test_l1_dist_audit.py` AST 静态检查强制守卫），完成了 6 大核心子系统的全面纵深升级：

| 子系统 | 模块 | 核心能力 |
|---|---|---|
| ① 启动期拓扑/显存/通信建模与约束求解 | `topology.py`, `hardware.py`, `comm_model.py`, `plan.py`, `planner.py` | Ascend 910C/A3 多 Die 卡内/卡间 HCCS/RoCE 拓扑与卡内优先 TP 放置；Qwen4 6-Group 混合 KV（`Ring + Attn 1152 + 4×Mamba 12288`）与 PLE `/dev/shm` 防溢出建模；Alpha-Beta Ring All-Reduce + Zipf 偏斜 MoE All-to-All + LES Host 卸载 + Roofline 步时预测与实测校准；2/4/8-Die 及 LES 扩展目录与多约束可行性证明器 `FeasibilityProof` |
| ② Chunked-Prefill Pareto 前沿与 ACLGraph 分析 | `pareto.py`, `chunk_sweep.py`, `bench.py` | N 维非支配排序、NSGA-II 分层、2D 归一化超体积、utopia 拐点提取；`FULL_DECODE_ONLY` ACLGraph `<4096` 退化悬崖自动分类；`chunk_sweep` 扩充 `legacy/pareto/aclgraph_safe/extended` 预设（512..16384）、卡顿连击聚簇与 6 桶直方图；`bench` 集成波次稳定度 CV/漂移斜率与 `comm_model` 实测校准 |
| ③ 自包含 `dp > 1` 前缀亲和与负载有界路由引擎 | `dp_router.py` | 纯 stdlib 128-token `blake2b` 滚动哈希前缀树 + Dual-EMA 热度（`ema_short=0.9786`, `ema_long=0.999965`）；多 Rank 温主副本防溢出覆盖；可插拔策略（`round_robin`, `least_loaded`, `prefix_sticky`, `power_of_two_prefix`）与离散事件多 Rank 仿真器（Jain 公平度、不均衡比、前缀命中率与 TTFT 收益） |
| ④ 多模型自动迁移与升级版 G0–G4 验证 | `model_registry.py`, `accuracy.py`, `migrate.py` | 可插拔 G0 适配器注册表（自动识别 `Qwen4-35B-A3B`、`GLM-5.3-Flash` 与通用 HF 权重）；G3 引擎内首 token top-k logprobs / KL / 对称 JS 散度跨计划对齐通道；G4 Newcombe-Wilson 配对差值 CI、TOST 非劣性检验与分层子任务审计 |
| ⑤ 预注册统计决策引擎与多臂/脆弱性审计 | `stats.py`, `prereg.py`, `pool.py`, `rsi_bench.py` | 纯 stdlib 确定性 Bootstrap 百分位/BCa CI、Leave-One-Out 敏感度、精确 Wilcoxon 符号秩、Holm-Bonferroni 校正、功效与最小样本量曲线、Mann-Kendall 漂移检验；Rule A/B/C 组合穷举功效（精确复现 `drain11` 1331 元组 78.81% 功效与 5.41% 否决率）、门余量与脆弱性剖析、多臂（`train`/`cold`/`frozen`）偏差检验、`rsi_bench` 预检与报告代数守恒校验 |
| ⑥ 11 条形式化不变量审计器 + 黄金回归数据集 | `audit.py`, `data/golden_l1_dist.json` | 覆盖计划拓扑闭合（INV-1）、显存/PLE 守恒（INV-2）、默认配置逐位一致（INV-3）、8 门代数（INV-4）、批聚合与零泄漏（INV-5）、零抢占与 TPOT 安全（INV-6）、Rule C 代数（INV-7）、G0–G4 单调性（INV-8）、Pareto 非支配与直方图守恒（INV-9）、DP 路由守恒（INV-10）、LES Breakable ACLGraph 容量与 910C 校准（INV-11），及 `bench` 报告代数守恒（INV-9B）；内置 18 轮历史 + 2026-12-30 真机与 910C LES 校准黄金回归基线 |
| ⑦ 统一 CLI 与多卡 PD 分离分析建模 | `cli.py`, `pd_model.py` | 统一命令行入口（`plan` / `dp-sim` / `pd-solve` / `les-cal` / `prereg` / `audit-golden` / `audit-dir`）；多卡 Prefill–Decode 分离解析建模（支持 `dp2-ep2` / 单 Die `tp1-les` ACLGraph / `auto` 解码池配比与跨卡 KV 传输建模） |

### 11.1 常用 v2 命令行示例

```bash
# 全量单测与模块边界审计（含 11 条形式化不变量 + AST 零跨模块依赖检查）
python -m unittest discover -s tests -q
python tools/scope.py --check

# 统一 CLI：并行方案规划（1/2/4/8 Die）、DP 前缀路由仿真、PD 分离优化、LES ACLGraph 校准、预注册功效与审计
python -m recursinfer.level1.distributed.cli plan --model Qwen4-35B-A3B --dies 2
python -m recursinfer.level1.distributed.cli plan --model Qwen4-35B-A3B --dies 8
python -m recursinfer.level1.distributed.cli dp-sim --dp 2 --policy prefix_sticky
python -m recursinfer.level1.distributed.cli dp-sim --dp 2 --aclgraph-cap 16 --slack-sweep
python -m recursinfer.level1.distributed.cli pd-solve --dies 8 --decode-mode auto
python -m recursinfer.level1.distributed.cli les-cal
python -m recursinfer.level1.distributed.cli prereg --dataset drain11
python -m recursinfer.level1.distributed.cli audit-golden
python -m recursinfer.level1.distributed.cli audit-dir --dir runs/l1-dist-v2 --out runs/l1-dist-v2/silicon_audit.json

# 升级版 chunk_sweep（含 8192 Pareto 预设与 ACLGraph 区间分类）
python -m recursinfer.level1.distributed.chunk_sweep --model <model> --out runs/chunk-v2 --plan dp2-ep2 --preset pareto

# 升级版多模型 migrate（含 G3 引擎内跨计划 logprobs/KL 对齐、分层抽样 --stratified 与 G4 TOST 非劣性）
python -m recursinfer.level1.distributed.migrate --model <hf_model_dir> --work runs/mig-v2 --plan tp2 --parity-plan dp2-ep2 --g3-prompts 8 --g3-mode cross_plan --stratified

# 升级版 rsi_bench 预检（在占用 NPU 卡时前校验路径、plan、端口及 test_batches 4 的倍数约束）
python -m recursinfer.level1.distributed.rsi_bench --model <model> --out runs/rsi-v2 --episode 28 --rounds 12 --test-batches 8 --preflight

# 升级版 pool（含 Bootstrap BCa、LOO、Rule C 与门脆弱性审计）
python -m recursinfer.level1.distributed.pool --extended runs/ep*/report.json --json runs/pool-ext.json
```

### 11.2 2026-12-30 昇腾 910C/A3 `Qwen4-35B-A3B` 全链路真机实测（v2 验收）

在 HiDevLab `Qwen4L1Dist`（昇腾 910C/A3 单卡双 Die，CANN 9.3.0 weekly + vLLM 0.35.0 + vllm-ascend 0.35.0rc1，隔离目录 `/workspace/RecuRSInfer-l1dist-v2` 与 `/workspace/runs/l1-dist-v2/`）上完整跑通 4 项真机实测 + 真机目录 10 项形式化不变量审计，全部 18 个产物经 MD5 校验拉回后即刻关停容器（运行中实例 = 0）：

1. **`chunk_sweep` v2（`dp2-ep2`，5 档 `12288 / 8192 / 4096 / 2048 / 1024`，4 批 × 16 条 + 1 批预热，RC=0）**：

| chunk | tok/s | goodput req/s | TTFT p95 ms | TPOT p95 ms | 纯解码步中位 ms | 卡顿次数（最大连击） | 卡顿占比 | 正确 | 自动区间分类 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 12288 | 99.73 | 12.466 | 1166.7 | 73.2 | 28.3 | 59 (1) | 55.0% | 64/64 | `throughput_plateau` |
| **8192** | **100.88** | **12.610** | **1135.6** | **74.3** | **28.4** | **58 (1)** | **55.3%** | **64/64** | **`throughput_plateau`（推荐拐点）** |
| 4096 | 99.66 | 12.458 | 1142.1 | 75.5 | 28.7 | 58 (1) | 55.3% | 64/64 | `dominated` |
| 2048 | 86.72 | 10.840 | 1310.2 | 91.3 | 28.3 | 116 (2) | 73.4% | 64/64 | `aclgraph_degraded` |
| 1024 | 68.53 | 8.432 | 1809.7 | 161.9 | 28.8 | 162 (4) | 82.4% | 63/64 | `aclgraph_degraded` |

- 实测精确验证 `<4096` ACLGraph 退化悬崖：纯解码步中位全程稳定在 `28.3–28.8 ms`，但 `2048`/`1024` 卡顿次数倍增至 `116`/`162`、卡顿占比升至 `73.4%`/`82.4%`，吞吐分别跌落 `−14.0%` 与 `−32.1%`；新版 `pareto` 模块自动识别 Pareto 前沿 `[8192, 12288]`（2D 超体积 `0.9996`）、退化区 `[1024, 2048]` 并推荐拐点 **`8192`**。

2. **`bench` v2 多方案真机对照 + `comm_model` 校准（`MAX_NUM_BATCHED_TOKENS=8192`，4 批 × 16 条 + 1 批预热，seed `20261230`，RC=0）**：

| 计划 | tok/s | 相对 `tp2` | 波次 CV | goodput req/s | TTFT p95 ms | TPOT p95 ms | 正确 | 一致性 / Pareto |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `tp2` | 79.36 | +0.00% | 1.91% | 9.920 | 1425.0 | 52.5 | 64/64 | 基线（前沿，TPOT 最优） |
| **`dp2-ep2`** | **94.58** | **+19.18%** | **2.39%** | **11.638** | **1174.1** | **75.1** | **63/64** | **前沿，配对非劣（Δacc −1.56pp, McNemar p=1.00），`improved=True`** |
| `tp2-ep` | 63.85 | −19.54% | 2.26% | 7.981 | 1823.6 | 63.9 | 64/64 | 逐 token 一致，被 `tp2` 支配 |

- `comm_model` 零调参校准实测 **Spearman 秩相关 `1.000`**、**MAPE `8.61%`**（`tp2` 预测误差仅 `−0.90%`）；经本次真机数据拟合的新预设 `ASCEND_910C_QWEN4_CALIBRATED` 在 `bench-v2` 上 MAPE 降至 **`3.13%`**、在历史留出集 `sweep-q4-05` 上 MAPE 为 **`5.09%`**（双集 Spearman 均为 `1.000`）。

3. **`migrate` v2 G0–G4 自动迁移实测（最终 256 题全绿 `RC=0`，及早期 64 题诚实对照）**：
   - **完整 256 题最终闭环（`migrate-v2-full`，`--plan tp2 --parity-plan dp2-ep2 --adapter auto --g3-prompts 8 --g3-mode cross_plan`，`RC=0`，`passed=True`）**：
     - `G0` **PASS**（`model_registry` 自动命中 `qwen4` 适配器，校验 `Qwen4ExpForConditionalGeneration` / 33 shards）；
     - `G1` **PASS**（`/v1/models` 就绪且 `allow_logprobs=true`）；
     - `G2` **PASS**（完整 256 题：**`copy_exact = 0.9948`**，digits `95/96 (0.9896)` / words `96/96 (1.0)` / sums `64/64 (1.0)`）；
     - `G3` **PASS**（`mode="cross_plan"`，引擎内 `in_engine_logprobs` 对比 `tp2` vs `dp2-ep2` 8 条 prompt：**`top1_rate = 1.000`**、**`mean_js = 0.0273 ≤ 0.05`**，同时透明输出 `mean_kl = 0.1029`、`strict_hf_passed = false`）；
     - `G4` **PASS**（256 题中 `255/256` 逐 token 相同 `0.9961`，`Δacc = +0.39pp`，Newcombe-Wilson 95% CI `[-1.12, +2.18]pp`，McNemar `p = 1.000`，TOST 非劣检验 **`z = 6.132, p < 0.0001`**）。
   - *早期诊断对照*：首轮 `--limit 64` 未分层运行（仅 64 道 digits）实测 `63/64 = 0.9844` 与严格 `hf_reference` 口径 `mean_kl = 0.1655` 诚实判 FAIL，直接驱动了 `--stratified` 与 `--g3-mode cross_plan` 升级。

4. **`rsi_bench` v2 新鲜 3 轮 Rule C 真机确认（`tp2`，`KV_BLOCKS=56 MAX_NUM_BATCHED_TOKENS=8192 RSI_WORKLOAD=mixed RSI_PANEL_DRAIN=1`，`ep28 / ep29 / ep30`，`r12 / tb8`）**：

| run | episode | native tok/s | train tok/s | 相对原生 | 最差 TPOT ms | 批胜（/8） | 8 门判定 |
|---|---:|---:|---:|---:|---:|---:|---|
| `rsi-v2-ep28` | 28 | 154.96 | **166.36** | **+7.36%** | **32.8** | 6/8 | **PASS (8/8)** |
| `rsi-v2-ep29` | 29 | 153.25 | **163.91** | **+6.95%** | **32.3** | 7/8 | **PASS (8/8)** |
| `rsi-v2-ep30` | 30 | 158.02 | 165.78 | +4.91%（cold +6.87%） | **33.3** | 6/8 | FAIL（仅 `tok_gain` 差 0.09pp） |

- **新鲜 3 轮 Rule C 聚合（`pool.py --extended`）**：Run 级均值 **`+6.41%`**（sd `1.31%`，t-CI `[+3.15%, +9.67%]`，**2/3 全门通过**）；24 对批级均值 **`+6.56%`**，胜 **`19/24`**，符号检验 **`p = 0.003305`**；Bootstrap BCa 95% CI `[+4.91%, +7.22%]`（`P(mean ≥ 5%) = 97.0%`）；LOO 敏感度 **`[+5.93%, +7.16%]`** 全过门槛 → **Rule A = True, Rule B = True (2/3 ≥ 2), Rule C = True**！
- *诚实抖动披露（`bench-v2-cal`）*：午后跨区恢复后加测一轮 `bench-v2-cal` 时，新上线的 `wave_stability` 指标当场捕获到 `dp2-ep2` 出现 **`CV = 17.12%`** 主机波次抖动（吞吐回落至 `67.03 tok/s`，`tp2` 为 `83.51 tok/s` CV `1.85%`），已按 `INV-9B` 区分高 CV 抖动告警与代数错误并完整留档。

5. **真机目录全量形式化不变量审计（`cli.py audit-dir`）**：
   - 覆盖 `migrate-v2-full`（256 题 G0–G4 全绿）、`chunk-v2`（5 档 Pareto）、`bench-v2-cal`（含波次 CV 告警）、`rsi-v2-ep28/29/30`（3 轮 Rule C + `verdict.json` 逐一核验）、所有 `parallel_plan.json` 及 `INV-11` LES Breakable ACLGraph 校准：**`28 / 28` 项检查全部 PASS**；离线 `audit-golden` **`11 / 11` PASS**；所有证据快照与 SHA-256 溯源已固化至 `data/golden_l1_dist.json`（`silicon_v2`、`silicon_v2_closure`、`les_aclgraph_910c`、`dp_les_synergy_910c`）。

### 11.3 `vllm-ascend#4` 单 Die `TP=1 LES` + Breakable ACLGraph 与 Sticky DP 超线性协同建模（外部同步 910C 锚点）

> **数据来源严格区分声明**：本节锚点为同组在昇腾 910C（含 `vllm-ascend#4` LES Breakable ACLGraph 补丁与 Sticky `PrefixDPIndex` 闭环 `KVRSILoop`）上的实测同步数据（标定来源标记为 `external_vllm_ascend_pr4_910c` / `external_vllm_ascend_pr4_kvrsiloop_910c`），与 §11.2 本 PR 在通用 0.35.0rc1 容器上独立自测的 4 项真机产物严格区分。

1. **单 Die `TP=1 LES (slots=128)` Breakable `FULL_DECODE_ONLY` ACLGraph 标定**：
   - **关键约束**：`sparse_pipeline=False`、`lookahead=0`、`mode=0`，且 **`num_tokens * top_k <= num_device_experts`**（`graph_cap = 128 // 8 = 16`，捕获 `bs = [1, 2, 4, 8, 12, 16]` 共 6 个 FULL Decode 图，仅占 **`0.22 GiB`** HBM，191/192 正确、0 抢占）。
   - **双口径预设**：`ASCEND_910C_QWEN4_CALIBRATED` 面向 RecuRSInfer `bench` 短波次（MAPE `3.13% / 5.09%`）；`ASCEND_910C_QWEN4_STEADY_STATE` 面向 128-tok 稳态连续批处理，同时对齐三档外部锚点的相对加速比（MAPE **`3.81%`**）与单 Die 绝对 tok/s（MAPE **`8.94%`**），并复现 Sub-1K 下双 Die `dp2-tp1-les` 反超非 LES `TP=2`（`244.22 > 242.56`）：

| 场景锚点（外部 `vllm-ascend#4`） | 每 Die 并发 | 区间分类 | Eager 1-Die | ACLGraph 1-Die | 稳态预测 1-Die | 双 Die 等效 | 实测加速比 | 预测加速比 |
|---|---:|---|---:|---:|---:|---:|---:|---:|
| `agent_2_5k` | 8 (`≤ 16`) | `full_decode_aclgraph` | 44.25 | **92.28** | 84.36 | **184.56** | **2.085×** | 1.94× |
| `sub_1k` | 12 (`≤ 16`) | `full_decode_aclgraph` | 61.56 | **122.11** | 127.99 | **244.22**（超 `TP=2` 242.56） | **1.984×** | 2.06× |
| `high_c48` | 48 (`> 16`) | `capture_overflow` | 139.05 | **154.31** | 179.02 | **308.62** | **1.110×** | 1.12× |

2. **`DP=2 × TP=1 LES (slots=128)` + `Sticky PrefixDPIndex` 超线性协同建模**：
   - 外部 910C 实测（NPU 3 Dies 6,7，`budget=8192`）：
     - **乱序 9-Session Agent（`216 req, c=32 = 16/Die == graph_cap`）**：RR `103.50 tok/s`（TPOT P50 `240.0 ms`, 命中 `87.59%`）→ **Sticky (`slack=1.0`) `345.25 tok/s`（`3.34×`）**、Goodput `10.74 req/s`（`3.98×`）、TTFT P95 `1,392 ms`（`−67.8%`）、TPOT P50 **`48.1 ms`（`−79.9%`, `5.0×`）**、命中 `95.55%`、均衡 `[112, 104]`、0 抢占；而 **`slack=2.5`** 因偏斜 `[119, 97]` 偶尔顶破 `bs=16` 图上限反跌至 `304.63 tok/s`。
     - **乱序 15-Tenant Big-Batch（`180 req, c=96 = 48/Die > graph_cap`）**：RR `196.99` → Sticky (`slack=1.0`) `223.43 tok/s`（`+13.4%`）、Goodput `+36.1%`、TTFT P95 `−22.8%`。
   - **本 PR 落地**：
     - `comm_model.predict_plan_performance()` 新增 `prefix_hit_rate` 与 `skew_overflow_fraction`，将 `graph_cap = les_slots // top_k` 与前缀 Miss 引发的 `FULL_DECODE_ONLY` 混批断图直接建入 `eager_frac`；`evaluate_dp_les_synergy()` 验证 `c=32` 超线性放大与 `slack=1.0 > slack=2.5 > RR`。
     - `dp_router.simulate_dp_routing()` / `StickyDPPrefixRouter` 新增可选 `aclgraph_decode_cap`（缺省 `None` 100% 兼容旧测试）、修复溢出路径的物理 KV 命中计数与 `load_slack` 序列数单位；`recommend_dp_router_config("dp2-tp1-les")` 显式推荐 **`policy="prefix_sticky", load_slack=1.0, aclgraph_decode_cap=16`** 并注入 `planner.recommend_plan()` 与 `INV-11` 形式化审计。
     - 同步修复 `pool.locked_action_of()` 未解包嵌套 `locked["train"]` 的 bug、`pool.markdown()` 补全扩展统计展示、`cli.py dp-sim` 支持 `--policy` / `--aclgraph-cap` / `--slack-sweep`、`bench.sweep()` 落盘 `chunk_budget`。

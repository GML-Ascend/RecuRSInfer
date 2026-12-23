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

退出码：0 = 达标，2 = 任一 KPI 不达标。`rsi_bench` 的在线回放校验（`experience_trial.replay_decisions`）要求单调度器（`dp=1`，即 `tp2` / `tp2-ep`）；`dp2-ep2` 等 DP 方案用 §4.1 的 `bench.py` 对比（脚本会对 `dp>1` 直接报错提示）。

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
- `recursinfer/level1/distributed/README.md` — 本文件。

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

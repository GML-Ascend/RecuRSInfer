# 基于实测时延与迁移成本的 MoE 专家动态负载均衡优化

**所属项目：** RecuRSInfer<br>
**所属模块：** Level 2 — EPLB<br>
**负责人：** 姚俊杰<br>
**时间：** 2026 年 12 月 30 日<br>
**实验平台：** Ascend 910C<br>
**实验模型：** Qwen4-35B-A3B BF16<br>
**关联计划：** [PR #8](https://github.com/GML-Ascend/RecuRSInfer/pull/8)<br>
**前一阶段实现：** [PR #10](https://github.com/GML-Ascend/RecuRSInfer/pull/10)

## 1. 项目简介与摘要

MoE 专家并行推理会受到专家激活频率不均、Rank 间工作量差异以及通信关键路径的影响。L2-EPLB 在 RecuRSInfer 中负责采集逻辑和物理专家负载，识别持续失衡层，搜索容量合法的专家布局，并根据硬件执行时延和权重迁移成本决定是否更新布局。实现包含窗口化负载统计、偏斜度计算、时延评估、有限候选搜索、Ascend HCCL 权重交换、映射恢复和经验反馈。

本次交付在真实 Qwen4 专家权重上增加 Ascend Grouped MatMul 专家执行路径，并完成双 Rank HCCL Dispatch/Combine、专家权重交换和恢复验证。在 80:20 人工路由负载下，1024 Token 和 4096 Token 的离线候选独立复测分别获得约 10.19% 和 7.49% 的单层执行时间降低。256 Token 候选复测出现回退，说明短序列测量波动会抵消部分布局收益。上述数据属于独立 MoE 层候选复测结果，不能替代完整 Qwen4 端到端吞吐验收。

## 2. 实现范围与提交内容

本 PR 从最新 `upstream/main` 创建独立分支，合入计划、L2-EPLB 核心实现、Ascend 迁移适配、第二阶段时延和净收益控制、专项性能审计、第三阶段 Grouped MatMul 路径、实验汇总工具和统一报告。核心历史提交为 `fd7bdfb`、`9155e0c`、`d5584d9`、`68c5c9a` 和 `1af0a6f`。虚拟环境、模型权重、CANN 文件、编译产物、Profiler 原始文件和私有配置未提交。

## 3. 技术方案

### 3.1 总体流程

```mermaid
flowchart TD
    A[MoE 路由与专家负载] --> B[窗口化负载采集]
    B --> C[负载偏斜与热点专家识别]
    C --> D[候选专家布局搜索]
    D --> E[硬件时延与通信代价评估]
    E --> F[迁移净收益计算]
    F --> G{候选满足收益条件}
    G -->|是| H[安全点 HCCL 权重迁移]
    G -->|否| I[保持当前布局]
    H --> J[映射更新与恢复校验]
    I --> K[真实硬件执行]
    J --> K
    K --> L[实际收益与预测误差记录]
    L --> M[经验更新与后续决策]
    M --> D
```

### 3.2 负载采集和偏斜分析

`collector.py` 记录 Layer、Rank、逻辑专家、物理专家、阶段、窗口步号、时间戳以及计算、Dispatch、Combine 计时。目标层的 Rank 负载偏斜度定义为

```text
I = max(L_r) / mean(L_r) - 1
```

其中 `L_r` 是 Rank `r` 的有效专家路由分配数量。独立实验中，256 Token、Top-8 路由包含 2048 次专家分配。55:45、60:40、70:30 和 80:20 的 Rank 负载分别为 1128/920、1232/816、1432/616 和 1640/408。

### 3.3 时延感知评估

`profiler.py` 优先使用 NPU Event 记录设备时间。`evaluator.py` 结合专家 Token 数、活跃专家数、跨 Rank 通信量、专家权重大小和迁移更新开销估计关键路径。第一版采用低开销桶模型和增量候选评估，真实 NPU 数据用于独立校验。当前模型不能准确解释所有 Grouped MatMul 形状和通信重叠，因此预测结果不直接作为实测收益。

### 3.4 候选搜索和迁移决策

`optimizer.py` 在固定 Rank 容量约束下，从热点专家和冷门专家中生成同层、等数量交换候选。保持当前布局始终是合法候选。控制器使用

```text
NetGain(H) = H × (T_before - T_after)
             - T_migration - T_decision - T_collection
```

计算净收益。当候选预测收益不足、历史实际收益为负、回本步数超过窗口或关键路径没有变快时，`controller.py` 拒绝迁移。`record_outcome` 会把真实配对结果写入 JSONL，后续同一工作负载和布局会读取最近实际收益。

### 3.5 Ascend 专家执行和通信

`grouped.py` 新增 `AscendGroupedSwiGLUExecutor`，将 Qwen4 专家权重转换为 Ascend Grouped MatMul 布局，按专家分组排序 Token，执行两次 `torch_npu.npu_grouped_matmul` 和一次 `torch_npu.npu_swiglu`，最后恢复 Token 顺序并应用 Top-K 路由权重。

真实 vLLM-Ascend 参考源码中，`token_dispatcher.py` 的 259 行和 364 行分别调用 `npu_moe_distribute_dispatch_v2` 与 `npu_moe_distribute_combine_v2`，`routed_experts.py` 的 253 行和 316 行调用 `npu_grouped_matmul`。本 PR 的独立层路径使用相同的 Ascend 算子和权重布局约定，并执行真实 HCCL Dispatch/Combine。完整 vLLM-Ascend Model Runner 的运行时回调尚未接通，因此独立层结果用于收益空间验证，不宣称完整 engine 集成已完成。

### 3.6 专家权重迁移和恢复

项目调用链为

```text
EplbController -> SwapOptimizer -> LatencyEvaluator
               -> CallbackMigrationBackend -> ascend_mapping_callback
```

真实独立层实验通过双 Rank HCCL 交换 `gate_up_proj` 和 `down_proj` 权重，更新逻辑专家到物理槽位的映射，执行相同路由输入，再通过同一回调恢复原映射。交换前后输出最大绝对误差在现有实验中不超过 `1.19e-7`。

## 4. 技术参考与实现来源

| 项目 | 参考机制 | 本项目采用方式 | 链接 |
|---|---|---|---|
| MoEving | 硬件时延感知布局评估、`peek_swap`/`apply_swap` 思路、有限预算搜索 | 采用增量候选评价和收益筛选，Ascend 参数使用本机实测数据 | [论文](https://arxiv.org/abs/2612.37069) · [源码](https://github.com/myonie-git/moeving) |
| MoETuner | 专家计算和通信代价联合优化 | 将通信和计算关键路径纳入候选评分 | [论文](https://arxiv.org/abs/2502.06643) |
| FreeBalance | 迁移数量约束和迁移成本过滤 | 参考限制交换数量和回本周期 | [论文](https://arxiv.org/abs/2608.14205) |
| vLLM | FusedMoE 和专家并行运行时 | 作为上游模型执行框架 | [源码](https://github.com/vllm-project/vllm) |
| vLLM-Ascend | Ascend EPLB、Grouped MatMul、HCCL Dispatch/Combine | 复用算子和权重布局约定，独立层路径已调用真实 Ascend 算子 | [源码](https://github.com/vllm-project/vllm-ascend) |
| RecuRSInfer | RSI 调度、经验和性能回放接口 | 接入 L2-EPLB 控制器和 JSONL 实测反馈 | [源码](https://github.com/GML-Ascend/RecuRSInfer) |

MoEving、MoETuner 和 FreeBalance 用于算法工程参考。昇腾侧只使用 Ascend 910C 实测计时，不使用 NVIDIA 标定数据。

## 5. 工程文件

| 文件 | 功能 |
|---|---|
| `config.py` | 模型配置、并行参数和窗口配置 |
| `collector.py` | 负载窗口、阶段、计时和守恒统计 |
| `placement.py` | 逻辑/物理映射、容量校验、交换和恢复 |
| `evaluator.py` | 计算、通信和迁移成本评估 |
| `optimizer.py` | 有限预算候选交换搜索 |
| `controller.py` | 采集、决策、迁移、回退和反馈记录 |
| `migration.py`、`adapter.py` | callback 迁移边界和 Ascend 映射适配 |
| `experience.py` | 决策和实测结果 JSONL 存储 |
| `grouped.py` | Ascend Grouped MatMul 独立专家执行 |
| `l2_eplb_moe_layer_phase2.py` | 双 Rank HCCL、迁移和候选扫描脚本 |
| `l2_eplb_grouped_single_bench.py` | 单 Die Python/Grouped 对照脚本 |
| `phase3_summary.py` | 原始 JSON 到 CSV 的可复现汇总 |
| `tests/test_l2_eplb_*.py` | L2-EPLB 专项单元测试 |

## 6. 真机实验环境

| 配置项 | 实际配置 |
|---|---|
| 硬件 | Ascend 910C，双 Die，双 Rank |
| 模型 | Qwen4-35B-A3B BF16，第 0 层真实专家权重 |
| 专家并行 | EP=2，TP=1，独立层使用真实 HCCL |
| 专家规模 | 256 个路由专家，每 Rank 128 个槽位 |
| 路由 | Top-K=8 |
| 框架参考 | vLLM 0.35.0、vLLM-Ascend 0.35.0 私有源码副本 |
| 通信 | HCCL |
| 数据目录 | `runs/l2-eplb/`，不纳入 Git |
| 代码基线 | `68c5c9a` |
| 本次提交 | 以本分支 HEAD 为准 |

实验环境副本和模型权重位于工程目录之外的私有位置，提交中只保留环境变量和命令行参数形式的复现说明。

## 7. 实验结果

### 6.1 Grouped MatMul 与 Python 参考路径

单 Die 实验使用真实 Qwen4 第 0 层专家权重、10 次预热和 20 次重复。

| Token | Python 平均 ms | Grouped 平均 ms | 观察加速 | 最大绝对误差 |
|---:|---:|---:|---:|---:|
| 256 | 20.9956 | 1.4746 | 14.24x | 0.0078125 |
| 1024 | 22.2847 | 2.9811 | 7.48x | 0.0078125 |

4096 Token 的单 Die 测量存在异步抖动，未据此宣称稳定加速。双 Rank 重映射实验全部使用 Grouped 路径并单独记录专家布局收益。

### 6.2 负载偏斜改善

| 初始负载 | 调整前 Rank 负载 | 调整后 Rank 负载 | 偏斜度改善率 |
|---|---:|---:|---:|
| 55:45 | 1128/920 | 987/1061 | 64.5% |
| 60:40 | 1232/816 | 1078/970 | 74.1% |
| 70:30 | 1432/616 | 1253/795 | 43.9% |
| 80:20 | 1640/408 | 1435/613 | 33.3% |

### 6.3 候选布局独立复测

离线扫描从 32 个跨 Rank 单对交换候选中选取候选布局，再使用独立测量轮次复测。

| Token | 负载 | 默认 ms | 扫描最佳 ms | 扫描提升 | 独立复测 ms | 独立复测提升 |
|---:|---:|---:|---:|---:|---:|---:|
| 256 | 80:20 | 1.2046 | 1.0852 | 9.91% | 1.1419 | -1.69% |
| 1024 | 80:20 | 1.9989 | 1.8933 | 5.28% | 1.7960 | 10.19% |
| 4096 | 80:20 | 11.7979 | 10.1982 | 13.56% | 10.5758 | 7.49% |

4096 Token 候选 `(1,128)` 在两个独立种子测量中均优于默认布局。1024 Token 候选 `(0,130)` 在当前独立复测中获得 10.19% 单层收益。256 Token 扫描最佳候选在独立复测中回退，因此不作为稳定收益结论。

### 6.4 迁移与决策开销

| Token | 负载 | 单步节省 us | 迁移 ms | 决策约 ms | 不含决策回本步数 | 64 步净收益 |
|---:|---:|---:|---:|---:|---:|---:|
| 256 | 80:20 | -19.1 | 1.264 | 456 | 不可回本 | 负 |
| 1024 | 80:20 | 203.9 | 0.827 | 456 | 4.1 | 负 |
| 4096 | 80:20 | 855.6 | 1.509 | 456 | 1.8 | 负 |

当前搜索决策仍在控制路径内，约 450–460 ms 的决策时间会使短执行窗口无法获得正净收益。控制器已经保留当前布局并拒绝历史负收益候选，避免把离线单层加速直接误判为在线收益。

## 8. 测试与验收

| 检查项 | 结果 |
|---|---|
| 全仓库单元测试 | 292 passed，2 skipped |
| L2-EPLB 控制器专项测试 | 通过 |
| 双 Rank HCCL Dispatch/Combine | 真实独立层执行通过 |
| 专家权重交换与恢复 | 通过 |
| 映射和路由一致性 | 通过 |
| `python tools/scope.py --check` | 通过 |
| `git diff --check` | 通过 |
| 完整 Qwen4 HTTP 正确性 | 仍受 QSA vector-core 507035 阻塞 |

| 原始验收指标 | 目标 | 当前结果 | 状态 |
|---|---|---|---|
| 真实负载采集、候选、交换、恢复 | 完成闭环 | 独立层完成，完整 engine 回调未接入 | 部分完成 |
| 目标层偏斜度 | 降低 10% 以上 | 降低 33.3%–74.1% | 达标 |
| 最慢 Rank 平均耗时 | 降低 5% 以上 | 80:20 约降低 0.84%，其他负载回退 | 未达标 |
| 完整模型输出吞吐 | 提升 3% 以上 | 完整请求尚未通过 | 未验证 |

## 9. 已知边界和复现方式

本交付没有把 standalone Grouped/HCCL 实验描述为完整 vLLM-Ascend engine 集成。完整 engine 仍需要在匹配的 vLLM-Ascend 版本中接收真实路由状态，在请求排空安全点调用迁移 callback，并由所有 EP Rank 同步刷新专家映射。Qwen4 端到端结果未填入吞吐、TTFT、TPOT 或正确率表格。阶段实验显示，后续应优先异步化候选搜索、复用已验证布局、提高时延模型对通信重叠和 Grouped MatMul 形状的解释能力。

主要原始数据位于 `runs/l2-eplb/`，该目录被 Git 忽略。模型路径、设备号和输出目录均通过环境变量或命令行参数提供，模型权重、虚拟环境和原始运行日志不属于提交内容。

```bash
cd "$RECURSINFER_ROOT"
export ASCEND_RT_VISIBLE_DEVICES=2,3
export RSI_MOE_BACKEND=grouped
export RSI_EPLB_DECISION_COST_US=500000

python recursinfer/level2/eplb/l2_eplb_grouped_single_bench.py \
  --tokens 256 --warmups 10 --repeats 20 \
  --output runs/l2-eplb/grouped_single_256.json

torchrun --nproc_per_node=2 \
  recursinfer/level2/eplb/l2_eplb_moe_layer_phase2.py \
  --tokens 4096 --warmups 10 --repeats 20 \
  --output runs/l2-eplb/phase3_grouped_4096_repeat20.json

RSI_EPLB_SWEEP_COUNT=32 RSI_EPLB_SWEEP_ONLY_RATIO=0.8 \
torchrun --nproc_per_node=2 \
  recursinfer/level2/eplb/l2_eplb_moe_layer_phase2.py \
  --tokens 4096 --warmups 2 --repeats 5 \
  --output runs/l2-eplb/phase3_sweep_4096_80.json

python -m recursinfer.level2.eplb.phase3_summary \
  --run-dir runs/l2-eplb \
  --output runs/l2-eplb/phase3_summary.csv
```

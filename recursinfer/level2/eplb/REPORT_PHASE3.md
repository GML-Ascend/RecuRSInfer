# L2-EPLB 第三阶段工程实施报告

## 1. 报告范围

本阶段围绕真实 Ascend 910C 上的专家计算后端、候选专家交换、硬件反馈和净收益决策开展实现与验证。实验保留第一阶段 Python 逐专家路径作为参考，并新增 Ascend Grouped MatMul 路径。所有性能结论均区分单层独立实验、离线候选结果和完整 Qwen4 推理结果。当前尚未将自研控制器接入 vLLM-Ascend 的完整 Model Runner，也没有把独立层结果表述为完整模型吞吐收益。

## 2. 实际环境

| 项目 | 实际配置 |
|---|---|
| 硬件 | Ascend 910C，实验使用两个可用 Die 组成双 Rank |
| 模型权重 | Qwen4-35B-A3B，BF16，第 0 层真实专家权重 |
| 并行 | EP=2，TP=1，独立层使用真实 HCCL Dispatch/Combine |
| 专家 | 256 个逻辑专家，双 Rank，每 Rank 128 个槽位，Top-K=8 |
| CANN | 机器现有 Ascend CANN 9.x 运行时，未修改共享安装 |
| Python 环境 | `/data_work/junjie_yao` 下的私有 v0.35 环境副本 |
| 代码基线 | `68c5c9a`，本阶段改动尚未推送远程 |
| 原始数据 | `runs/l2-eplb/phase3_*.json` 及 `phase3_summary.csv` |

单 Die 实验直接加载 Qwen4 第 0 层权重，验证 Grouped MatMul 与 Python 参考实现。双 Rank 实验使用真实 HCCL Token Dispatch、专家计算、Combine 和专家权重迁移回调。完整 Qwen4 端到端服务仍受既有 QSA vector-core 507035 问题影响，本阶段没有伪造端到端结果。

## 3. 第三阶段实现

### 3.1 Grouped MatMul 后端

新增 `grouped.py` 中的 `AscendGroupedSwiGLUExecutor`。它将 Qwen4 checkpoint 的 `[E, 2I, H]` 和 `[E, H, I]` 权重转换为 Ascend Grouped MatMul 使用的 `[E, K, N]` 布局，根据实际激活专家排序 Token，使用每个专家的 Token 数量构造 `group_list`，依次调用 `torch_npu.npu_grouped_matmul`、`torch_npu.npu_swiglu` 和第二次 Grouped MatMul，再恢复 Token 顺序并应用 Top-K 路由权重。

Ascend API 的 `group_list_type=1` 表示每个专家的数量。实验确认使用累计前缀和会在专家分组不等长时错误分配 Token，因此实现固定使用数量模式。真实 vLLM-Ascend 源码中的生产参考位置为 `vllm_ascend/ops/fused_moe/routed_experts.py:253` 和 `:316`。独立层路径已经使用同一类 Grouped MatMul 算子，但尚未直接复用完整 Model Runner 的融合封装。

### 3.2 真实 Dispatch、Combine 和权重迁移

`l2_eplb_moe_layer_phase2.py` 保留双 Rank HCCL Token Dispatch/Combine，并额外传递路由权重。专家权重交换继续通过 `CallbackMigrationBackend` 和 `ascend_mapping_callback` 完成，交换后使用相同输入、逻辑专家选择和路由权重重新计算，再通过相同回调恢复原布局。输出最大绝对误差在双 Rank 实验中为 `1.19e-7` 以内，满足 BF16 计算顺序差异下的数值一致性要求。

### 3.3 真机反馈和净收益门控

控制器现在实际调用 `record_outcome`，把配对重放的执行时间、迁移时间、决策时间和有效步数写入 `runs/l2-eplb/decision_log.jsonl`。再次遇到同一工作负载和布局时，最近一次实测负收益会拒绝该候选。默认决策成本取实测搜索时间约 500 ms 的保守值，避免把离线搜索耗时遗漏在在线收益中。净收益口径为

```text
NetGain(H) = H * (T_before - T_after)
             - T_migration - T_decision - T_collection
```

当前搜索仍在推理控制路径内，因此 64 步窗口大多无法覆盖 450 ms 级别的决策成本。该结果直接限制了在线迁移，且被保留在实验数据中。

### 3.4 可复现实验和数据汇总

新增 `l2_eplb_grouped_single_bench.py` 用于真实 Qwen4 专家权重的单 Die Python/Grouped 对照，新增 `phase3_summary.py` 将所有 `phase3*.json` 展平为 `runs/l2-eplb/phase3_summary.csv`。原始 JSON 是报告的主要数据源，CSV 仅用于复核和表格生成。

## 4. 独立层真实性边界

当前独立层已经完成真实 NPU 专家计算、真实 HCCL Token Dispatch/Combine、真实专家权重跨 Rank 交换和恢复。Python 参考路径逐活跃专家调用矩阵乘法，Grouped 路径使用两次 `npu_grouped_matmul`，因此两者都不是完整 vLLM-Ascend Model Runner 的融合执行。实验没有固定遍历无 Token 专家，Grouped 路径只取当前激活槽位。

真实 vLLM-Ascend 生产调用位置已经核对。`token_dispatcher.py:259` 调用 `npu_moe_distribute_dispatch_v2`，`token_dispatcher.py:364` 调用 `npu_moe_distribute_combine_v2`，`routed_experts.py:253` 和 `:316` 调用 `npu_grouped_matmul`。本阶段复用了算子和权重布局约定，尚未完成从真实 Qwen4 Model Runner 读取路由状态并由 RecuRSInfer 控制器触发安全同步点迁移。因此独立层结果适用于评估专家重映射的收益空间，不等同于端到端生产吞吐。

## 5. Grouped 后端实测结果

单 Die 实验使用真实 Qwen4 第 0 层权重，10 次预热和 20 次重复的主要结果如下。

| Token | Python 平均 ms | Grouped 平均 ms | 观察加速 | 最大绝对误差 |
|---:|---:|---:|---:|---:|
| 256 | 20.9956 | 1.4746 | 14.24x | 0.0078125 |
| 1024 | 22.2847 | 2.9811 | 7.48x | 0.0078125 |

4096-token 单 Die 运行包含明显异步抖动，平均值不稳定，不能据此宣称加速。双 Rank 正式实验均使用 Grouped 路径和 NPU 同步计时，计算后端收益与专家重映射收益分开记录。

## 6. 候选布局收益空间

下表来自 32 个跨 Rank 单对交换候选的实际 NPU 扫描和独立复测。`离线候选`代表已测试集合中的最佳候选，不代表全空间最优。

| Token | 负载 | 默认单层 ms | 扫描最佳候选 ms | 扫描提升 | 独立复测候选 ms | 独立复测提升 |
|---:|---:|---:|---:|---:|---:|---:|
| 256 | 80:20 | 1.2046 | 1.0852 | 9.91% | 1.1419 | -1.69% |
| 1024 | 80:20 | 1.9989 | 1.8933 | 5.28% | 1.7960 | 10.19% |
| 4096 | 80:20 | 11.7979 | 10.1982 | 13.56% | 10.5758 | 7.49% |

4096-token 的候选 `(1,128)` 在两个独立种子测量中都快于默认布局，观察到的提升范围为 7.49%～13.56%。256-token 的扫描最佳候选在独立复测中回退，说明短序列更容易受到算子启动和设备抖动影响。1024-token 的 `(0,130)` 在独立复测中仍然获得 10.19% 的单层节省，但目前只有一组独立复测，仍需更多种子确认稳定性。

### 6.1 4096-token 代表性细分

| 测量 | 默认 ms | 候选 ms | 节省 us | 迁移 ms | 最大绝对误差 |
|---|---:|---:|---:|---:|---:|
| 扫描种子，候选 `(1,128)` | 11.7979 | 10.1982 | 1599.8 | 1.0649 | 1.19e-7 |
| 独立复测种子，候选 `(1,128)` | 11.4314 | 10.5758 | 855.6 | 1.5088 | 5.96e-8 |

在 4096-token、80:20 负载下，基线阶段分解为 Dispatch 约 0.59 ms、Expert Compute 约 10.08 ms、Combine 约 10.08 ms、完整关键路径约 11.67 ms。该阶段分解表明 Combine 和专家计算共同决定关键路径，单纯按 Token 数量均衡不能准确预测实际收益。

## 7. 迁移回本和在线决策

独立复测中不计决策搜索的一次性回本步数如下。在线控制器还要扣除约 450～460 ms 的实际候选搜索时间，因此 64 步窗口内的净收益仍为负。

| Token | 负载 | 单步节省 us | 迁移 ms | 决策约 ms | 不含决策回本步数 | 64 步净收益口径 |
|---:|---:|---:|---:|---:|---:|---:|
| 256 | 80:20 | -19.1 | 1.264 | 456 | 不可回本 | 负 |
| 1024 | 80:20 | 203.9 | 0.827 | 456 | 4.1 | 负 |
| 4096 | 80:20 | 855.6 | 1.509 | 456 | 1.8 | 负 |

控制器实际输出了 `historical_candidate_was_negative`、`predicted_gross_gain_below_margin` 和 `predicted_net_gain_not_positive` 等拒绝原因。该行为证明实测反馈已经参与下一轮决策。当前最值得优化的地方是把候选搜索移出推理关键路径，采用异步预搜索或历史布局复用，将一次性决策成本从数百毫秒降到可摊销水平。

## 8. 经验反馈验证

`record_outcome` 在本阶段被真实调用，并写入 `decision_log.jsonl`。同一工作负载和候选布局的后续决策会读取最近一次实际净收益，负收益候选被拒绝。此前审计中记录的调用次数为 0，本阶段已修正为真实调用。当前尚未完成大规模首访、复用、负载漂移三组正式对照，因此报告只确认调用链和拒绝证据，不宣称已经获得完整经验复用收益。

## 9. 完整模型状态

完整 Qwen4-35B-A3B DP2/EP2/TP1 服务仍受 QSA 融合及非融合路径的 Ascend vector-core 507035 错误影响。本阶段没有把独立层实验结果替代完整模型验收，也没有报告默认布局、原生 EPLB 和 RecuRSInfer-EPLB 三组端到端吞吐。真实 vLLM-Ascend 的运行时专家回调、安全同步点和 Model Runner 映射刷新仍需在可运行的完整环境中完成。

## 10. 阶段结论

第一，专家重映射存在实际收益空间，但收益依赖 Token 规模、通信关键路径和候选槽位，负载偏斜本身不能作为加速保证。第二，Grouped MatMul 相比 Python 逐专家路径显著降低独立层专家计算开销，当前双 Rank 实验已经使用该路径。第三，4096-token、80:20 是目前最稳定的正收益场景，两个独立测量均获得单层加速。第四，当前在线策略不能把离线单层收益直接转化为净收益，候选搜索约 0.45 秒是主要瓶颈。第五，真实反馈已经能够拒绝历史负收益候选，但完整的历史布局复用和生产 Model Runner 接入尚未完成。

原始项目书中的负载采集、候选生成、真实交换、恢复和一致性验证已在独立层完成。目标层偏斜改善可以由独立层数据支持，最慢 Rank 降低 5% 和完整模型吞吐提升 3% 尚未完成正式验收。下一阶段应优先异步化候选搜索、扩大独立种子复测、接入真实 Model Runner 路由回放，并在完整 Qwen4 环境恢复后开展三组端到端对照。

## 11. 复现实验命令

以下命令在私有环境中运行，具体设备号按空闲设备调整。

```bash
cd /data_work/junjie_yao/RecuRSInfer
export ASCEND_RT_VISIBLE_DEVICES=2,3
export RSI_MOE_BACKEND=grouped
export RSI_EPLB_DECISION_COST_US=500000

# 单 Die Python 与 Grouped 对照
python recursinfer/level2/eplb/l2_eplb_grouped_single_bench.py \
  --tokens 256 --warmups 10 --repeats 20 \
  --output runs/l2-eplb/grouped_single_256.json

# 双 Rank 真实 HCCL Dispatch/Combine 和候选扫描
torchrun --nproc_per_node=2 recursinfer/level2/eplb/l2_eplb_moe_layer_phase2.py \
  --tokens 4096 --warmups 10 --repeats 20 \
  --output runs/l2-eplb/phase3_grouped_4096_repeat20.json

RSI_EPLB_SWEEP_COUNT=32 RSI_EPLB_SWEEP_ONLY_RATIO=0.8 \
torchrun --nproc_per_node=2 recursinfer/level2/eplb/l2_eplb_moe_layer_phase2.py \
  --tokens 4096 --warmups 2 --repeats 5 \
  --output runs/l2-eplb/phase3_sweep_4096_80.json

# 由原始 JSON 重新生成 CSV
python -m recursinfer.level2.eplb.phase3_summary \
  --run-dir runs/l2-eplb --output runs/l2-eplb/phase3_summary.csv
```


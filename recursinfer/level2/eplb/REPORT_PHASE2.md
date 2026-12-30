# L2-EPLB 第二阶段硬件时延与净收益优化报告

负责人：姚俊杰
时间：2026 年 12 月 30 日
基础代码：`fd7bdfb`、`9155e0c`
模块：`recursinfer/level2/eplb/`

## 1. 阶段目标与审计结论

第二阶段重点审查第一阶段独立 MoE 层实验是否能够代表专家并行推理，并在此基础上修正时延评估和迁移决策。审计发现，第一阶段脚本虽然调用了 HCCL `all_to_all_single`，但返回的 Dispatch 缓冲区没有进入后续专家计算，`run_local` 又对完整 hidden states 逐专家执行 Python 循环。因此第一阶段 18～20 ms 数据可以证明真实专家权重交换、NPU MLP 计算和同步过程能够工作，不能直接作为生产 EP Dispatch/Combine 性能结论。原脚本还在控制器拒绝候选时使用备用交换对强制迁移，导致“预测为负仍执行”的实验偏差。

第二阶段保留第一阶段数据作为参考基线，新增固定 split 的 HCCL Token Dispatch/Combine 路径。每个 Rank 只拥有自己的源 Token 子集，目标 Rank 只计算收到的专家 Token，结果通过反向 HCCL 通信返回源 Rank。该脚本仍是生产形态验证路径，专家计算使用真实 Qwen4 权重和 NPU 矩阵乘法，尚未替换为 vLLM-Ascend 的 Grouped Matmul 融合算子，因此结果与完整 vLLM engine 仍需分开解释。

## 2. 实际环境

| 配置项 | 实际配置 |
|---|---|
| 硬件 | Ascend 910C，物理设备 2、3，双 Rank |
| 模型权重 | Qwen4-35B-A3B，第 0 层真实专家权重 |
| 权重精度 | BF16 |
| 专家结构 | 256 个路由专家，Top-8，hidden size 2048，intermediate size 512 |
| 通信 | HCCL，双 Rank all-to-all 及 P2P 权重交换 |
| Python 环境 | 独立私有 v0.35 环境副本 |
| Python | 3.12.13 |
| PyTorch | 2.10.0+cpu |
| torch_npu | 2.10.0.post2 运行记录 |
| CANN | 当前真机复测使用只读系统 CANN 9.1；9.3 私有 overlay 链接已核查但不可用 |
| vLLM / vLLM-Ascend | 0.35 私有源码副本用于完整模型尝试 |
| 并行 | 独立层 EP=2，完整模型计划为 DP=2、EP=2、TP=1 |

实验环境和模型权重没有提交到 Git。当前完整 Qwen4 服务可以完成权重加载和进程监听，但请求阶段仍受到 QSA 自定义核 Ascend vector-core 507035 错误影响，未把 HTTP 500 结果计作端到端性能。

## 3. 第二阶段实现

### 3.1 生产形态独立层路径

`recursinfer/level2/eplb/l2_eplb_moe_layer_phase2.py` 预先构造固定路由和 split 计划。正式循环复用设备上的 hidden、路由元数据和通信缓冲区，使用 NPU Event 分别记录 Dispatch、专家计算和 Combine。Dispatch 与 Combine 采用真实 HCCL `all_to_all_single`，专家计算只处理目标 Rank 收到的 Token。完整层时间按计算与通信重叠后的关键路径计算为 `compute + max(dispatch, combine)`，避免把重叠通信重复累加。

该路径的专家计算目前按收到的逻辑专家分组执行两个矩阵乘法和 SiLU，仍然是生产形态的 NPU 验证路径，尚未声称等同于 vLLM-Ascend 的融合 Grouped Matmul。第一阶段的 Python 逐专家脚本继续保留，用于说明旧数据为何只能作为参考。

### 3.2 时延模型

新增 `calibration.py`，使用真实 NPU Event 结果建立按 Token 数、活跃专家数、单专家最大 Token 数和跨 Rank Token 数分桶的查表模型。`LatencyEvaluator` 将专家计算、Dispatch、Combine、Rank 关键路径和专家迁移成本统一换算为微秒，净收益计算为：

`NetGain(H) = H × (T_current - T_candidate) - T_migration - T_decision - T_collection`

当前模型采用中位数桶值和最近邻插值，适合低开销候选排序。它还不能完整描述 Grouped Matmul 的矩阵形状非线性、通信重叠和 NPU 运行时波动，因此在线策略增加了预测误差保护门槛。

### 3.3 迁移决策修复

`SwapOptimizer` 将保持当前布局作为显式候选，保持布局的净收益为零。`EplbController` 在候选净收益不为正、候选关键路径没有降低、预测收益低于测量误差或回本步数超过稳定窗口时拒绝迁移。控制器不再强制使用备用交换对。每次拒绝会记录候选的预测前后耗时、预测毛收益、预测净收益、迁移成本和拒绝原因。

第二阶段真机复测发现 256 Token 小批量下单步波动明显，原有四倍标准差门槛仍可能放行过于乐观的候选。因此独立层在线实验在四倍标准差之外增加 1 ms/step 的保守收益门槛。该门槛只影响在线迁移决策，离线参考交换仍保留用于观察候选上限。新增 `Controller.record_outcome` 接口，将配对回放的实际前后耗时、迁移成本、有效步数和实际净收益写入经验日志，防止把模型预测误认为实测反馈。

## 4. 真机验证

### 4.1 正确性与迁移

独立层使用第 0 层真实 `gate_up_proj` 和 `down_proj` 权重。交换时双 Rank 通过 HCCL P2P 交换物理槽位权重，更新逻辑专家到物理槽位映射，执行同一输入和同一路由，再通过相同 callback 恢复原映射。多轮测试中交换前后最大输出绝对误差为 0、约 `1.49e-8`、`2.98e-8` 或 `5.96e-8`，在 BF16/FP32 混合计算误差范围内。迁移耗时随设备状态和权重缓存情况约为 0.7～1.3 ms。恢复后映射和输出均通过核验。

### 4.2 生产形态路径的阶段分解

以下数据来自第二阶段真机 Event 记录，展示 256 Token 验证种子的一次 5 次重复复测。`complete` 使用关键路径口径，不能与第一阶段逐专家旧脚本的 18～20 ms 直接横向比较。

| 负载 | 策略 | Dispatch ms | Expert Compute ms | Combine ms | Complete ms | 迁移 ms |
|---|---|---:|---:|---:|---:|---:|
| 50:50 | 默认布局 | 0.303 | 3.251 | 0.555 | 3.586 | 0 |
| 50:50 | 保持当前布局 | 0.299 | 3.097 | 0.491 | 3.464 | 0 |
| 80:20 | 默认布局 | 0.307 | 3.067 | 0.442 | 3.471 | 0 |
| 80:20 | 保持当前布局 | 0.297 | 3.092 | 0.368 | 3.460 | 0 |
| 80:20 | 离线参考交换 | 0.307 | 3.359 | 1.045 | 3.729 | 0.819 |

NPU Event 分解显示，256 Token 场景中 Combine 和算子启动波动已经与专家计算处于同一量级。仅看 Rank Token 数量会高估重映射收益，原因包括通信重叠、专家矩阵形状、算子启动和同步等待。

### 4.3 在线决策与离线参考对照

在验证种子 `20261240`、256 Token、3 次预热、5 次重复条件下，在线控制器没有执行新的权重迁移。55:45、60:40、70:30、80:20 和 90:10 分别因为预测毛收益低于误差门槛、保持当前布局或候选收益不足而拒绝。该结果证明控制器已经能够选择保持布局，避免把不确定的预测收益转化为真实迁移开销。

离线参考交换使用固定候选 `(logical expert 0, logical expert 136)`，仅用于估计有限候选的可能上限，不能作为在线策略成绩。在 50 次重复的同一随机种子实验中，离线参考交换的单步实测节省分别为 184.8、16.2、96.7 和 273.3 微秒，对应 55:45、60:40、70:30 和 80:20，迁移耗时约 0.91～1.30 ms。换用验证种子后同一候选出现负收益，说明这些微秒级差异尚未超过测量波动，不能据此宣称稳定加速。

## 5. 第一阶段问题与第二阶段修复

第一阶段负载偏斜下降但执行时间增加，主要有四个原因。第一，旧脚本的 all-to-all 返回结果未参与计算，无法反映真实 Token Dispatch/Combine。第二，专家计算按 Python 循环逐个专家启动小矩阵乘法，算子启动和同步成本会掩盖 Token 数量带来的计算差异。第三，旧控制器没有把 Dispatch、Combine 固定开销和采集成本完整纳入评分。第四，实验脚本在控制器拒绝时仍强制执行备用交换，导致负收益迁移混入结果。

第二阶段已经完成路径审计、真实 HCCL Token 路由、NPU Event 分阶段计时、保持当前布局候选、迁移成本与采集决策成本统一计价、拒绝原因记录和实际反馈接口。当前生产形态脚本尚未使用 vLLM-Ascend Grouped Matmul，因此它用于验证路由和迁移机制，不替代完整 vLLM engine 的性能验收。

## 6. 测试结果

| 测试项目 | 最新结果 |
|---|---|
| L2-EPLB 专项单元测试 | 14 passed，2 skipped |
| 真实 HCCL Dispatch/Combine | 通过，双 Rank 多 Token 运行 |
| 专家权重交换 | 通过，真实 P2P 权重交换 |
| 映射恢复 | 通过，恢复后输出一致 |
| 路由守恒 | 通过，源 Token、逻辑专家和物理执行计数一致 |
| 控制器保守拒绝 | 通过，验证种子下无新的负收益迁移 |
| 完整 Qwen4 请求 | 未通过，QSA 自定义核触发 vector-core 507035，HTTP 500 |

完整仓库测试和 `scope.py` 检查沿用第一阶段结果。阶段二新增代码未改变默认关闭行为，未接入 callback 时不会触发在线布局动作。

## 7. 阶段验收状态

| 指标 | 目标 | 实际状态 |
|---|---|---|
| 负载偏斜度 | 目标层降低 10%以上 | 第一阶段独立层数据降低 33.3%～74.1%，已达标 |
| 最慢 Rank 执行时间 | 降低 5%以上 | 当前生产形态验证未达到，需 Grouped Matmul 和更准确模型 |
| 完整模型吞吐 | 提升 3%以上 | QSA 507035 阻塞，未验证 |
| 正确性 | 交换、恢复和路由守恒通过 | 独立层通过，完整模型请求未通过 |
| 负收益迁移过滤 | 预测不确定时保持布局 | 已实现并在验证种子复测中生效 |

当前第二阶段的工程结论是，负载均衡本身不能作为执行加速的充分条件。对小 Token 批次，通信和算子启动波动可能超过专家计算差异，在线策略应优先保持布局。下一步应在可运行的匹配 vLLM-Ascend 后端中采集 Grouped Matmul 和真实融合 Dispatch/Combine 数据，再用独立验证负载校准模型，最后开展 Qwen4 DP2/EP2/TP1 的三组端到端对照。

## 8. 复现命令

以下命令只说明运行方式，不包含环境、权重和私有凭证。需要在私有 Ascend 环境中设置实际模型路径、设备和 CANN 库路径。

```bash
cd /path/to/RecuRSInfer
export ASCEND_RT_VISIBLE_DEVICES=2,3
export RSI_PROJECT_ROOT=$PWD
export RSI_MODEL=/path/to/Qwen4-35B-A3B
export RSI_MOE_TOKENS=256
export RSI_MOE_WARMUPS=20
export RSI_MOE_REPEATS=100
export RSI_EPLB_PHASE2_OUT=$PWD/runs/l2-eplb/phase2_moe_perf.json
python -m torch.distributed.run --nproc_per_node=2 --master_port=29671 \
  recursinfer/level2/eplb/l2_eplb_moe_layer_phase2.py
```

时延查表可以使用 `recursinfer/level2/eplb/build_l2_eplb_latency_table.py` 从已完成的真机 JSON 生成，运行时通过 `RSI_EPLB_LATENCY_TABLE` 加载。模型权重、虚拟环境、CANN overlay、Profiler 原始文件和大体积日志不进入仓库。

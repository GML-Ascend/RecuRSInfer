# 基于实测时延、低开销决策与硬件反馈的 MoE 专家动态负载均衡优化

**所属项目：** RecuRSInfer
**所属模块：** Level 2 — EPLB
**负责人：** 姚俊杰
**时间：** 2026 年 12 月 30 日
**硬件平台：** Ascend 910C
**实验模型：** Qwen4-35B-A3B BF16
**关联计划：** [PR #8](https://github.com/GML-Ascend/RecuRSInfer/pull/8)
**前期实现：** [PR #10](https://github.com/GML-Ascend/RecuRSInfer/pull/10)
**前三阶段交付：** [PR #12](https://github.com/GML-Ascend/RecuRSInfer/pull/12)

## 1. 项目摘要

MoE 专家并行推理中，专家激活频率会随请求和生成阶段变化。各 Rank 拥有相同数量的物理专家时，仍可能出现专家 Token 分配偏斜、慢 Rank 等待以及跨设备通信关键路径变长的问题。本项目在 RecuRSInfer 的 L2-EPLB 模块中实现窗口化专家负载采集、逻辑与物理专家映射管理、硬件时延与通信代价评价、有限预算候选搜索、迁移净收益判断、Ascend Grouped MatMul 独立执行、真实 HCCL Dispatch/Combine、专家权重迁移与映射恢复，以及基于真机结果的历史布局复用。

在 Ascend 910C、Qwen4-35B-A3B 第 0 层真实专家权重和 EP2 实验中，受控 55:45 至 80:20 负载的 Rank 偏斜度降低 33.3%–74.0%。Grouped MatMul 相对 Python 逐专家参考路径在单 Die 1024 Token 测量中观察到约 7.25 倍加速。第四阶段将原始约 450–460 ms 级 CPU 搜索降低到单层平均 2.35 ms，进程内历史布局复用平均 0.375 ms。批量 HCCL 权重交换后，4096 Token、80:20、64 步连续窗口在计入 8.668 ms 冷决策和 2.107 ms 迁移成本后净节省 118.339 ms，净耗时降低 12.87%。该结果属于真实专家权重的独立 MoE 层窗口实验，不能扩展为完整 Qwen4 端到端吞吐结论。

## 2. 实际环境与验证范围

| 配置项 | 实际配置 |
|---|---|
| 硬件平台 | Ascend 910C |
| 计算拓扑 | 单 Die 计算对照，双 Die / 双 Rank HCCL 实验 |
| 模型 | Qwen4-35B-A3B |
| 权重精度 | BF16 |
| 测试对象 | 第 0 层真实 MoE 专家权重 |
| 路由专家数量 | 256 |
| 每 Rank 专家数量 | 128 |
| Top-K | 8 |
| 专家并行 | EP=2，独立层实验 TP=1 |
| 通信后端 | HCCL |
| 专家计算 | `torch_npu.npu_grouped_matmul`、`torch_npu.npu_swiglu` |
| 权重迁移 | 同步 P2P `send/recv`，批量 `all_to_all_single` |
| vLLM | 0.35.0 系列私有环境 |
| vLLM-Ascend | 0.35.0 系列私有源码副本 |
| PyTorch / torch_npu | 当前私有环境 2.10 系列 |
| CANN | 9.3 weekly 系列 |
| 连续窗口 | 64 步实测，其他窗口由脚本参数控制 |

CPU 决策回放使用与运行时相同的 Collector、Optimizer、Evaluator 和 Controller。单 Die 对照测量 Python 参考路径和 Grouped MatMul。双 Die 实验使用真实 HCCL Token Dispatch/Combine、Grouped MatMul、专家权重交换和映射恢复。完整 Qwen4 服务仍受 QSA vector-core `507035` 错误影响，因此本报告没有填入完整模型吞吐、TTFT 或 TPOT 结果。

## 3. 技术方案

### 3.1 总体架构

```mermaid
flowchart TD
    A[MoE 路由与专家负载] --> B[窗口增量统计]
    B --> C[热点专家与 Rank 偏斜识别]
    C --> D{历史布局匹配}
    D -->|命中| E[有效布局快速复用]
    D -->|未命中| F[有限候选搜索]
    F --> G[增量时延与通信评价]
    E --> H[迁移净收益决策]
    G --> H
    H -->|收益充分| I[批量 HCCL 权重迁移]
    H -->|收益不足| J[保持当前布局]
    I --> K[映射更新与安全点恢复]
    J --> L[Grouped MatMul 专家执行]
    K --> L
    L --> M[真机性能与实际收益反馈]
    M --> N[经验库更新]
    N --> D
```

L2-EPLB 的职责是消费真实路由统计并生成布局动作。L1-DIST 提供并行配置和通信域，独立层适配路径负责验证 Ascend 算子与 HCCL 行为，RecuRSInfer 的经验记录保存预测结果、实际收益和布局复用条件。只有 callback 返回已完成的迁移结果，控制器才提交新的布局版本。

### 3.2 专家负载采集与映射管理

`[collector.py](collector.py)` 记录 Layer、Rank、逻辑专家、物理专家、阶段、窗口步号、时间戳以及 Compute、Dispatch、Combine 计时。`[placement.py](placement.py)` 维护物理槽位到逻辑专家的映射、Rank 容量、版本号和恢复快照。窗口内的逻辑专家命中量、物理专家执行量和来源 Rank 统计可用于守恒检查。

Rank 负载偏斜度采用

$$
I=\frac{\max_r L_r}{\frac{1}{R}\sum_{r=1}^{R}L_r}-1
$$

其中 $L_r$ 是 Rank $r$ 的有效专家路由分配数量，$R$ 是 Rank 数量。256 Token、Top-8 路由包含 $256\times8=2048$ 次专家分配。Collector 第四阶段改为维护窗口增量聚合量，新增样本只执行加法，过期样本执行减法，避免每次决策重新遍历全部历史样本。

### 3.3 硬件时延评价与候选搜索

`[evaluator.py](evaluator.py)` 根据专家 Token 数、活跃专家数量、Rank 工作量、跨 Rank 通信量、专家计算 profile 和迁移更新成本估计关键路径。`[optimizer.py](optimizer.py)` 从高负载 Rank 的热点专家和低负载 Rank 的低频专家中生成同层、等容量交换候选，并保留当前布局作为正式候选。

第四阶段以前的 `_pairs` 会构造最多 128×128 的专家对组合，并在候选评价中重复查询专家归属。当前实现限制候选预算，缓存专家到 Rank 的关系，仅对受影响专家和 Rank 增量更新评价特征。交换专家 $i,j$ 时，Rank A 和 Rank B 的负载更新为

$$
L_A'=L_A-L_i+L_j
$$

$$
L_B'=L_B-L_j+L_i
$$

实际迁移决策采用

$$
G(H)=H(T_{before}-T_{after})-T_{migration}-T_{decision}-T_{collection}
$$

当候选净收益不足、回本步数超过有效窗口或历史实测收益为负时，控制器保持当前布局。

### 3.4 Ascend Grouped MatMul 专家执行

`[grouped.py](grouped.py)` 将 Qwen4 的 `gate_up_proj` 和 `down_proj` 权重转换为 Ascend Grouped MatMul 所需布局。Token 按逻辑专家分组并排序，执行两次 `torch_npu.npu_grouped_matmul` 和一次 `torch_npu.npu_swiglu`，再按照原始位置恢复输出并应用 Top-K 路由权重。

独立层脚本同时保留 Python 逐专家参考路径。双 Rank 路径使用真实 HCCL Token Dispatch/Combine，将收到的 Token 交给本地专家执行后通过 Combine 恢复源 Rank 顺序。计算后端收益与专家布局收益分开测量。

### 3.5 批量 HCCL 专家迁移与恢复

专家权重迁移与每一步 Token Dispatch/Combine 是两个不同阶段。迁移需要交换 `gate_up_proj` 和 `down_proj` 的物理权重，修改逻辑专家到槽位的映射，并在安全点恢复原布局。

原有独立脚本使用同步 P2P `dist.send`/`dist.recv`，两组投影分别传输。第四阶段增加实验性批量路径，将两个投影拼接到一个 payload 中，以一次 `all_to_all_single` 完成双 Rank 交换，然后刷新槽位映射。该路径仍使用真实 HCCL，并在操作完成后执行同步。

实际测量显示，点对点路径迁移约 390–399 ms，批量路径迁移约 2.107–2.260 ms。两种测量都包含权重传输、映射更新和同步，结果来自同一独立层脚本。批量路径是独立实验后端，生产 vLLM-Ascend 的最终移动接口仍由 `[adapter.py](adapter.py)` 的 callback 边界承接。

### 3.6 真机反馈与历史布局复用

`[controller.py](controller.py)` 的 `record_outcome` 将当前布局、候选布局、实际前后耗时、迁移耗时、有效步数和实际净收益写入 JSONL。`[experience.py](experience.py)` 增加进程内缓存，减少重复文件读取。工作负载 key 加入 Top-K 路由指纹，避免只按 80:20 等总比例匹配布局。

首次遇到负载时，控制器执行有限候选搜索并通过 callback 完成实测迁移。实际收益为正时，布局及路由特征进入经验记录。相同当前映射和路由指纹再次出现时，直接复用正收益布局。历史负收益布局会被拒绝，避免重复迁移。当前 CPU 稳态复用平均约 0.375 ms，真实脚本中首次创建控制器并读取历史 JSONL 的复用决策约 1.2–3.9 ms。

## 4. 技术参考与开源实现

| 项目 | 参考机制 | 本项目具体采用 | 链接 |
|---|---|---|---|
| MoEving | 硬件时延感知评估、增量交换、有限预算搜索 | 采用增量候选评价和净收益筛选，Ascend 参数使用本机实测 | [论文](https://arxiv.org/abs/2612.37069) · [源码](https://github.com/myonie-git/moeving) |
| MoETuner | 专家计算和通信代价联合评价 | 将通信和计算关键路径纳入候选评分 | [论文](https://arxiv.org/abs/2502.06643) |
| FreeBalance | 迁移数量约束与迁移成本过滤 | 参考单次交换数量、回本周期和负收益过滤 | [论文](https://arxiv.org/abs/2608.14205) |
| vLLM | FusedMoE、EP 运行时和 EPLB 控制面 | 作为上游模型执行框架参考 | [源码](https://github.com/vllm-project/vllm) · [EP 文档](https://docs.vllm.ai/en/stable/serving/expert_parallel_deployment/) |
| vLLM-Ascend | Grouped MatMul、HCCL Dispatch/Combine、EPLB 移动面 | 复用 Ascend 算子和权重布局约定 | [源码](https://github.com/vllm-project/vllm-ascend) · [EPLB 文档](https://docs.vllm.ai/projects/ascend/en/latest/user_guide/feature_guide/expert_parallelism_load_balancer.html) |
| RecuRSInfer | RSI 调度、经验和性能回放 | 接入 L2-EPLB 控制器和 JSONL 真机反馈 | [源码](https://github.com/GML-Ascend/RecuRSInfer) |

昇腾侧只使用 Ascend 910C 实测数据，不使用 NVIDIA 标定数据。

## 5. 核心源码与实验程序

| 模块 | 文件 | 主要功能 |
|---|---|---|
| 模型配置 | [`config.py`](config.py) | 解析层数、专家数、Top-K、EP 和窗口配置 |
| 负载采集 | [`collector.py`](collector.py) | 窗口统计、阶段计时、守恒数据和增量聚合 |
| 专家映射 | [`placement.py`](placement.py) | 逻辑/物理映射、容量校验、交换和恢复 |
| 时延评价 | [`evaluator.py`](evaluator.py) | 计算、通信和迁移成本评估及增量评价 |
| 候选优化 | [`optimizer.py`](optimizer.py) | 有限预算热点/冷点交换搜索 |
| 动态决策 | [`controller.py`](controller.py) | 采集、历史复用、决策、迁移、恢复和反馈 |
| 迁移边界 | [`migration.py`](migration.py) | 在线 callback、内存后端和静态后端 |
| Ascend 适配 | [`adapter.py`](adapter.py) | placement tensor 和 `ascend_mapping_callback` |
| 经验管理 | [`experience.py`](experience.py) | JSONL 记录和进程内缓存 |
| 分组计算 | [`grouped.py`](grouped.py) | Grouped MatMul、SwiGLU 和 Token 恢复 |
| 独立层实验 | [`l2_eplb_moe_layer_phase2.py`](l2_eplb_moe_layer_phase2.py) | HCCL Dispatch/Combine、专家执行、迁移和恢复 |
| 单 Die 对照 | [`l2_eplb_grouped_single_bench.py`](l2_eplb_grouped_single_bench.py) | Python 与 Grouped MatMul 对照 |
| 第三阶段汇总 | [`phase3_summary.py`](phase3_summary.py) | JSON 展平为 CSV |
| 第四阶段决策 | [`phase4_decision_bench.py`](phase4_decision_bench.py) | 分解决策各阶段耗时 |
| 第四阶段窗口 | [`phase4_window_bench.py`](phase4_window_bench.py) | 64 步双 Rank 连续墙钟窗口 |
| 专项测试 | [`tests/test_l2_eplb_*.py`](../../../tests/) | L2-EPLB 单元测试 |

## 6. 实验方法与结果

### 6.1 Rank 负载偏斜改善

$$
\eta_{balance}=\frac{I_{before}-I_{after}}{I_{before}}\times100\%
$$

| 初始负载 | 调整前 Rank 负载 | 调整后 Rank 负载 | 调整前偏斜度 | 调整后偏斜度 | 改善率 |
|---|---:|---:|---:|---:|---:|
| 55:45 | 1128/920 | 987/1061 | 0.1016 | 0.0361 | 64.4% |
| 60:40 | 1232/816 | 1078/970 | 0.2031 | 0.0527 | 74.0% |
| 70:30 | 1432/616 | 1253/795 | 0.3984 | 0.2236 | 43.9% |
| 80:20 | 1640/408 | 1435/613 | 0.6016 | 0.4014 | 33.3% |

### 6.2 Grouped MatMul 对照

| Token | Python 参考 ms | Grouped MatMul ms | 观察加速 | 最大绝对误差 |
|---:|---:|---:|---:|---:|
| 256 | 20.9956 | 1.4746 | 14.24x | 0.0078125 |
| 1024 | 22.2847 | 2.9811 | 7.48x | 0.0078125 |
| 1024，第四阶段复测 | 21.0193 | 2.8979 | 7.25x | 0.0078125 |

这些数据比较计算后端，不能直接解释为专家重映射收益。

### 6.3 独立候选布局复测

| Token | 负载 | 默认 ms | 扫描最佳 ms | 扫描提升 | 独立复测 ms | 独立复测提升 |
|---:|---:|---:|---:|---:|---:|---:|
| 256 | 80:20 | 1.2046 | 1.0852 | 9.91% | 1.1419 | -1.69% |
| 1024 | 80:20 | 1.9989 | 1.8933 | 5.28% | 1.7960 | 10.19% |
| 4096 | 80:20 | 11.7979 | 10.1982 | 13.56% | 10.5758 | 7.49% |

扫描最佳结果是候选集合参考上限，独立复测结果用于判断稳定性。

### 6.4 决策开销

| 场景 | 平均 ms | P50 ms | P95 ms | 测量范围 |
|---|---:|---:|---:|---|
| 原始候选搜索 | 约 450–460 | 以历史记录为准 | 以历史记录为准 | 旧版 CPU 搜索路径 |
| 单层 CPU 冷决策 | 2.35 | 2.25 | 2.40 | 256 专家、预算 16 |
| 历史布局进程内复用 | 0.375 | 0.360 | 0.410 | 同一 Controller 重复决策 |
| 40 层 CPU 回放 | 2.92 | 2.71 | 5.60 | 40 层合计，不是单层平均 |

### 6.5 权重迁移方式

| Token | P2P 迁移 ms | 批量 HCCL 迁移 ms |
|---:|---:|---:|
| 1024 | 390.618 | 2.260 |
| 4096 | 399.256 | 2.107 |

P2P 和批量路径均包含投影权重传输、映射更新和同步。早期约 1 ms 记录来自不同的局部或小规模测量条件，本表只并列本阶段同一独立脚本的两种实际路径。

### 6.6 64 步连续窗口净收益

$$
T_{total}=T_{candidate}+T_{decision}+T_{migration}
$$

$$
G_{net}=T_{baseline}-T_{total}
$$

$$
\eta_{net}=\frac{G_{net}}{T_{baseline}}\times100\%
$$

| Token | 迁移方式 | 默认窗口 ms | 候选窗口 ms | 决策 ms | 迁移 ms | 冷启动净节省 ms | 冷启动净降低率 |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1024 | P2P | 217.787 | 211.415 | 6.004 | 390.618 | -390.250 | -179.1% |
| 1024 | 批量 HCCL | 227.826 | 229.918 | 5.689 | 2.260 | -10.042 | -4.41% |
| 4096 | P2P | 919.845 | 799.265 | 5.322 | 399.256 | -283.998 | -30.87% |
| 4096 | 批量 HCCL | 919.206 | 790.092 | 8.668 | 2.107 | **118.339** | **12.87%** |

4096 Token 批量 HCCL 场景的候选窗口本身减少 129.114 ms。扣除 8.668 ms 冷决策和 2.107 ms 迁移后，总优化窗口为 800.867 ms，较默认窗口净节省 118.339 ms。历史布局复用的实测净节省为 123.146 ms，净降低约 13.40%。1024 Token 批量场景仍为负收益，控制器将该实测结果写入经验并拒绝后续相同负收益迁移。

### 6.7 功能正确性与工程检查

| 检查项 | 结果 |
|---|---|
| HCCL Token Dispatch/Combine | 真实 EP2 独立层执行通过 |
| 专家权重交换与恢复 | 通过 |
| 批量 HCCL 交换 | 真实 EP2 执行通过 |
| Grouped MatMul 最大绝对误差 | 0.0078125 |
| 增量评价与完整评价一致性 | 通过 |
| 正收益历史布局复用 | 通过 |
| 负收益历史候选拒绝 | 通过 |
| 映射版本恢复 | 通过 |
| 全仓库测试 | 294 passed，2 skipped |
| `python tools/scope.py --check` | 230 个文件通过 |
| `git diff --check` | 通过 |
| 完整 Qwen4 HTTP 正确性 | 仍受 QSA vector-core 507035 阻塞 |

## 7. 工程成果汇总

| 工程优化内容 | 核心实现 | 实际验证效果 |
|---|---|---|
| 专家负载均衡 | 窗口统计、Rank 偏斜分析、动态映射 | 偏斜度降低 33.3%–74.0% |
| 分组专家计算 | Ascend Grouped MatMul 和 SwiGLU | 相对 Python 参考最高观察 14.24x |
| 硬件感知布局优化 | 时延、通信和迁移成本评价 | 独立候选复测最高稳定降低 10.19% |
| 低开销在线决策 | 有界搜索、增量评价、映射缓存 | 单层冷决策平均 2.35 ms |
| 历史经验复用 | 路由指纹、JSONL 反馈、内存缓存 | 稳态复用平均 0.375 ms |
| 专家权重迁移 | 批量 HCCL `all_to_all_single` | 本轮实测 2.107–2.260 ms |
| 连续窗口净收益 | 计入决策与迁移成本 | 4096 Token 净降低 12.87% |
| 历史布局复用收益 | 正收益保留、负收益拒绝 | 4096 Token 净降低约 13.40% |

## 8. 工程结论与范围说明

四阶段实现形成了从负载感知、硬件评价、候选布局、低开销决策、真实权重迁移到真机反馈复用的完整独立层工程链路。第一阶段证明 Rank 专家数量相同仍会产生显著负载偏斜，第二阶段将通信和迁移成本纳入决策，第三阶段建立了真实 Grouped MatMul 与 HCCL 回放路径，第四阶段消除了无界候选搜索并通过批量权重交换把 4096 Token 场景的局部布局收益转化为连续窗口净收益。

本报告中的 12.87% 和 13.40% 来自 Qwen4-35B-A3B 第 0 层真实专家权重、EP2、真实 HCCL、Grouped MatMul、80:20 受控路由和 64 步连续窗口。它们是独立 MoE 层结果，不能写成完整 Qwen4 端到端吞吐提升。完整模型运行时回调、原生 EPLB 正式对照和端到端吞吐仍保持未验证状态。

## 9. 复现方式

实验数据目录 `runs/l2-eplb/` 被 Git 忽略。模型路径、设备号和输出目录通过环境变量提供，模型权重、虚拟环境、CANN 文件和原始 Profiler 文件不提交。

```bash
cd "$RECURSINFER_ROOT"
export ASCEND_RT_VISIBLE_DEVICES=2,3
export RSI_MODEL=/path/to/Qwen4-35B-A3B

# 单 Die Python 与 Grouped 对照
python recursinfer/level2/eplb/l2_eplb_grouped_single_bench.py \
  --tokens 1024 --warmups 5 --repeats 20 \
  --output runs/l2-eplb/grouped_single_1024.json

# CPU 决策分解
python -m recursinfer.level2.eplb.phase4_decision_bench \
  --budget 16 --repeats 50 \
  --output runs/l2-eplb/phase4_decision_profile.json

# EP2 连续窗口，默认点对点权重交换
python -m torch.distributed.run --nproc_per_node=2 \
  recursinfer/level2/eplb/phase4_window_bench.py

# EP2 连续窗口，批量 HCCL 权重交换
export RSI_PHASE4_WEIGHT_EXCHANGE=batched
export RSI_MOE_TOKENS=4096
export RSI_PHASE4_WINDOW=64
python -m torch.distributed.run --nproc_per_node=2 \
  recursinfer/level2/eplb/phase4_window_bench.py

# 全套检查
python -m unittest discover -s tests
python tools/scope.py --check
git diff --check
```

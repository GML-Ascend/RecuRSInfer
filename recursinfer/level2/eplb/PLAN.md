# 基于实测时延与迁移成本的 MoE 专家动态负载均衡优化

## 1. 项目摘要

针对 Qwen4-35B-A3B 在专家并行推理中出现的专家激活偏斜、Rank 间执行时间不一致和同步等待问题，计划在 RecuRSInfer 的 L2-EPLB 目录实现轻量化的动态专家负载均衡方案。模块以 vLLM/vLLM-Ascend 已提供的专家负载统计和 EPLB 映射状态为数据入口，利用滑动窗口识别持续失衡的 MoE 层，基于 Ascend 910C 双 Die 的实测计算与通信耗时评估候选布局，计算专家交换的迁移成本与预期收益，并将通过真机回放验证后的映射写入运行时策略和经验记录。

两天周期内优先打通单模型、少量目标层、有限交换候选的完整链路。文档中的功能、接口和指标均属于实施计划，当前主分支尚未完成 L2-EPLB 功能接入，也没有将下述目标写成已获得的实验结果。

## 2. 优化目标与模块定位

Qwen4-35B-A3B 的当前项目记录包含 40 个 MoE 层、每层 256 个路由专家、每个 Token 选择 8 个专家，隐藏维度为 2048，专家中间维度为 512。DP=2、EP=2 时，注意力相关状态按 DP 组织，MoE 专家按 EP 分片。某一层的 Token 路由如果集中到少数专家或少数 Rank，Dispatch、专家计算和 Combine 的尾部时间会由最慢 Rank 决定，其他 Rank 需要等待该 Rank 完成。只按 Token 数量做均衡无法覆盖通信路径、算子形状、设备执行效率和阶段重叠对时延的影响，因此候选布局需要用目标设备实测数据进行评价。

L2-EPLB 负责运行期间的负载分析、失衡层定位、候选映射生成、时延与迁移净收益计算、重映射触发和回退记录。L1-DIST 提供 DP/EP 拓扑、初始专家分片和通信域信息。CORE-ENGINE 负责把经过验收的决策作用到推理引擎，并维护启动参数和运行状态。CORE-REPLAY 提供统一请求、时间戳、吞吐、TTFT、TPOT 和正确性结果。CORE-LEARN 保存已验证的负载特征、映射版本和收益结果，用于相似负载下的候选复用。上述跨目录接口当前尚未建立，第一阶段先以组件内数据结构和文件记录验证决策逻辑，再由接口主责完成运行时接入。

## 3. 技术实施方案

### 3.1 专家负载采集与瓶颈定位

模块优先读取 vLLM EPLB 的 `expert_load_pass` 和滑动窗口统计。vLLM 0.30.0 的 EPLB 状态将负载定义为每个物理专家处理的 Token 数，并维护逻辑专家到物理专家的映射。vLLM-Ascend 0.30.0 在 `AscendEplbState` 中扩展了 Ascend 路由表刷新、负载采样状态和异步 EPLB 生命周期。计划在适配层把每个目标层的专家命中数、Rank 聚合负载、当前映射版本和服务步时间整理为统一记录。

采样采用固定窗口和最小样本门槛。每个窗口保存层级专家命中数、Rank 负载、最慢 Rank 的 MoE 阶段耗时和跨 Rank 通信耗时。负载偏斜度定义为 `I = max(load_rank) / mean(load_rank) - 1`。模块先用默认布局采样确定目标失衡层，固定目标层集合后再进行布局对比，避免在不同策略之间改变评价对象。Profiler 只用于定位计时来源，正式吞吐和时延测试关闭 Profiler，并保留策略自身产生的采集、决策和迁移开销。

### 3.2 时延感知的专家布局评估

候选布局的评价由计算、通信和关键路径三部分组成。对每个目标层，根据采样得到的专家 Token 数、活跃专家数量、专家所在 Rank 和目标设备的实测表，估算 Dispatch、Expert Computation 和 Combine 的完成时间，并取该层最慢 Rank 的完成时间作为层级关键路径。跨设备通信量以实际路由行数和每行字节数计算，通信标定数据由 Ascend 910C 双 Die 的目标 EP 通信路径实测获得。

布局评分使用有效窗口内的预计累计收益。对一个候选映射，定义

`NetGain = H × (T_before - T_after) - C_migration - C_decision`

其中 `H` 是预计映射有效的执行步数，`T_before` 和 `T_after` 是调整前后的单步关键路径耗时，`C_migration` 是专家权重搬运、同步和映射更新的实际或标定耗时，`C_decision` 是采集与搜索带来的额外开销。只有 `NetGain > 0` 且输出正确性与容量约束通过时，候选才进入运行时执行队列。该评价方式借鉴 MoEving 的硬件时延感知思想，并使用 Ascend 实测数据替换其 GPU 标定参数。

### 3.3 候选映射搜索与交换约束

初始布局以 L1-DIST 提供的物理专家映射为基线。对每个持续失衡层，候选生成器从高负载 Rank 选取高命中专家，从低负载 Rank 选取低命中专家，优先构造一对一交换。候选必须满足专家容量、Rank 范围、逻辑专家唯一性、通信域一致性和映射可恢复性约束。

搜索过程采用增量评估。每次交换先调用等价于 `peek_swap` 的无副作用定价，筛选出预计降低关键路径的候选，再调用等价于 `apply_swap` 的临时状态更新计算组合收益，验收通过后生成不可变映射版本。候选评分同时考虑目标层最慢 Rank、通信行数、专家计算负载和迁移字节数，保留默认布局作为可回退基线。历史上已验证的映射可以作为搜索起点，但必须在当前窗口重新验算，避免复用已经失效的布局。

### 3.4 运行时执行、恢复与 RSI 反馈

运行时执行需要选择请求批次排空或后端允许的安全同步点，先确认所有参与 Rank 看到相同的候选版本和目标层集合，再触发专家权重交换与物理映射更新。执行前记录原映射、候选映射、专家权重字节数、预计迁移耗时和回退点。执行后核对各 Rank 的映射哈希、物理专家容量、服务状态和输出正确性。任何 Rank 超时、映射不一致、服务错误或收益低于迁移成本时，恢复原映射并记录失败原因。

vLLM-Ascend 0.30.0 已有 Ascend EPLB 状态和异步生命周期管理，但当前仓库没有验证自定义专家映射注入、指定层交换、权重迁移完成事件和原映射恢复的稳定入口。两天实施中先完成这些入口的可用性探查和最小适配。若后端只能通过启动期静态映射生效，则首阶段将把候选映射验证限定在新服务实例，并把在线交换保留为后续接口任务。该限制会在真机报告中明确记录。

候选运行结果通过 CORE-REPLAY 记录，并在配对回放确认收益后写入 CORE-LEARN，供下一轮候选初始化和相似负载复用。

```mermaid
flowchart LR
    A[默认布局采样] --> B[专家与 Rank 负载统计]
    B --> C[识别持续失衡层]
    C --> D[生成有限交换候选]
    D --> E[时延与通信估算]
    E --> F[计算迁移净收益]
    F -->|收益为正且约束通过| G[安全时点执行重映射]
    F -->|收益不足或约束失败| H[保留当前映射]
    G --> I[真机配对回放]
    I --> J[更新映射与经验记录]
    J --> B
    G --> K[一致性校验与失败恢复]
```

## 4. 两天实施计划

| 时间 | 具体工作 | 阶段交付物 |
|---|---|---|
| 第一天上午 | 核验 Qwen4 运行环境、910C 双 Die EP 拓扑和 DP2-EP2 配置，确认 vLLM/vLLM-Ascend 版本，定位专家负载统计、映射读取和映射更新入口，采集默认布局样本。 | 环境核验记录、负载字段说明、默认映射快照 |
| 第一天下午 | 完成窗口统计、失衡层定位、目标专家筛选、有限交换候选生成、Ascend 计算与通信查表、迁移成本估算和候选排序。 | 负载热力图、候选映射清单、候选评分记录 |
| 第二天上午 | 将候选映射接入运行时可用入口，验证 Rank 间版本一致性、专家交换、映射恢复和输出正确性。若在线入口不可用，完成静态新实例验证并记录阻塞接口。 | 重映射执行记录、恢复记录、正确性结果 |
| 第二天下午 | 对默认布局、后端原生 EPLB 和 RecuRSInfer 候选策略执行配对回放，统计迁移开销和性能指标，整理阶段性报告。 | 对比报告、热力图、迁移成本统计、后续接口清单 |

## 5. 实验验证方案

仓库现有运行指南记录的可复现实验基线是两张 64 GiB Ascend 910B3、CANN 9.2.1、Python 3.12、vLLM 0.30.0、vLLM-Ascend 0.30.0 和双卡张量并行。分布式模块记录的 Qwen4 目标环境是 HiDevLab 单卡 A3 的两个 davinci 设备，设备级别为 Ascend 910C，单设备 HBM 64 GiB，并已验证 DP2-EP2 的启动和精度闸门。两处记录的硬件和模型基线不同，正式测试前以实际分配的 910C 设备、镜像版本和 Qwen4 模型目录为准。

| 实验配置 | 计划参数 |
|---|---|
| 模型 | Qwen4-35B-A3B，BF16，256 专家，top-8，40 个 MoE 层 |
| 硬件 | Ascend 910C 单卡双 Die，两个可见 davinci 设备 |
| 推理框架 | 以目标环境实际安装的 vLLM / vLLM-Ascend 版本为准，优先核对仓库记录的 0.30.0 组合 |
| 并行策略 | DP=2，EP=2，TP=1 |
| 并发数量 | 16 |
| 负载 | 4096 输入 / 256 输出，1024 输入 / 1024 输出，中文问答、代码、数学和混合请求 |
| 对照组 | 默认专家布局，后端原生 EPLB，RecuRSInfer 时延与迁移成本感知策略 |
| 重复次数 | 每种负载每组 3 轮，使用相同请求集合和到达时间表 |

正式测试统一执行预热，关闭 Profiler，保持相同模型权重、生成参数、图模式、KV 配置、请求到达时间、并行配置和调度器设置。记录输出吞吐量、TTFT P95、TPOT P95、最慢 Rank 的目标层耗时、Rank 负载偏斜度、专家迁移次数、迁移耗时和输出正确率。策略选择负载与最终验收负载分开，避免使用同一批数据决定映射并报告收益。

## 6. 阶段性验收指标

| 验收项目 | 计算方式与计划目标 |
|---|---|
| 功能完整性 | 完成专家负载采集、候选映射生成、在线交换或可复现的安全时点交换、映射恢复和一致性校验，输出正确率不低于默认布局基线 |
| 专家负载均衡 | `I = max(load_rank) / mean(load_rank) - 1`，`R_balance = (I_before - I_after) / I_before × 100%`，目标失衡层相对默认布局降低 10% 以上 |
| 专家执行效率 | 目标失衡层最慢 Rank 的平均执行耗时相对默认布局降低 5% 以上 |
| 端到端推理性能 | `R_throughput = (Throughput_after / Throughput_before - 1) × 100%`，计入采集、决策和迁移开销后，至少一种测试负载相对默认布局提升 3% 以上，同时报告相对原生 EPLB 的收益 |

目标失衡层在默认布局采样阶段确定，并在三组对照的配对回放中保持一致。若在线映射入口、权重迁移事件或 Ascend 双 Die 资源条件无法满足，报告中分别标记接口未确认、功能未完成或实验未执行，阶段目标不转写为已实现结果。

## 7. 预计收益与阶段交付

计划通过实际路由负载和设备执行耗时识别持续失衡层，减少仅按 Token 数量均衡造成的错误布局选择。通过有限交换、增量定价和迁移净收益门控控制搜索与迁移开销，在映射有效窗口足够长时降低最慢 Rank 的等待时间。通过映射版本、负载特征和回放结果的经验记录，减少相似负载下的重复搜索。

阶段交付物包括组件计划书、负载与候选映射记录、时延和迁移成本统计、专家负载热力图、运行时一致性与恢复记录，以及三组策略的配对回放报告。

## 8. 技术参考与实现来源

| 参考名称 | 核查到的机制 | 具体源码或资料 | 本项目采用方式 |
|---|---|---|---|
| MoEving | `RoutedStepTrace` 表示逐层路由，`Platform` 评估布局时延，`peek_swap/apply_swap` 计算增量交换收益，`ResourceDirectedCandidates` 和 `global_swap_search` 生成候选，`Controller` 按负载分布漂移触发刷新 | [evaluator/lowering.py](https://github.com/myonie-git/moeving/blob/main/src/moeving/evaluator/lowering.py)、[evaluator/platform.py](https://github.com/myonie-git/moeving/blob/main/src/moeving/evaluator/platform.py)、[evaluator/incremental.py](https://github.com/myonie-git/moeving/blob/main/src/moeving/evaluator/incremental.py)、[optimizer/moves_resource.py](https://github.com/myonie-git/moeving/blob/main/src/moeving/optimizer/moves_resource.py)、[optimizer/baselines/global_swap.py](https://github.com/myonie-git/moeving/blob/main/src/moeving/optimizer/baselines/global_swap.py)、[runtime/controller.py](https://github.com/myonie-git/moeving/blob/main/src/moeving/runtime/controller.py) | 采用路由窗口、硬件时延感知评分、有限候选交换和漂移触发思想，使用 Ascend 实测查表替换 GPU 标定模型 |
| MoEving 论文 | 专家布局的最优点由计算与通信交互决定，且会随服务负载漂移 | [Beyond Token Balance](https://arxiv.org/abs/2612.37069) | 用于确定评价目标和刷新条件 |
| MoETuner | 联合考虑专家 Token 负载、跨设备通信和计算代价，并利用层间路由依赖 | [MoETuner](https://arxiv.org/abs/2502.06643) | 用于完善候选评分中的通信与计算项，初期不引入 ILP 求解器 |
| FreeBalance | 用残余工作量预测提前安排迁移，并用成本模型限制单次交换数量 | [FreeBalance](https://arxiv.org/abs/2608.14205) | 采用交换数量和迁移成本约束，预测式提前迁移留待后续接口具备后验证 |
| vLLM 0.30.0 | EPLB 状态维护物理专家负载、逻辑到物理映射和专家滑动窗口 | [EPLB state](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/distributed/eplb/eplb_state.py)、[GPU model runner](https://github.com/vllm-project/vllm/blob/v0.30.0/vllm/v1/worker/gpu_model_runner.py) | 作为负载字段和映射状态的上游能力来源 |
| vLLM-Ascend 0.30.0 | `AscendEplbState` 扩展 Ascend 路由表刷新、负载采样和异步 EPLB 生命周期，并在平台配置中校验 EPLB 约束 | [Ascend EPLB state](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/vllm_ascend/distributed/eplb/eplb_state.py)、[Ascend platform](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/vllm_ascend/platform.py)、[Ascend worker](https://github.com/vllm-project/vllm-ascend/blob/v0.30.0/vllm_ascend/worker/worker.py) | 复用后端已有统计、状态和生命周期，新增 L2-EPLB 的候选选择、净收益判断、版本校验和反馈记录 |
| vLLM-Ascend EPLB 文档 | 提供后端 EPLB 配置和专家并行负载均衡使用说明 | [Expert Parallelism Load Balancer](https://docs.vllm.ai/projects/ascend/en/main/user_guide/feature_guide/expert_parallelism_load_balancer.html) | 用于真机启动参数和版本差异核对 |

本计划不把后端已经具备的负载统计、基础 EPLB 维护或映射状态管理计入 L2-EPLB 的新增成果。新增部分集中在基于实测时延的布局决策、交换候选筛选、迁移净收益门控、运行时一致性校验和 RecuRSInfer 反馈记录。

# 组件分工

按**改动对象和生效时机**选目录。Level 0 交付算子，Level 1 在服务启动时确定配置，Level 2 在服务运行期间做决策，Level 3 单独验证一个新想法。一个优化可以拆成几项独立工作。例如，改变 KV 页大小由 L1-KV 负责，预测何时释放由 L2-KV 负责，决定让哪条请求进入由 L2-SCHED 负责。

每行指定一位主责，协作者在对应任务里列出。以 `/` 结尾的路径包含整个目录，`*` 表示通配。组件自己的说明和测试可放在本目录，新增的集中测试按表内前缀命名。

## Level 0 · 算子与框架对接

| 编号 | 模块 | 负责人 | 文件范围 | 交付与边界 |
|---|---|---|---|---|
| L0-OP | [单算子](../recursinfer/level0/operators/) |  | `recursinfer/level0/operators/` `tests/test_l0_op_*.py` | 预留。按输入形状对接普通算子，提供精度、耗时和工作区记录。 |
| L0-SK | [SuperKernel](../recursinfer/level0/superkernel/) |  | `recursinfer/level0/superkernel/` `tests/test_l0_sk_*.py` | 预留。负责融合边界和制品适配，交给图执行组接入。 |
| L0-MC2 | [MC²](../recursinfer/level0/mc2/) |  | `recursinfer/level0/mc2/` `tests/test_l0_mc2_*.py` | 预留。验证计算通信融合算子，沿用分布式组提供的通信域。 |
| L0-QUEUE | [任务与回执](../recursinfer/level0/bridge/queue.py) |  | `recursinfer/level0/bridge/` `tests/test_exchange.py` `tests/test_l0_queue_*.py` | 已接入。热点排序、任务发布、接收与校验。队列不安装或执行候选代码。 |
| L0-VERIFY | [采样与服务验收](OPERATOR.md) |  | `recursinfer/operator_*.py` `recursinfer/capture.py` `recursinfer/check_exchange.py` `recursinfer/exchange.py` `recursinfer/acceptance.py` `tests/test_operator_graph.py` `tests/test_l0_verify_*.py` `examples/operator-summary.json` `docs/OPERATOR.md` | 已接入。采集图执行证据，核对部署版本，关闭 Profiler 做端到端配对回放。 |

外部算子实现仍在算子侧维护。本仓库负责适配和验收。双方通过 [operator-queue 文件协议](OPERATOR.md)交接，运行结果不提交到源码目录。

## Level 1 · 启动时配置

这些改动按新服务实例验收。记录启动参数和实际生效值，回退时使用原配置重新启动。

| 编号 | 模块 | 负责人 | 文件范围 | 交付与边界 |
|---|---|---|---|---|
| L1-KV | [KV 布局与 PagedAttention](../recursinfer/level1/kv/) | 卢恩同 | `recursinfer/level1/kv/` `tests/test_l1_kv_*.py` | 已有块计数和容量覆盖校验。页大小、块表布局、注意力后端选型在这里扩展。 |
| L1-RT | [Runtime](../recursinfer/level1/runtime/) |  | `recursinfer/level1/runtime/` `recursinfer/runtime.py` `tests/test_runtime.py` `tests/test_l1_rt_*.py` | 已有进程启停和环境组装。负责初始化、服务就绪、退出与资源释放。 |
| L1-GRAPH | [图执行与 GE](../recursinfer/level1/graph/) |  | `recursinfer/level1/graph/` `recursinfer/graph.py` `tests/test_l1_graph_*.py` | 已有解码图配置与回放证据校验。GE 编译、图切分和图复用待接入。 |
| L1-QUANT | [量化](../recursinfer/level1/quantization/) |  | `recursinfer/level1/quantization/` `tests/test_l1_quant_*.py` | 预留。管理权重格式、精度配置、加载与回退，底层算子需求交给 L0。 |
| L1-DIST | [分布式策略](../recursinfer/level1/distributed/) |  | `recursinfer/level1/distributed/` `tests/test_l1_dist_*.py` `docs/patches/` | 已有双卡拓扑检查。并行度、分片和通信域在启动时确定。 |

## Level 2 · 运行时决策

以当前服务已经具备的能力为上限。需记录状态、动作、生效时点和回退条件。引擎内策略可在请求排空后切换，调度器每步可重新计算准入。下列预留方向尚未证明可在当前后端热切换。

| 编号 | 模块 | 负责人 | 文件范围 | 交付与边界 |
|---|---|---|---|---|
| L2-KV | [在线 KV 管理](../recursinfer/level2/kv/) | 卢恩同 | `recursinfer/level2/kv/` `tests/test_l2_kv_*.py` | 已有剩余长度、释放时机和峰值估算。负责容量建议与保留策略，不改物理页格式。 |
| L2-SCHED | [请求处理与调度](../recursinfer/level2/scheduling/) |  | `recursinfer/level2/scheduling/` `recursinfer/feedback.py` `tests/test_feedback.py` `tests/test_l2_sched_*.py` | 已有排序、准入、合批和等待决策。向引擎适配层返回动作，不直接分配 KV 块。 |
| L2-STREAM | [多流重叠](../recursinfer/level2/streams/) |  | `recursinfer/level2/streams/` `tests/test_l2_stream_*.py` `tools/graph_memory_report.py` `docs/L2_STREAM_BASELINE_2026-12-28.md` `docs/L2_STREAM_DEV_2026-12-29.md` `docs/L2_STREAM_EXP_2026-12-30.md` | 预留。安排已有流之间的依赖、同步和重叠时机。 |
| L2-COMM | [FlashComm](../recursinfer/level2/flashcomm/) |  | `recursinfer/level2/flashcomm/` `tests/test_l2_comm_*.py` | 预留。在已准备好的通信路径之间选择，保证各参与进程采用一致动作。 |
| L2-SPEC | [投机解码](../recursinfer/level2/speculative/) |  | `recursinfer/level2/speculative/` `tests/test_l2_spec_*.py` | 预留。在已有验证路径支持的范围内调整草稿长度或停用投机。 |
| L2-EPLB | [专家负载均衡](../recursinfer/level2/eplb/) |  | `recursinfer/level2/eplb/` `tests/test_l2_eplb_*.py` | 预留。采集专家负载，提出重映射方案，核算迁移开销。 |

## Level 3 · 单点实验

每个新特性单独增加一行，使用独立子目录和测试前缀。按[实验模板](../recursinfer/level3/README.md)记录基线、唯一改动、验证结果和准备移交的模块。实验不随默认服务加载。

| 编号 | 模块 | 负责人 | 文件范围 | 交付与边界 |
|---|---|---|---|---|
| L3-01 | [块内细粒度前缀复用与 DP 前缀路由](../recursinfer/level3/prefix_reuse/) | 卢恩同 | `recursinfer/level3/prefix_reuse/` `tests/test_l3_01_*.py` | 已完成 910C 8-Die（GLM-5.3-Flash / Qwen4-35B-A3B）端到端验证，核心策略已分别移交 L1-KV / L2-KV。 |

## 公共接口与验收

这些文件也有独立主责。组件变更优先落在自己的目录。确需修改公共接口时，先约定字段和兼容方式，由接口主责合入，受影响模块一起评审。

| 编号 | 模块 | 负责人 | 文件范围 | 交付与边界 |
|---|---|---|---|---|
| CORE-ENGINE | 引擎接入 |  | `serve.sh` `recursinfer/stage_qwen4.py` `recursinfer/scheduler.py` `recursinfer/utility.py` `tests/test_scheduler.py` `tests/test_utility.py` | 组装启动参数，读取引擎状态，把策略动作写回 vLLM，维护兼容入口。 |
| CORE-LEARN | [经验学习](EXPERIENCE.md) |  | `recursinfer/experience.py` `recursinfer/experience_*.py` `recursinfer/optimize.py` `recursinfer/decode.py` `tests/test_experience.py` `docs/EXPERIENCE.md` `examples/experience.json` `examples/locked.json` `examples/decode.json` | 管理候选空间、实验编排、历史经验、策略冻结和独立验收。 |
| CORE-REPLAY | [回放与度量](RUNNING.md) |  | `recursinfer/replay.py` `recursinfer/probe.py` `recursinfer/records.py` `recursinfer/observations.py` `recursinfer/warmup.py` `tests/test_warmup.py` `docs/RUNNING.md` `examples/benchmark.json` | 统一请求、时间戳、指标和回执格式，维护原生对照。 |
| CORE-REPO | 仓库与报告 |  | `README.md` `LICENSE` `.gitignore` `.gitattributes` `requirements.txt` `docs/TEAM.md` `docs/figures/` `docs/RSI_QWEN4_*.md` `recursinfer/__*.py` `recursinfer/level*/__init__.py` `recursinfer/level3/README.md` `recursinfer/render.py` `recursinfer/templates/` `tests/test_repository.py` `tests/test_scope.py` `tests/test_qwen4_lightning_patch.py` `tools/__init__.py` `tools/scope.py` `tools/patch_qwen4_lightning_metadata.py` | 维护目录分工、测试入口、依赖和报告。 |

## 跨组协作

- **KV**。L1-KV 提供块布局和总容量，L2-KV 从运行状态估算可用量与峰值，L2-SCHED 据此决定准入。当前没有在请求运行中替换物理 KV 布局的能力。
- **通信**。L0-MC2 提供算子，L1-DIST 建立通信域，L2-COMM 选择路径，L2-STREAM 决定同步时机。若切换需要重建图，就把构图部分交给 L1-GRAPH。
- **投机解码与 EPLB**。加载草稿模型或创建新的专家分片交给 L1。只有在现有服务中能够生效、验证并回退的动作归 L2。

例如，修改 KV 峰值估算时，只需改 `recursinfer/level2/kv/capacity.py` 和对应测试。只要返回的 `sizes`、`cap`、`guard` 字段不变，调度组可同时在 `admission.py` 中修改排队策略。

## 查找负责模块

在仓库根目录运行以下命令。检查工具直接读取本表，不另存一份名单。负责人留空不影响路径检查。

```bash
python tools/scope.py recursinfer/level2/kv/capacity.py recursinfer/scheduler.py
python tools/scope.py --check
python -m unittest discover -s tests
```

并行实验使用各自的输出目录、端口和空闲设备。回放在 `runs/<模块>/<实验名>/` 下落盘，算子协议联调使用独立的 `--queue` 路径。实验记录不写入其他组的示例文件。

# L2-EPLB

本目录实现基于实际路由负载、设备时延查表和迁移成本的专家布局控制器。默认行为保持关闭，只有显式创建 `EplbConfig(enabled=True)` 并在 vLLM-Ascend worker 侧注入迁移回调后才会产生布局动作。

## 运行时路径

vLLM-Ascend 的调用链在当前参考源码中是 `AscendEPLBController`、`AscendEplbState.record_load`、`AscendEplbState.rearrange`、权重 communicator、`update_mapping` 和 `refresh_expert_replica_routing_table`。RecuRSInfer 侧的 `EplbController` 不绕过这条链路。它收集算子已经产生的逻辑/物理专家计数，在请求排空后的安全点生成候选，并要求注入的 callback 返回 `MigrationResult` 才提交新布局。

**协作**　通信域和初始专家分片由 L1-DIST 提供。只有可在线执行的重映射归本目录。

**技术方案**　[基于实测时延与迁移成本的 MoE 专家动态负载均衡优化](PLAN.md)

**第二阶段任务书**　[硬件时延与净收益优化任务书](PLAN_PHASE2.md)

**第二阶段报告**　[硬件时延与净收益优化报告](REPORT_PHASE2.md)

**第三阶段报告**　[真实 Grouped MatMul、候选布局和硬件反馈工程报告](REPORT_PHASE3.md)

**第四阶段报告**　[低开销在线决策与历史布局复用工程报告](REPORT_PHASE4.md)

**完整工程报告**　[基于实测时延与迁移成本的 MoE 专家动态负载均衡](REPORT.md)

`update_mapping` 单独修改字典或 JSON 不被视为在线迁移成功。当前 vLLM-Ascend 版本若没有项目补丁提供的 `apply_expert_placement` hook，`ascend_mapping_callback` 会明确报错。此时只能使用静态 placement snapshot 重启验证，不能把静态重载标记为在线交换。

## 文件

- `config.py` 从 Qwen4 配置或环境变量读取层数、专家数、Top-K、EP 和搜索窗口。
- `collector.py` 低频记录 Layer、Rank、逻辑/物理专家计数、阶段和算子计时，并执行窗口守恒统计。
- `placement.py` 校验 `physical_to_logical_map`、Rank 容量、交换和快照读写。
- `evaluator.py` 用实测桶模型估算专家计算、跨 Rank 通信、关键路径和迁移成本。
- `optimizer.py` 在固定容量下执行有界热点/冷点交换搜索。
- `controller.py` 串联采集、决策、迁移、回退和 JSONL 经验记录。
- `migration.py` 区分真实在线 callback、内存测试后端和静态重载后端。
- `profiler.py` 优先使用 `torch.npu.Event`，缺少 NPU 时明确标记为 host timing。
- `grouped.py` 提供基于 Ascend `npu_grouped_matmul` 的独立层专家执行路径，`phase3_summary.py` 将真机 JSON 展平为可复核 CSV。
- `phase4_decision_bench.py` 分解在线决策各阶段耗时，`phase4_window_bench.py` 在双 Rank 空闲时执行连续窗口墙钟复测。

## Qwen4 配置

Qwen4-35B-A3B 本地配置实际读取到 40 个 MoE 层、256 个路由专家、Top-K 8、hidden size 2048、MoE intermediate size 512。典型初始化如下：

```python
import json
import os
from pathlib import Path
from recursinfer.level2.eplb import EplbConfig, EplbController

config = EplbConfig.from_model_config(
    json.load(open(Path(os.environ["QWEN4_MODEL"]) / "config.json")),
    ep_size=2, dp_size=2, tp_size=1, enabled=True,
)
controller = EplbController(config, run_dir="runs/l2-eplb")
```

## 静态 placement 重载

静态模式只在新 vLLM 进程启动时读取布局。生成快照并启动服务：

```bash
PYTHONPATH=. python - <<'PY'
from recursinfer.level2.eplb import Placement
Placement.round_robin(40, 256, 2).write_snapshot("runs/l2-eplb/default-placement.json")
PY
export RSI_EPLB_PLACEMENT_PATH="$PWD/runs/l2-eplb/default-placement.json"
export RSI_EPLB_MODE=static
./serve.sh
```

`serve.sh` 只有在设置 `RSI_EPLB_PLACEMENT_PATH` 时才向 vLLM 传递 `--additional-config`，关闭该变量不会改变原有启动参数。动态在线交换必须由真机 worker 注入 communicator-backed callback，并在所有 EP Rank 的请求排空/同步点调用 `apply_candidate(..., safe_point=True)`。

## 真机数据和验收

真机运行应把 `environment.json`、三组 placement/迁移/决策日志、`performance_summary.csv` 和 `accuracy_summary.json` 放在 `runs/l2-eplb/`。本阶段已在 Ascend 910C 物理设备 2、3 上完成独立 MoE 层 HCCL 权重交换、映射恢复和性能采样。完整 Qwen4 HTTP 请求仍受 QSA 自定义核的 Ascend 507035 vector-core 错误影响，因此没有将独立层结果写成完整模型吞吐收益。CPU 侧测试只验证布局合法性、守恒、搜索、迁移成本和恢复语义。

**阶段报告**　[基于实测时延与迁移成本的 MoE 专家动态负载均衡工程阶段报告](REPORT.md)

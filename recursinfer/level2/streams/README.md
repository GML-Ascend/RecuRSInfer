# 多流依赖和通信重叠

[L2-STREAM 分工](../../../docs/TEAM.md) · [时间线](timeline.py) · [执行顺序](schedule.py)

## 复核设备时间线

在仓库根目录运行。输入是从 MindStudio Insight 的 Ascend Hardware 切片导出的 CSV 或
CSV.GZ，每个文件对应一个 Rank。需要列 `start_ns,duration_ns,stream,name,type`，
分别对应整型起始时间、时长、流编号、任务名和 Task Type。每次调用指定一个阶段和窗口，
用 `--rank-file` 逐一提供文件。输出为每个 Rank 一条的 JSON 数组。

```bash
python -m recursinfer.level2.streams.timeline --phase decode --window b64 \
  --rank-file 0 "$RANK0_CSV" --rank-file 1 "$RANK1_CSV" \
  --output runs/l2-stream/b64/overlap.json
python -m unittest discover -s tests -p 'test_l2_stream_*.py' -v
```

默认统计整个文件。可用 `--start`、`--end` 传入同一时钟域下的纳秒时间戳，窗口左闭右开。
若各 Rank 窗口不同，分别运行。阶段由调用方依据调度记录标注，不从内核名猜测。

- `communication_ns` 是窗口内 COMMUNICATION 区间并集的时长。计算仅计 AI_CORE、
  AI_VECTOR_CORE、MIX_AIC 和 MIX_AIV。等待、事件和搬运排除。
- `covered_ns` 统计至少有一对不同流的通信和计算同时活跃的时长。重复、嵌套、并行区间仅计一次。
  `exposed_ns` 为通信总时长扣除覆盖部分。`overlap` 为覆盖时长除以通信时长，无分母时为 `null`。
- 部分导出只有 AI_CPU 上的 allreduceAicpuKernel、allgatherAicpuKernel。
  默认仅计数到 `aicpu_collectives`。可单独加 `--include-aicpu` 估算其区间，
  其中可能包含调度开销，应与默认统计分开报告。
- 跨 Rank 汇总可用覆盖时长之和除以通信时长之和。重叠率无法直接换算成端到端加速比。

## 单流与多流对照

```python
from recursinfer.level2.streams.schedule import Executor, Task

tasks = [Task("local"), Task("exchange", stream="aux"), Task("merge", ("local", "exchange"))]
for streams in [("main",), ("main", "aux")]:
    Executor(streams).step(tasks, print)
```

`print` 演示后端接收到的动作。只有主流时依次运行 local、exchange、merge。
辅助流可用时，主流先记录输入就绪事件，辅助流等待后执行 exchange，主流可同时运行 local。
主流等待 exchange 完成才执行 merge，最后汇合所有辅助流。任务名须唯一，所有数据依赖显式传入。
未知依赖和循环在提交前报错，任一流缺失时整步串行。

调用方每个引擎串行复用一个 Executor，将 `submit(Action)` 映射到已有流上的 run、record、wait。
每步使用独立事件，在消费完成前保持事件及张量有效。中途提交异常会阻止下一步，
由引擎处理失败的请求，在安全边界调用 `recover(synchronize)` 排空已提交的操作。
同步失败时保持阻塞，成功后后续步骤在主流执行，已提交的任务不会自动重试。

[模拟执行测试](../../../tests/test_l2_stream_schedule.py)和[区间测试](../../../tests/test_l2_stream_timeline.py)
无需 NPU。实际流由 L1-RT 提供，通信路径由 L2-COMM 选择，图重捕获由 L1-GRAPH 负责。
设备端正确性和吞吐、时延收益需在同一负载下另做串行对照。

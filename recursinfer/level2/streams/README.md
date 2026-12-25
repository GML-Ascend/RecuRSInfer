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
  AI_VECTOR_CORE、MIX_AIC 和 MIX_AIV。排除等待、事件和搬运，包括标成向量核的 TensorMove。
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

## 接入已有 NPU 流

[DeviceExecutor](device.py) 在已有流上调用无参数函数。下面沿用上例的 tasks。
调用方在 main 上准备好输入，提供同一设备上的两个独立流，保存回调使用的张量和输出。

```python
from recursinfer.level2.streams.device import DeviceExecutor

runner = DeviceExecutor({"main": main, "aux": aux})
ops = {"local": local, "exchange": exchange, "merge": merge}
events = runner.step(tasks, ops)
main.synchronize()  # 仅用于独立测试的计时与结果检查
```

回调必须在当前流上提交操作。若通信库使用内部流，回调返回前须将完成依赖接回当前流。
调用方保留 events 和张量直到主流完成汇合。多 Rank 集合通信顺序须一致。发生异常时，
由调用方先处理各 Rank 的通信故障，再在安全边界调用 `runner.recover()`，同步成功才可继续。
执行器不会创建流、重启通信组或更换计算图。

串行对照只传 `{"main": main}`。主流提交的通信仍可能使用 HCCL 内部流。
固定输入和通信路径，交替两种顺序，先逐元素核对输出，再比较关闭 Profiler 的整步耗时。
另开采样窗口测重叠率，单独标注 AI_CPU 代理。独立算子实验不能证明服务吞吐有提升。

[模拟执行](../../../tests/test_l2_stream_schedule.py)、[设备适配](../../../tests/test_l2_stream_device.py)
和[区间统计](../../../tests/test_l2_stream_timeline.py)的测试无需 NPU。实际流由 L1-RT 提供，
通信路径由 L2-COMM 选择，图重捕获由 L1-GRAPH 负责。

## 定位共享专家的等待

在独立整模实验目录中提供 `schedule_b{N}.json` 及
`insight/b{N}/rank{0,1}/` 下的 `summary.json` 和 `hardware.csv.gz`。
此入口针对 Qwen4 的 40 层结构、44 Token 输入和四步固定并发 Decode 采样窗口。

```bash
python -m recursinfer.level2.streams.opportunities runs/l2-stream/model01/D1F0 \
  --sizes 1 16 64 --output /tmp/qwen4-tp2-waits.json
python -m recursinfer.level2.streams.opportunities runs/l2-stream/modelEP/D1F0 \
  --ep --sizes 1 16 64 --output /tmp/qwen4-ep-waits.json
```

逐 Rank 校验调度、导出切片总数和名称直方图。每条流按时间排序，记录等待的前后任务、
次数、总时长、中位数和最近秩 P95。起始时刻并列时不判邻居。跨 Rank 只比对相邻任务名，
单侧出现或总等待相差超过两倍时标记复查。长等待可能只是辅助流空闲，不能按总量预测加速。

`shared.layer_ns` 按执行顺序保存每层实际时间。对照路由和共享两支的算子序列，
以路由 SwiGlu 结束为相对零点。部分短 EVENT RECORD 未导出，使用生产算子的完成时刻。
TP2 额外确认 MoeTokenUnpermute、主流等待和 Add 的顺序以及共享输出已完成。
EP 的通信路径不同，只报告可确认的分支统计。若布局、数量或时序不匹配，停止计算。

`paired.compare` 接收相同输入、按 AB、BA、AB、BA、AB 运行的十个离线批次。
核对逐 Token 输出、两 Rank 的进程和各图回放计数。每对计算输出吞吐变化，
复测波动取原生相邻轮吞吐变化绝对值的中位数。另列只向新方案收取一次实际选图 RPC
耗时的估算值。整批从恢复调度算至最后一次返回，排除入队和选图。
此实验在请求排空后选图，不能据此推断持续流量下的切换时延。

## 独立请求集上的复核

`counters.summarize` 使用同一 Rank 同一窗口的 `op_summary.csv.gz` 和
`hardware.csv.gz`。图回放会复用任务编号，关联键包括模型、流、任务、算子名和整数纳秒起点。
时间戳按十进制换算，两个导出的持续时间经舍入最多允许相差 1 ns。仅接受本次 TP2、
BF16、64 路 Decode 的下投影和路由 GMM2 规格，每侧 160 条。按层核对时长，
再分别统计区间交集、乘加时间、搬运时间和周期数。区间重叠无法证明两个任务同时使用了计算单元。
以下命令在仓库根目录运行。

```python
from pathlib import Path
from recursinfer.level2.streams.counters import summarize
from recursinfer.level2.streams.opportunities import analyze

root = Path("runs/l2-stream/phase2/run1/early")
for rank in analyze(root, 64)["ranks"]:
    folder = root / "insight/b64" / f"rank{rank['rank']}"
    print(summarize(folder, rank["shared"]))
```

`policy.calibrate` 只读取独立校准组的 `paired.compare` 结果。假定每批提前路径都额外支付
一次选图 RPC，用扣除该成本后的吞吐收益与原生波动比较，同一成本也计入首 Token 时延。
首 Token 和后续每 Token 的 P95 相对变化分别取五对中位数，延迟预算由调用方显式给定。
记录冻结结果后再评估独立测试组，禁止把测试结果反写校准。

`policy.recommend` 只返回建议，调用方提供当前阶段、实际调度规模、请求时可见的长度、
两 Rank 就绪版本和近期变更次数。规格不匹配、任一 Rank 未就绪、版本不一致、
近期已有两次变更或校准未通过均建议沿用原生。只读演练可以用已知固定批次模拟输入，
需标注实际执行路径。遇到已发生的 Rank 分歧应交由引擎处理，不能依靠此函数执行回滚。

### 跨轮等待排序与离线选择

`recurrent.recurrent(reports, occurrences=160)` 以两份独立的 4 步、40 层 TP2 Decode
分析报告为例。仅保留在每份报告的两个 Rank 上都唯一、次数匹配、前后邻居可确定的等待。
按各记录等待时长中位数的最小值降序排列。排序只给出复查顺序，不能据此删除事件或推算收益。
检查代码中的数据生产者、流顺序、通信及最终合并后，才可在隔离图中比较变化。

`dispatch.select` 的输入为同一规格的多个冻结策略、各版本就绪记录和本批已知负载。
调用方应在校准时核对实际图计数及输出，并将不一致记为 blocked。选择通过检查且净节省
时间最多的版本。混长、未知规格及频繁变更回到原生。选择器自身不接管执行器，
离线驱动在批次排空后向两个 Rank 发送同一张映射表，其他宽度保留原生图。
独立验证应计入该次选图耗时，并对照固定的原生多流。该流程尚不覆盖在线连续到达。

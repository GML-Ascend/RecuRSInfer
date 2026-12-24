# RecuRSInfer 如何接入外部算子 RSI

[项目首页](../README.md#系统架构) · [真机环境](RUNNING.md#真机环境) · [采样代码](../recursinfer/operator_run.py) · [队列实现](../recursinfer/level0/bridge/queue.py)

算子优化要回答两个问题。哪种输入形状的算子最值得优化？替换它以后，用户能不能更快拿到结果？

推理框架负责找出热点、发布任务，最后用真实请求验证整个服务的性能。外部算子 RSI 负责实现新算子，测试精度和耗时。双方通过 `operator-queue/` 交换 JSON 文件，候选算子由部署方单独安装。框架不会执行队列中的代码。

如果手头还没有新算子，完成第一节后可以直接[演练收发和回放](#没有新算子时怎样演练)。如果只负责开发算子，直接看[怎样填写回执](#怎样填写回执)。

## 采样并发布任务

按[运行指南](RUNNING.md#真机环境)设置模型路径和卡号，在仓库根目录运行。采样需要两张卡，`runs/profile` 应当是一个新目录。

```bash
python -m recursinfer.operator_run capture \
  --model "$MODEL" --devices "$ASCEND_RT_VISIBLE_DEVICES" \
  --root runs/profile --port 18149
```

程序预热 vLLM，用三条请求先跑一次对照，再开启 Profiler 重跑。两次都使用解码图优化（`FULL_DECODE_ONLY`）。程序检查输出 token 是否一致，把实测结果存入 `runs/profile/profile-run.json`。看到 `PROFILE_READY` 后就可以发布任务。

```bash
python -m recursinfer.exchange --root runs/profile publish \
  --model Qwen3.6-35B-A3B --device Ascend-910B3 \
  --runtime vllm-ascend-0.30.0-cann9.2.1
```

每行 `PUBLISHED` 对应 `operator-queue/outbox/` 中的一份任务。程序默认按双卡累计耗时选前三项。前 12 项的统计见 `runs/profile/operator-ranking.json`。

### 为什么同一个算子会收到两个任务

[随附的采样结果](../examples/operator-summary.json)里，排在前两位的都是 GroupedMatmul。它们的输入形状不同，单次调用耗时也不同，因此分成两个任务。

| 算子 | 前两个输入的形状 | 双卡调用次数 | 累计设备耗时（ms） | 单次耗时中位数（μs） |
|---|---|---:|---:|---:|
| GroupedMatmul | 32×2048、256×2048×512 | 480 | 27.211 | 57.77 |
| GroupedMatmul | 32×256、256×256×2048 | 480 | 17.453 | 36.32 |
| MatMulV2 | 4×2048、6144×2048 | 360 | 10.605 | 29.39 |

这次采样中，三条请求都正确输出了 8 位数字，两张卡都记录到 7 个纯解码步。设备可能并行工作，所以第一项的 27.211 ms 不能直接从请求耗时里扣掉。实际节省多少时间，要看替换算子后的整机回放。

[采样程序](../recursinfer/operator_graph.py)只统计每条请求各处理一个 token 的调度步。它根据设备事件的开始时间，把两份 `kernel_details.csv` 中的记录匹配到调度步。任一卡缺少某一步的记录，程序就会停止发布。通信和内存搬运耗时单独统计，只有两卡都执行过且输入形状和类型明确的计算算子才会进入任务列表。

## 怎样填写回执

外部算子 RSI 从 `outbox/<task_id>.json` 读取任务。请原样复制 `task_id`、`device` 和 `runtime`，从 `operator` 对象复制算子名、输入形状和类型，从 `constraints` 读取执行模式和工作区限制。形状和类型都是字符串，分隔符和空字段也要保留。

如需自行校验任务编号，先去掉 `task_id` 字段，按 Python 的 `json.dumps(task, sort_keys=True)` 序列化其余内容，再对 UTF-8 字节计算 SHA-256。

下面是回执模板。把占位符换成任务中的原值，再填入实际的版本、制品摘要、工作区大小、精度测试结果和耗时。示例中的耗时只说明单位。

```json
{
  "schema": 1,
  "task_id": "<任务中的 task_id>",
  "op": "<operator.op>",
  "input_shapes": "<operator.input_shapes>",
  "input_types": "<operator.input_types>",
  "device": "Ascend-910B3",
  "runtime": "vllm-ascend-0.30.0-cann9.2.1",
  "execution": "decode_graph",
  "version": "candidate",
  "artifact_sha256": "<候选制品的 SHA-256，64 位小写十六进制>",
  "workspace_bytes": 1048576,
  "precision_pass": true,
  "before_us": 100.0,
  "after_us": 90.0
}
```

接收程序会核对原始任务及运行环境。候选算子要通过精度测试，工作区不得超过 256 MiB，耗时需满足 `0 < after_us < before_us`。`version` 可用字母、数字、下划线、点和连字符，长度为 1 到 80 个字符。

把回执写入 `operator-queue/inbox/`。先在同一目录写临时文件，关闭后再原子改名为 `response.json`，避免接收程序读到半个文件。文件使用 UTF-8 编码，小于 64 KiB。文件名去掉 `.json` 后只允许字母、数字、下划线和连字符，最长 120 个字符。

外部只需要对 `outbox/` 有读权限、对 `inbox/` 有写权限。其余目录和部署记录由框架侧维护。

## 接收回执

Linux 上可在回执到达前启动下面的命令。它先检查已有文件，没有新回执时通过 inotify 等待文件事件，处理一份后退出。

```bash
python -m recursinfer.exchange wait-one
```

如果已经知道回执文件名，也可以直接接收指定文件。

```bash
python -m recursinfer.exchange receive response.json
```

终端会打印 `RECEIVED`、回执的 SHA-256 和处理状态。到 `operator-queue/received/<回执摘要>.json` 查看详情。

| 状态 | 接下来做什么 |
|---|---|
| `rejected` | 查看 `reason`，修正回执后重新提交 |
| `pending_replay` | 回执检查通过，准备两套服务做端到端测试 |

下一步的 `verify` 命令需要**回执文件的 SHA-256**。它由文件的原始字节计算，和任务编号 `task_id`、算子文件摘要 `artifact_sha256` 不同。相同内容的回执只会处理一次。

## 验证新算子能否加快推理

正式测试使用两组设备，每组两张卡。部署方先在候选环境中安装对应版本的算子，保留原始环境作为对照。分别在两个终端中设置 `MODEL`，从仓库根目录启动服务。

**终端一**运行原始算子。

```bash
python -m recursinfer.operator_run serve --model "$MODEL" \
  --devices 0,1 --root runs/control --port 18149
```

**终端二**运行候选算子。

```bash
python -m recursinfer.operator_run serve --model "$MODEL" \
  --devices 2,3 --root runs/candidate --port 18150
```

两边都显示 `GRAPH_READY` 后，由部署方在队列目录外保存部署记录，例如 `/trusted/deployment.json`。`ports` 和 `roots` 的顺序都是原始服务在前，候选服务在后。`artifact` 指向生成回执时计算摘要的同一份文件。

```json
{
  "model": "Qwen3.6-35B-A3B",
  "device": "Ascend-910B3",
  "runtime": "vllm-ascend-0.30.0-cann9.2.1",
  "version": "candidate",
  "execution": "decode_graph",
  "tp": 2,
  "artifact": "/trusted/builds/candidate.tar",
  "ports": [18149, 18150],
  "roots": ["runs/control", "runs/candidate"]
}
```

在第三个终端中，把 `RECEIPT_SHA` 设为接收命令打印的回执摘要，再运行验证。

```bash
export RECEIPT_SHA='替换为回执摘要'
python -m recursinfer.exchange --root runs/profile verify "$RECEIPT_SHA" \
  --deployment /trusted/deployment.json
```

程序会核对制品摘要、服务进程、模型配置、启动参数、运行库和解码图记录。制品摘要能确认文件内容，部署方仍需确认候选进程确实加载了这份算子。算子的数值精度和单次耗时由外部提供，框架独立测量最终输出和服务性能。

两套服务在测试时都关闭 Profiler。程序先重放采样时的三条请求，核对输出。再用原始服务重复运行两次，估计达标请求吞吐的波动。最后做五对测试，每对 16 条请求，两套服务轮流先跑。

通过测试需要输出正确且逐 token 一致。五对测试中，至少三对的达标请求吞吐要提高，增量中位数还要同时超过基线吞吐中位数的 5% 和实测波动。总耗时也要至少三对缩短，配对加速比的中位数须超过 1.05。

结果写入 `operator-queue/verdicts/<回执摘要>.json`。验证中断时，查看同目录下的 `failure-*.json`。测试结束后用 Ctrl+C 停止两套服务。程序不会自动切换线上算子。

## 没有新算子时怎样演练

采样并发布任务后，用下面的命令检查整条路径。两张卡就可以共用一套服务。若另有两张空闲卡，增加 `--peer-devices 2,3` 即可启动第二套服务，端口为 18152。

```bash
python -m recursinfer.operator_run check \
  --model "$MODEL" --devices "$ASCEND_RT_VISIBLE_DEVICES" \
  --source runs/profile --root runs/operator-check --port 18151
```

程序在 `runs/operator-check/fixture/sandbox/` 中生成两份模拟回执。一份声明精度失败，应被拒绝。另一份通过格式和数值检查，触发真实回放。两边都运行原算子，正式队列不会收到这两份模拟回执。

如果终端输出 `IDENTITY_REPLAY_COMPLETE 5 False`，说明五对回放已经完成。这里的 `False` 是预期结果，演练使用 `dry_run=true`，不能批准替换算子。随附实验使用两套独立服务，各答对 80/80 条请求，输出完全一致。

保留采样和演练目录后，可以重新核对设备记录、任务、回执和每对输出，生成一份汇总文件。

```bash
python -m recursinfer.operator_audit --source runs/profile \
  --root runs/operator-check --output runs/operator-summary.json
```

## 按需采样新负载或退化批次

### 离线验证触发策略

在仓库根目录运行下列命令。单元测试使用模拟时钟和模拟服务，无需设备或模型。

```bash
python -m unittest discover -s tests -p 'test_l0_verify_*.py' -v
```

保持默认三请求采样入口。也可由隔离实验的控制程序显式接入
[CapturePolicy](../recursinfer/operator_monitor.py)。每个部署保留一个实例，串行输入
未开启 Profiler 时生成的可信本地 `waves/*.json` 记录，按可比较的负载分组。
下面的离线示例用合成指标演示一次触发。实际使用时由控制程序把批次文件路径和触发原因
交给独立工作进程，避免阻塞推理。

```python
from recursinfer.operator_monitor import CapturePolicy

monitor = CapturePolicy(clock=lambda: 0)
bucket = (16, "short", 256, "default")
baseline = {"tok_s": 100, "ttft": 200, "tpot": 10, "correct": 16, "total": 16}
monitor.register(bucket, baseline)
pending = []
for i, latency in enumerate([10, 11, 11, 11, 11]):
    wave = dict(baseline, wave=f"example-{i}", tpot=latency)
    print(monitor.observe(bucket, wave, lambda reason, row: pending.append((reason, row["wave"]))))
print(pending)
```

依次输出 `stable`、`watch`、`watch`、`tpot`、`cooldown`，仅提交
`[('tpot', 'example-3')]`。固定时钟用于复现冷却期，实际监测使用默认的 `CapturePolicy()`。

建议用并发档、输入输出长度档和调度配置组成 bucket。已知负载可用
`monitor.register(bucket, baseline)` 预先登记。新负载第一次触发，成功提交后以当前
指标为基准。已知负载在同一指标连续三次退化超过 5% 时触发，指标包括输出吞吐、
P95 TTFT 和 P95 TPOT。默认全局冷却 300 秒，提交失败也限频。冷却期的观测不累计，
未登记的负载需在冷却结束后再次出现。状态保存在内存中，服务不会默认启动监控线程。

### 隔离回放真实批次

按[运行指南](RUNNING.md#真机环境)设置模型和两个空闲设备。将 `WAVE_FILE` 指向原实验的
`waves/<wave>.json` 完整文件。上面的合成指标无法用于真实重放。每次使用新目录和空闲端口。

```bash
python -m recursinfer.operator_run capture \
  --model "$MODEL" --devices "$ASCEND_RT_VISIBLE_DEVICES" \
  --root runs/l0-verify/resample-001 --port 18149 --wave "$WAVE_FILE" --reason tpot
```

可选原因包括 `new_load`、`throughput`、`ttft` 和 `tpot`。`--wave` 和 `--reason` 须成对使用。
启动前核对请求摘要、输出摘要和调度参数。有逐请求记录时，用 Token ID 重算输出摘要。
先关闭 Profiler 按原策略重放，输出不符时停止。采样期间回放异常也会请求关闭 Profiler。
两轮的请求、策略、输出及正确性检查通过后才写入 `profile-run.json`，其中 `reason` 标明
触发原因。等到 `PROFILE_READY` 再发布任务。失败后保留日志，排查原因后换新目录重试。

正式验收关闭 Profiler。原请求对照核对采样时的调度策略，独立留出测试使用默认策略。
队列与拓扑沿用现有 TP2 约束。
监控只识别负载档变化，并未从服务指标推断新算子 Shape。单算子数据另见
[本地回放与切换接口](../recursinfer/level0/operators/README.md)。

### 按顺序处理一组批次

[独立控制程序](../recursinfer/operator_control.py)按命令行顺序读取同一部署下的完整批次文件。
使用 `peak_running`、批内最长输入和实际输出 Token 数各自向上取整到 2 的幂、规范化调度策略摘要分组。
输入须来自未开启 Profiler 的自定义调度服务，包含逐请求 `rows`。原生服务及采样批次不参与监测。

```bash
python -m recursinfer.operator_control --root runs/l0-verify/decisions-01 \
  --interval 60 "$WAVE_A" "$WAVE_B"
```

默认仅在逻辑时钟上推演，`--interval` 表示相邻观测间隔秒数。不启动服务。
`decisions.json` 给出顺序、批次编号、分组、决定和是否执行。可用 `--threshold`、
`--consecutive`、`--cooldown` 调整阈值、持续次数和冷却秒数。

```bash
python -m recursinfer.operator_control --root runs/l0-verify/controller-01 \
  --execute --devices "$ASCEND_RT_VISIBLE_DEVICES" --model "$MODEL" --port 18149 \
  "$WAVE_A" "$WAVE_B"
```

显式执行使用单调时钟。控制程序在新目录保存触发批次副本，逐个启动隔离的 capture 子进程，
等待该进程退出并释放两台逻辑设备后才处理下一批。不要在推理线程内运行控制程序。
子进程异常时将失败原因写入决定文件并退出。排查日志后使用新目录重试。每次启动都重新建立基线。

### 核对候选回执和最终判定

沿用前文的 receive 和 verify。配对完成后 `verdicts/<receipt_sha256>.json` 的
`rejections` 列出质量、达标吞吐、加速比或演练限制。基线输出不稳定等导致验收提前终止时，
检查 `verdicts/failure-*.json`。[离线联调测试](../tests/test_l0_verify_control.py)用模拟服务
串联快照重读、回执、服务判定及进程内回滚。模拟时钟和模拟服务的结果不能用于部署。

### 诊断基准输出波动

采样被质量检查拦截后，可用已落盘的 waves 和 engine.jsonl 做只读对照，无需重新启动服务。

```bash
python -m recursinfer.operator_diagnose "$RUN_A" "$RUN_B" \
  --output runs/l0-verify/schedule-review.json
```

输入为各自包含 waves 的服务目录。报告按 trace 和 policy 摘要分组，source 从 0 开始对应输入顺序。
`distinct_outputs` 统计不同的输出摘要数量。`failed_lengths` 记录错误请求的输入长度。
`multi_token_steps` 仅列出至少有一个请求在该步调度多个 Token 时的各请求 Token 数，
可能包含混合步骤。核对 label 以区分预热、基准和采样，也要单独核对模型和运行参数。
调度差异和输出变化同时出现只能提示排查方向。该工具不修改采样决定或验收结论。

### 区分到达节奏与实际调度

在隔离的原版服务上关闭 Profiler，保留 `engine.jsonl` 和 `waves/*.json`。
预热轮标签以 `warmup` 开头。服务停止后可离线生成同目录的 `baseline.json`。

```bash
python -m recursinfer.operator_baseline runs/l0-verify/p0-service01
python -m unittest discover -s tests -p 'test_l0_verify_baseline.py'
```

- `exact_traces` 按策略和完整请求摘要分组，包含到达时间。至少两轮全部答对且 Token
  完全一致时才标记 `stable_correct`。报告吞吐、耗时、P95 TTFT 和 P95 TPOT
  的中位数、极值及中位绝对偏差。该标记仅描述已观测的原版波次。
- `schedules` 从请求中只去掉 `at_ms`，按策略、内容、长度顺序是否吻合和实际调度序列分组。
  日志仅记录到达长度和预算，同长请求无法单靠该记录区分。客户端并发取请求条数，
  实际同时执行数取 `peak_running`，图已捕获也不能证明具体请求命中该图。
- `first_difference` 用相同策略、同一请求的正确样本作参考，包含单独重放。
  正确样本缺失或 Token 不唯一时不推断。输出位置和调度步均从 1 开始。
  仅在到达长度匹配、整段 Prefill、无抢占且后续逐步解码与记录一致时推算调度步。
  首 Token 对应 Prefill 步。报告省略请求与输出正文，原始记录仍保存在本地。

Qwen4 最小复现使用 `RSI_QWEN4=1`，从 `workload(401, 3, 8, 8, 420)[1:]`
取原请求 1、2，保留 ID、顺序、提示和输出预算。分别设置到达毫秒为
`[0, 2]` 和 `[0, 300]`，在同一个空闲服务上各做五次 `Replay.run(Policy(), trace, label)`。
核对第一组是否同一步处理 `[2706, 60]`，第二组是否先处理 `[2706]`，随后出现 `[1, 60]`。
调度会随主机负载变化，重放时应保留未命中目标分组的全部记录。

### 按 Worker 实际打包顺序比较首 Token

`operator_logits` 用于本地、完整 Prefill 的双 Rank 采样器输入。参考目录只有一条请求，
试验目录可以包含多条。每个目录下的 `rank0` 和 `rank1` 各包含以下文件。

- `metadata.json` 保存 Rank 编号 `rank`、各行长度 `lengths`、实际打包的
  `input_ids` 和 `positions`。
- `logits.npy` 为采样前的浮点分数，形状是请求数乘词表大小。读取时禁用 pickle。

```bash
d=runs/l2-stream/phase2/run1/diagnosis
python -m recursinfer.operator_logits "$d/solo" "$d/pair" "$d/reverse" \
  --output /tmp/qwen4-prefill-compare.json
```

先匹配完整 Token 序列并检查位置从零连续递增。相同提示出现多次、分块未完成、
两 Rank 的目标行或分数不一致时拒绝比较。输出只含请求摘要、Worker 行号、
末 Token 的展平索引、两边的 Top-1、领先第二名的分差、两个候选各自得分和最大绝对差。
行号及索引从 0 开始。最终生成结果需另与客户端返回的首 Token 核对。

使用层内探针时按实际展平索引取值。按注意力头展平的中间张量须先恢复 Token 维度。
不同请求顺序、不同图或已混入 Decode 的调度要分开记录。首个观测到差异的位置只用于缩小排查范围。

### 观测完成的请求并在另一套服务采样

[Observer](../recursinfer/operator_watch.py) 供独立的单线程控制器使用。前台默认关闭此路径。
准备可信的服务目录，写入与实际进程匹配的 `devices`。在前台跑完一次图回放后记录
`runtime.json`。控制器和子进程需要相同的 Python、CANN 和模型环境。

```python
from recursinfer.operator_graph import inspect_service
from recursinfer.operator_watch import Observer
from recursinfer.replay import save

save(front / "runtime.json", inspect_service(front, front_port, profiling=False))
monitor = Observer(front, new_directory, model=model, devices=background_ids,
                   port=background_port, device=device_name, scope=runtime_name,
                   available=reservation_is_held_and_devices_are_idle)
try:
    for wave in completed_waves:
        monitor.observe(wave)
        if budget_exceeded():
            break
finally:
    monitor.cancel()
```

例中的路径为 Path。外层程序提供完成批次文件流、资源检查和前台预算检查。
资源检查接收后台逻辑设备字符串，仅在持有设备预约、物理卡空闲且 HBM 充足时返回 True。
使用独立端口、模型目录和新建的实验目录。控制器不创建硬件预约。
`observe` 返回后子进程可继续运行。没有新批次时也可调用 `poll()` 收取退出码。
若需等候已提交的任务，可在正常退出前定期调用 `poll()` 直至 `child is None`。
`cancel()` 用于预算超限或退出清理。并发触发记录为 busy，跳过和失败不把新负载登记为已完成。

[隔离服务](../recursinfer/operator_isolated.py) 仅在指定的前台原始批次上预热并复测两次，
另做 12 次不启用采样的回放。采样前再比对原请求及输出摘要，检查引擎签名。
只在后台调用 Profiler，退出服务后在本机临时目录逐 Rank 解析并发布到该任务独立队列。
默认采一次。测量干扰时可用 `repeats=12` 延长窗口，每批都须正确。
`profile-waves.json` 保存重复批次，队列和排名只使用最后一批可定位的 Decode 窗口。
`export_cpus` 可指定解析进程的 CPU 编号列表，逗号分隔。原始数据和两份 kernel_details.csv
保留在采样目录。仅覆盖本次实际请求，不能替代其他负载的质量检查。

### 同实现双服务验收演练

```bash
python -m recursinfer.check_exchange --source "$CAPTURE" --queue "$PRIVATE_QUEUE" \
  --root "$FRONT" --port "$FRONT_PORT" --peer-root "$PEER" --peer-port "$PEER_PORT" \
  --operator GroupedMatmul --input-prefix '8,256;' --fixture "$NEW_FIXTURE" --source-only
```

两端调用真实服务，均须关闭 Profiler。示例选取对应规格的已发布任务，
在隔离副本中先拒绝精度失败的回执，再为同实现标记文件建立一份模拟回执。
回执中的 2 和 1 微秒是传输测试值。未加载外部制品。
`--source-only` 限演练使用，重复原始输入和原调度策略，两次原版复测后做五对交替回放。
省略后执行独立混合负载的正常检查。演练版本禁止进入正式放行。
质量不足会提前中止，并将失败原因写入演练目录下的 `sandbox/verdicts/`。

### 合批误差定位

在同一模型和并行配置下，分别记录长请求独跑和与另一请求合批时的检查点。
每次都从同一份请求的实际 worker 行取首 Token 分数，保留原始请求及完整的两个 Rank。

```bash
python -m recursinfer.operator_layers "$SOLO" "$PAIR1" "$PAIR60" "$PAIR64" --output "$NEW_REPORT"
```

输入目录沿用 [首 Token 比对](../recursinfer/operator_logits.py) 的布局，每个 Rank 另外提供
`compare.json`，记录参考目录、请求哈希、位置核对结果、请求索引、起始偏移和各站点差值。
每个 Rank 校验 40 组 Attention 及 MLP 和第 1 层的 PLE，共 81 处。
`first_changed` 是首个出现差异的检查点，`first_last_changed` 是首个影响末行的检查点。
两者均按层及计算顺序报告，层、位置从零开始。未采集的算子需要另做对照才能归因。
合批后数值恢复一致也需单独核对任务答案及完整负载。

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

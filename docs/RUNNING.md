# 运行 RecuRSInfer

[项目首页](../README.md) · [调度原理](EXPERIENCE.md) · [算子 RSI](OPERATOR.md)

想看一次完整实验的决策过程，在本机生成报告即可。要测量自己的设备能跑多快，或让调度器积累新的经验，按[真机环境](#真机环境)准备两张 Ascend 卡。下面的命令都从仓库根目录运行。

## 在本机查看实验报告

```bash
python -m pip install -r requirements.txt
python -m recursinfer
```

用浏览器打开 `runs/recursinfer-report.html`。程序读取[实验开始前的经验库](../examples/experience.json)和[实验结果](../examples/benchmark.json)，按当时已有的数据重新计算每批推荐，再用各批的输出 token 数和耗时核对总吞吐。整个过程不启动 vLLM，也不改写经验库。

报告里有三个地方值得看。

- **独立验收**列出五种策略在相同请求上的表现。想看调度优化的整体收益，比较“经验复用”和“原生 vLLM”。想看历史数据的作用，比较“经验复用”和“冷启动”。
- **联合选参与真实反馈**列出两组各 8 批的预测和实测。点开“经验复用 1002740”，可以对照[评分公式](EXPERIENCE.md#第一批的得分怎么算)看第一批得分为什么低于预期。
- **锁定策略与逐批结果**列出 12 批测试请求的表现。各组按相同的时间表接收请求，合计 192 条。

下面的命令可以查看训练开始前的经验库。`bank.count` 是累计训练记录数，示例中为 38。`retained` 是当前保留的条数。

```bash
python -m recursinfer --memory examples/experience.json
```

## 真机环境

下面是随附实验使用的环境。`requirements.txt` 只安装离线分析和控制器需要的 NumPy。真机运行前还需要装好 vLLM 和 Ascend 软件栈，准备好本地模型。自定义调度器调用 vLLM v1 的内部接口，建议先用表中的版本复现。

| 项目 | 实验配置 |
|---|---|
| 系统与设备 | Linux，两张 64 GiB Ascend 910B3，CANN 9.2.1 |
| Python 环境 | Python 3.12，NumPy 1.26.4，torch 2.10.0+cpu，torch_npu 2.10.0.post7 |
| 推理框架 | vLLM 0.30.0，vLLM Ascend 0.30.0 |
| 模型 | Qwen3.6-35B-A3B，双卡张量并行 |
| 调度与缓存 | 16 个并发槽位，每步最多 4,096 个 token，上下文上限 12,288 个 token，48 个 KV 逻辑块 |

在 Bash 中把模型路径和卡号换成实际值。默认端口为 18861 和 18862。如果端口被占用，可用 `--port` 指定另一对连续端口中的第一个。

```bash
export MODEL=/path/to/Qwen3.6-35B-A3B
export ASCEND_RT_VISIBLE_DEVICES=0,1
```

[实验程序](../recursinfer/experience_run.py)在同一组卡上先运行原生 vLLM，再用[同一份脚本](../serve.sh)启动带 RSI 调度器的服务。两边均采用 `FULL_DECODE_ONLY`，关闭异步调度和前缀缓存。服务只监听本机，运行结束后由程序停止。

## 真机回放

要复现 README 的对比实验，先把示例经验库复制到新目录。训练会更新副本，保留原件供下次复现。

```bash
mkdir -p runs
mkdir runs/paired &&
cp examples/experience.json runs/paired/experience.json &&
python -m recursinfer.experience_run \
  --model "$MODEL" --devices "$ASCEND_RT_VISIBLE_DEVICES" \
  --runs runs/paired/evaluation --episode 27 \
  --rounds 8 --test-batches 12 \
  --memory runs/paired/experience.json \
  --incumbent examples/locked.json
```

`--episode 27` 生成与示例相同的请求和到达时间表。两组 RSI 各训练 8 批，一组从 38 对经验开始，另一组从零开始。程序随后固定两组学到的策略，用 12 批新请求做对比。`--incumbent` 把[上轮选出的策略](../examples/locked.json)也加入这次测试。

完成后，终端会分别打印经验库里的训练对数和新策略是否通过验收。比如 `Verified training pairs 46 passed adoption False` 表示程序已核对并保存 46 对训练记录，但本轮策略没有满足全部替换条件。实际计时会影响下一组推荐，因而即使用相同请求，最终选出的参数也可能不同。

### 查看自己的结果

用本次实验的 `verified.json` 生成报告。`--prior` 要传入训练**开始前**的快照，这样才能按当时可用的经验重算每次决策。从空库开始的实验省略 `--prior`。

```bash
python -m recursinfer --summary runs/paired/evaluation/verified.json \
  --prior runs/paired/evaluation/prior.json \
  --output runs/paired/recursinfer-report.html
```

要检查经验库和实验目录是否匹配，或从原始事件重建每一步调度，分别运行以下命令。后者需要保留完整运行目录。

```bash
python -m recursinfer --memory runs/paired/experience.json --runs runs/paired/evaluation
python -m recursinfer.experience_verify --runs runs/paired/evaluation
```

## 继续训练

继续上面的实验时，保留 `--memory` 指向的文件，换一个新的实验编号和输出目录。如果想比较新策略和上次选出的策略，还可以传入上次的 `joint/locked.json`。

```bash
python -m recursinfer.experience_run \
  --model "$MODEL" --devices "$ASCEND_RT_VISIBLE_DEVICES" \
  --runs runs/paired/next --episode 28 \
  --rounds 8 --test-batches 12 \
  --memory runs/paired/experience.json
```

要从零开始，把 `--memory` 改成一个还不存在的文件名。省略这个选项时，程序会读取默认的 `runs/experience.json`，文件不存在才会从零开始。想单独试一个方向，也可以把某次实验的 `joint/next.json` 复制成新的经验文件。

`--rounds` 是每组的训练批数，`--test-batches` 是独立测试批数。两者都取 4 到 32 之间的 4 的倍数，每批 16 条请求。每四批覆盖四种请求到达间隔。

## 到哪里查实验记录

以下路径都相对于 `--runs` 指定的目录。

| 想查看的内容 | 文件 |
|---|---|
| 哪些请求用于训练，哪些用于测试 | `plan.json` |
| 开始时有多少经验，用了哪个对照策略 | `prior.json` 和 `incumbent.json`，仅在提供相应输入时生成 |
| 每批推荐了什么，预测得准不准 | `joint/training.json` |
| 测试前选中了什么参数 | `joint/locked.json` 中的 `train.action`，没有合格策略时 `train` 为 `null` |
| 哪些数据留给下一次训练 | `joint/next.json` |
| 哪项验收没通过 | `verified.json` 中的 `adoption_failed` 和 `passes`，`performance_baseline` 标明性能对照组 |

程序会先从原始记录核对实验，成功后才替换经验库。训练中断时，原有经验仍可用。再次运行请换一个输出目录，程序不会从中断的批次自动续跑。

## 常见问题

**为什么提示 `Experience or environment mismatch`？** 先核对模型配置、运行库版本、解码图、[校准文件](../examples/decode.json)、服务目标和参数范围。它们共同决定经验库能否复用。如果只换了模型权重，配置文件可能仍然相同，这时请为新模型另建经验库。

**为什么提示 `Choose a fresh episode number`？** 经验库里已经有这组训练请求。换一个未使用的 `--episode`，并给 `--runs` 指定新目录。

**怎样检查本地安装？** 运行 `python -m unittest discover -s tests`。依赖 Linux 文件事件的测试在其他平台会跳过。

## Qwen4-35B-A3B

在支持 Qwen4Exp 的 Ascend 环境中使用以下命令准备模型目录。脚本只生成兼容配置，权重和分词器通过符号链接访问。目标目录须为新目录。

~~~bash
python -m recursinfer.stage_qwen4 /path/to/Qwen4-35B-A3B runs/qwen4-model
export RSI_QWEN4=1
python -m recursinfer.experience_run --model runs/qwen4-model --devices 0,1 \
  --runs runs/qwen4-01 --memory runs/qwen4-experience.json --episode 1
python -m recursinfer.experience_verify --runs runs/qwen4-01
~~~

训练和离线复核都需要设置 `RSI_QWEN4=1`。切回默认模型前执行 `unset RSI_QWEN4`。不同模型使用独立的经验文件。

真机验证使用 CANN 9.3.0、vLLM 0.34.0 和 vLLM-Ascend 0.34.0rc1，后端还使用了本地 HC 补零、GDN 和 QSA 兼容处理。请先确认后端能够正确生成文本。两轮配对测试均通过输出一致性检查，主策略吞吐分别比原生低 8.18% 和 3.66%。

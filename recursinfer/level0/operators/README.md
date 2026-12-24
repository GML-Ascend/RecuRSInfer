# 单算子回放与本地切换

[L0-OP 分工](../../../docs/TEAM.md) · [任务与回执协议](../../../docs/OPERATOR.md)

从可信本地适配器取得一次调用的输入、参考输出和属性。队列只提供规格和约束，不能从
Profiler 的 Shape 恢复张量内容。只在隔离回放时复制输入，权重和请求数据留在本地。
算子实现由外部团队提供。这里不导入队列指定的模块，也不运行队列里的代码。

## 离线自检

在仓库根目录使用已安装 [requirements.txt](../../../requirements.txt) 的 Python 运行。
测试只需 CPU，临时队列会自动清理。

```bash
python -m unittest discover -s tests -p 'test_l0_op_*.py' -v
```

[测试样例](../../../tests/test_l0_op_replay.py)用三个专家演示 GroupedMatmul，分配行数为
`[1, 0, 2]`。它保留五个空参数和一个空专家，复制后修改原路由，检查快照仍能重现输出。
看到 `pending_replay` 表示队列已接收回执，仍需服务验收。样例使用合成张量和模拟时钟，
不能据此推断设备加速比。另有测试验证错误结果、无加速、布局变化及过期切换会被拒绝。

## 验证一次调用

以下是适配器接入片段。task 是 outbox 的原始 JSON 对象。reference 和 candidate 是调用方已加载的
可调用对象，接收与任务中相同的扁平参数。适配器负责将它们还原为后端参数。
GroupedMatmul 的可选参数空位用 None 保留，最后一个位置传本次真实的 group_list。
context 要包含影响分发的算子属性、后端格式、分片标识及其他调用约束。

```python
import json
from recursinfer.level0.operators.replay import Case, verify
from recursinfer.level0.operators.switch import StepSwitch

args = (x, weight, None, None, None, None, None, group_list)
context = "rank=0;group_list_type=1;group_type=0;split_item=2;format=ND"
case = Case.capture(task, args, recorded_output, context=context)
receipt = verify(
    task,
    case,
    reference,
    candidate,
    version=version,
    artifact_sha256=loaded_sha256,
    workspace_bytes=workspace_bytes,
    synchronize=synchronize,
)
raw = json.dumps(receipt, allow_nan=False).encode()
```

支持 NumPy 和具有相同张量接口的 PyTorch 适配器。仅支持独立、无别名依赖的张量和扁平
多输出。非连续布局若复制后步长改变则拒绝。调用方从可信部署取得实际制品摘要、工作区
需求和设备同步函数。CPU 可传入空同步函数。每次调用前复制输入，预热一对后交替顺序，
默认测五对同步墙钟耗时，计时不含快照和输出检查。每次结果均须有限、类型和形状一致、
逐元素相等。工作区超限、输出变化或中位耗时未降低都会失败。成功后得到兼容队列的回执，
额外记录 `max_abs` 和 `route_id`。路由摘要绑定任务、上下文、形状、类型、设备和步长。
摘要不包含张量内容。若候选只适用于特定专家分配，适配器必须把相应限制编码到
`context`，并在分发时按同一规则生成它。快照仅保存在内存中，应按只读数据使用。

## 服务验收之后

将 `raw` 按文件协议交接。切换时读取实际提交的回执文件原始字节，重新格式化 JSON
会改变摘要。由可信部署方核对候选实际来源，从 `verdicts/<receipt_sha256>.json`
取得对应的正式验收结果。只有 `passed=true` 且 `dry_run=false` 的匹配记录才能激活。
队列旧回执缺少 `route_id` 时需重新做本地回放。

```python
switch = StepSwitch(reference)
generation = switch.activate(0, task, case, candidate, raw, verdict, loaded_sha256=loaded_sha256)
selected = switch.resolve(args, context=context)
result = selected(*args)
generation = switch.rollback(generation)
```

一个实例管理一个算子的一条候选路径，只持有路由元数据和调用对象。步骤开始时解析一次，
不匹配则用参考实现。回滚不改变在途步骤已经取得的对象。过期版本、演练结果和不匹配的
回执均被拒绝。此接口只做进程内选择，调用方负责步骤边界和对象寿命。跨 TP 同步、
ACLGraph 重捕获和服务接线需要引擎与图执行组完成。已捕获图不会因 Python 分发改变。

## 枚举完整窗口

采样服务的 Top-K 只决定任务优先级。枚举指定算子时直接读取每个 Rank 的
`kernel_details.csv` 或 `op_summary.csv.gz`。每次提供同一窗口的完整文件和新目录。

```bash
python -m recursinfer.level0.operators.inventory --op GroupedMatmul \
  --window b64 --phase decode --rank-file 0 "$RANK0_CSV" --rank-file 1 "$RANK1_CSV" \
  --root runs/l0-op/b64
```

每个 Rank 在窗口内按算子、输入形状与类型、输出形状、输入格式、阶段分组，保留出现次数。
这些行标为 `missing tensors`。它们不能单独生成回执，也不能仅按形状与其他实验的快照关联。

## 保存与重读实际调用

以下片段接续上面的适配器。为同一采样使用独立的私有目录和单一写入进程。每次调用记录一次，
元数据和内容完全一致时累加次数。窗口、层、路由、输入或参考输出改变都会保留独立样本。

```python
from pathlib import Path
from recursinfer.level0.operators.cases import Archive

root = Path("runs/l0-op/local-replay")
archive = Archive(root)
key = archive.record("wave-1", task["operator"], phase="decode", rank=0, layer=2,
                     step=5, formats="ND", case=case, weights={1: "layer2.down"})
archive.flush()
archive = Archive(root)
resolve = {"layer2.down": weight}.__getitem__
case = archive.load(key, task, resolve)
try:
    receipt = archive.evaluate(
        key, task, reference, candidate, resolve=resolve, version=version,
        artifact_sha256=loaded_sha256, workspace_bytes=workspace_bytes,
        workspace_source="adapter", synchronize=synchronize,
    )
finally:
    archive.flush()
```

- `cases.json` 保存样本索引、步号、路由参数和最近一次回放结果。NPZ 只读写数值张量，
  禁用 pickle。引用权重由本地回调按键解析，重读时核对内容、形状、类型、步长及设备。
  只支持可无损重建的连续布局。BF16 按原始位保存，设备端特殊物理格式由可信适配器处理。
- `coverage.json` 分窗口列出观测、保存、已完成回放、缺失及拒绝次数，均按原始出现次数计。
  `unique_saved` 表示去重后的快照数，`saved_routes` 表示不同分发规格数。已完成参考计算但
  数值不符的样本同时计入回放与拒绝。加载或校验提前失败只记拒绝。失败抛出异常，不能发布成功回执。
- `workspace_source` 描述工作区字节数的获取方式，默认 `caller`。由部署方填写实测或查询来源。
  一份验证通过的样本只证明该次输入的结果，其他专家分配仍需逐样本复核。不可将原始档案放入公共队列。

## 复核 Qwen4 历史快照

[独立入口](qwen.py)仅适用于 Qwen4-35B-A3B 的 TP4、Rank 0、40 层 eager 样本。
另需 PyTorch 与 safetensors。`SOURCE` 内包含 `setup.json` 和 `rank0.safetensors`，
后者用 `l{层号}.g{1或2}.s{步号}.{x或y或gl}` 保存输入、输出及路由，并有每层的
`.type` 和权重抽样 `.w`。模型目录须含分片索引。可先用 `--layers 1` 检查首层。

```bash
python -m recursinfer.level0.operators.qwen --source "$SOURCE" --model "$MODEL" \
  --backend cpu --root runs/l0-op/rank0-cpu
```

入口重建 gate、up 各 128 行和 down 的前 128 列，核对权重抽样及 GMM1、GMM2 的路由。
仅有路由的步标为 `routing only`。M=512 不能独立证明请求阶段，保留 `eager-M512` 标签。
CPU 以 FP32 分组相乘再转 BF16，逐元素统计 `different` 和 `max_abs`。跨后端结果有差异时记录
拒绝，不能用容差放行。若环境提供 torch_npu，可在 `ASCEND_RT_VISIBLE_DEVICES` 指定一个可用逻辑设备，
使用新目录和 `--backend npu` 核对原始 GroupedMatmul。两种模式均只复核参考值，不产生上线回执。

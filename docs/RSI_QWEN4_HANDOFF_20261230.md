# RSI 算子优化需求单

- 需求批次：`RSI-QWEN4-20261230`
- 模型：`Qwen4-35B-A3B`
- 服务侧负责人：RecuRSInfer / 性能分析侧
- 算子优化负责人：算子 RSI 侧
- 目标：优化在线服务中已观测到的 GroupedMatmul 形状，并返回可自动接入的算子制品

## 1. 统一实验条件

| 项目 | 条件 |
|---|---|
| 硬件 | Ascend 910，TP2，两个 Rank |
| 精度 | BF16 激活和权重 |
| 模型长度 | `max_model_len=4096` |
| Decode 图 | 1、16、64 |
| EP | 关闭 |
| MTP | 关闭 |
| FlashComm1 | 关闭 |
| 确定性 | `HCCL_DETERMINISTIC=true` |
| 服务版本 | 以本次需求包关联的本地实验版本为准 |

本需求中的 shape 和算子数据来自：

- `RecuRSInfer/runs/l2-stream/model01/gmm-specifications.json`
- `RecuRSInfer/runs/l2-stream/baseline-20261228/report.md`
- `RecuRSInfer/runs/l2-stream/phase2/run1/opportunities.json`

## 2. RSI-001  GMM1 GroupedMatmul

- 优先级：P1

### 目标

优化 Qwen4 共享专家路径中的 GMM1 GroupedMatmul。优先覆盖 `M=8、128、512` 三个在线 shape。

### 输入输出规格

| M | 输入 A | 输入 B | 输出 | group 数 |
|---:|---|---|---|---:|
| 8 | `[8, 2048]` | `[256, 2048, 512]` | `[8, 512]` | 256 |
| 128 | `[128, 2048]` | `[256, 2048, 512]` | `[128, 512]` | 256 |
| 512 | `[512, 2048]` | `[256, 2048, 512]` | `[512, 512]` | 256 |

完整输入类型为：

```text
DT_BF16;DT_BF16;FLOAT;UINT64;FLOAT;FLOAT16;FLOAT16;INT64
```

完整 layout 为：

```text
ND;NCL;ND;ND;ND;ND;ND;ND
```

### 观测范围

- D0F0 和 D1F0
- 两个 TP2 Rank
- 每个唯一 shape 在当前规格文件中记录 640 次
- 当前证据证明原生算子可以逐元素回放，不代表已测得 RSI 候选收益
- 现有等待点 Trace 没有把 GMM1 的纯 kernel elapsed 单独拆出，RSI 需要先补齐该项基准

### RSI 需要返回

- 支持的 `M` 范围，明确是否只支持 8、128、512
- 每个 M 的算子级耗时和显存
- 与原生算子的逐元素误差
- 不支持 shape 的处理方式
- CANN、编译器和动态库依赖

## 3. RSI-002  GMM2 GroupedMatmul

- 优先级：P0

### 目标

优化 Qwen4 共享专家路径中的 GMM2 GroupedMatmul。该算子与当前共享专家下投影和合并等待点直接相关，优先级高于 GMM1。

### 输入输出规格

| M | 输入 A | 输入 B | 输出 | group 数 |
|---:|---|---|---|---:|
| 8 | `[8, 256]` | `[256, 256, 2048]` | `[8, 2048]` | 256 |
| 128 | `[128, 256]` | `[256, 256, 2048]` | `[128, 2048]` | 256 |
| 512 | `[512, 256]` | `[256, 256, 2048]` | `[512, 2048]` | 256 |

完整输入类型为：

```text
DT_BF16;DT_BF16;FLOAT;UINT64;FLOAT;FLOAT16;FLOAT16;INT64
```

完整 layout 为：

```text
ND;NCL;ND;ND;ND;ND;ND;ND
```

### 观测范围

- D0F0 和 D1F0
- 两个 TP2 Rank
- 每个唯一 shape 在当前规格文件中记录 640 次
- graph size 64 的等待点 Trace 中，GMM2 共享窗口总时长约为 38.15–39.12 μs，具体数值随 Rank 和策略变化。该数值是 Trace 窗口数据，不等同于纯 kernel elapsed
- 提前下投影改变了启动时机，但没有降低 GMM2 本身总时长，因此本需求只要求优化 GMM2 kernel，不把调度收益归因给算子

### RSI 需要返回

- 三个 M 的单算子耗时
- 算子内部是否存在 shape 特化
- 是否需要固定 group 数 256
- 输出误差和异常输入行为
- 对 BF16、TP2 和 NCL 权重 layout 的支持说明

## 4. 统一交付格式

RSI 每个需求返回一个独立版本，至少包含：

```text
op_name
version
supported_shapes
dtype
layout
tp_requirement
cann_requirement
artifact_path_or_commit
operator_benchmark
correctness_report
memory_report
fallback_behavior
```

建议同时提供 `manifest.json`，示例：

```json
{
  "op_name": "GroupedMatmul",
  "variant": "GMM2",
  "version": "rsi-20261230-001",
  "dtype": "bfloat16",
  "layout": "ND;NCL;ND;ND;ND;ND;ND;ND",
  "tp": 2,
  "supported_m": [8, 128, 512],
  "group_count": 256,
  "fallback": "native"
}
```

## 5. 我们收到制品后的验收

我们负责以下验证，不负责修改算子内核：

1. 自动加载和注册制品
2. shape、dtype、layout 和 TP 匹配
3. GMM1/GMM2 逐元素正确性
4. 算子级耗时和显存对比
5. 在线服务端到端复测
6. 双 Rank 版本一致性
7. 异常时回退 native

端到端吞吐只作为服务结果单独报告，不作为算子本身收益的替代指标。

## 6. 不属于本批次 RSI 算子优化的内容

以下内容属于服务调度或框架问题，暂不作为 RSI kernel 优化需求：

- 提前下投影
- 提前激活
- 通信与计算重叠
- native/early 图选择
- 当前 CANN 9.3 环境中的 GDN 预热 AICore 错误

这些问题由服务框架侧继续定位，并在 RSI 算子交付后独立验证。

## 7. 第二批 Trace 算子需求

以下两项已从 `model01/D0F0` 和 `model01/D1F0` 的 `op_summary.csv.gz` 中补齐了在线 shape 和算子级 Task Duration。这里的耗时是单个设备 kernel 的 Trace 时长，不是端到端请求耗时。

### RSI-003  MoeTokenUnpermute

- 优先级：P1
- 算子类型：`AI_VECTOR_CORE`
- 输入类型：`DT_BF16;INT32;DT_BF16`
- 输入 layout：`ND;ND;ND`
- 输出类型：`DT_BF16`
- 输出 layout：`ND`

| 图规格 | 输入 shape | 输出 shape | 中位耗时 | P95 耗时 | Trace 调用数 |
|---|---|---|---:|---:|---:|
| b1 | `[8,2048]; [8]; [1,8]` | `[1,2048]` | 4.07 μs | 5.258 μs | 640 |
| b16 | `[128,2048]; [128]; [16,8]` | `[16,2048]` | 7.08 μs | 7.679 μs | 640 |
| b64 | `[512,2048]; [512]; [64,8]` | `[64,2048]` | 17.22 μs | 19.316 μs | 640 |

RSI 需要返回每个图规格的单算子基准、支持的 token 映射范围和输出误差。

### RSI-004  SwiGlu

- 优先级：P2
- 算子类型：`AI_VECTOR_CORE`
- 输入 dtype：BF16
- 输入和输出 layout：ND

| 图规格 | 输入 shape | 输出 shape | 中位耗时 | P95 耗时 | Trace 调用数 |
|---|---|---|---:|---:|---:|
| b1 | `[1,512]` | `[1,256]` | 3.12 μs | 3.92 μs | 640 |
| b1 | `[8,512]` | `[8,256]` | 3.18 μs | 4.58 μs | 640 |
| b16 | `[16,512]` | `[16,256]` | 3.16 μs | 3.48 μs | 640 |
| b16 | `[128,512]` | `[128,256]` | 4.48 μs | 5.52 μs | 640 |
| b64 | `[64,512]` | `[64,256]` | 3.82 μs | 4.26 μs | 640 |
| b64 | `[512,512]` | `[512,256]` | 6.98 μs | 7.48 μs | 640 |

同一图规格同时出现两种 M，RSI 需要分别 benchmark，不能只按服务并发数归并。

## 8. 第二批的限制

- 两个算子的耗时来自 Trace Task Duration，不能直接换算为端到端收益
- `SwiGlu` 和 `MoeTokenUnpermute` 的 shape 已由 profiler 导出
- 这两项先作为 RSI 评估需求，不代表已经证明替换后能提升服务吞吐

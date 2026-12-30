# Qwen4 算子 RSI 需求单

- 需求批次：`RSI-QWEN4-20261230`
- 模型：`Qwen4-35B-A3B`
- 硬件：Ascend 910，TP2，两个 Rank
- 精度：BF16
- EP、MTP、FlashComm1：关闭
- Decode 图规格：1、16、64
- 确定性：`HCCL_DETERMINISTIC=true`

算子规格和 Trace 数据来源：

- `runs/l2-stream/model01/gmm-specifications.json`
- `runs/l2-stream/model01/{D0F0,D1F0}/insight/{b1,b16,b64}/rank{0,1}/op_summary.csv.gz`
- `runs/l2-stream/baseline-20261228/report.md`
- `runs/l2-stream/phase2/run1/opportunities.json`

## RSI-001  GMM1 GroupedMatmul

优先覆盖 `M=8、128、512`。

| M | 输入 A | 输入 B | 输出 | group 数 |
|---:|---|---|---|---:|
| 8 | `[8,2048]` | `[256,2048,512]` | `[8,512]` | 256 |
| 128 | `[128,2048]` | `[256,2048,512]` | `[128,512]` | 256 |
| 512 | `[512,2048]` | `[256,2048,512]` | `[512,512]` | 256 |

输入类型：

```text
DT_BF16;DT_BF16;FLOAT;UINT64;FLOAT;FLOAT16;FLOAT16;INT64
```

输入 layout：

```text
ND;NCL;ND;ND;ND;ND;ND;ND
```

D0F0、D1F0、两个 TP2 Rank 均观测到这些 shape。每个唯一 shape 在规格文件中记录 640 次。现有证据是原生算子逐元素回放结果，不代表已经测得 RSI 优化收益。

## RSI-002  GMM2 GroupedMatmul

优先级高于 GMM1，优先覆盖 `M=8、128、512`。

| M | 输入 A | 输入 B | 输出 | group 数 |
|---:|---|---|---|---:|
| 8 | `[8,256]` | `[256,256,2048]` | `[8,2048]` | 256 |
| 128 | `[128,256]` | `[256,256,2048]` | `[128,2048]` | 256 |
| 512 | `[512,256]` | `[256,256,2048]` | `[512,2048]` | 256 |

输入类型：

```text
DT_BF16;DT_BF16;FLOAT;UINT64;FLOAT;FLOAT16;FLOAT16;INT64
```

输入 layout：

```text
ND;NCL;ND;ND;ND;ND;ND;ND
```

D0F0、D1F0、两个 TP2 Rank 均观测到这些 shape。每个唯一 shape 在规格文件中记录 640 次。graph size 64 Trace 中，GMM2 共享窗口总时长约为 38.15–39.12 μs。该数值是 Trace 窗口数据，不等同于纯 kernel elapsed。

提前下投影只改变调度启动时机，没有降低 GMM2 本身总时长。本需求只要求优化 GMM2 kernel，不把调度收益归因给算子。

## RSI-003  MoeTokenUnpermute

算子类型为 `AI_VECTOR_CORE`。

| 图规格 | 输入 shape | 输出 shape | 输入类型 | 输入 layout | 中位耗时 | P95 耗时 | Trace 调用数 |
|---|---|---|---|---|---:|---:|---:|
| b1 | `[8,2048]; [8]; [1,8]` | `[1,2048]` | `DT_BF16;INT32;DT_BF16` | `ND;ND;ND` | 4.07 μs | 5.258 μs | 640 |
| b16 | `[128,2048]; [128]; [16,8]` | `[16,2048]` | `DT_BF16;INT32;DT_BF16` | `ND;ND;ND` | 7.08 μs | 7.679 μs | 640 |
| b64 | `[512,2048]; [512]; [64,8]` | `[64,2048]` | `DT_BF16;INT32;DT_BF16` | `ND;ND;ND` | 17.22 μs | 19.316 μs | 640 |

## RSI-004  SwiGlu

算子类型为 `AI_VECTOR_CORE`。输入和输出均为 BF16、ND。

| 图规格 | 输入 shape | 输出 shape | 中位耗时 | P95 耗时 | Trace 调用数 |
|---|---|---|---:|---:|---:|
| b1 | `[1,512]` | `[1,256]` | 3.12 μs | 3.92 μs | 640 |
| b1 | `[8,512]` | `[8,256]` | 3.18 μs | 4.58 μs | 640 |
| b16 | `[16,512]` | `[16,256]` | 3.16 μs | 3.48 μs | 640 |
| b16 | `[128,512]` | `[128,256]` | 4.48 μs | 5.52 μs | 640 |
| b64 | `[64,512]` | `[64,256]` | 3.82 μs | 4.26 μs | 640 |
| b64 | `[512,512]` | `[512,256]` | 6.98 μs | 7.48 μs | 640 |

同一图规格同时出现两种 M，需要分别 benchmark。

## RSI 交付内容

请针对每个算子和每个支持 shape 返回：

- 优化版本号或 commit
- 支持的完整 shape 集合
- dtype、layout 和 TP 约束
- 算子级基线与优化后耗时
- P50、P95 和显存占用
- 输出误差和正确性报告
- CANN、编译器和动态库依赖
- 不支持 shape 的说明

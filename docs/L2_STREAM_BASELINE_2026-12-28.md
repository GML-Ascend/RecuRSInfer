# L2 多流实验记录

日期为 2026-12-28。

## 实验目标

- 冻结主分支基线
- 复测串行、原生多流和自研多流
- 分析 Trace 等待点
- 验证提前下投影、提前激活和通信计算重叠

## 基线与环境

| 项目 | 配置 |
|---|---|
| 设备 | NPU 6、7 |
| 模型 | Qwen4-35B-A3B |
| 模型路径 | `/data_work/models/Qwen4-35B-A3B` |
| CANN | 9.3.0 |
| vLLM | 0.34.0 |
| vLLM-Ascend | 0.34.0rc1 代码环境 |
| Tensor Parallel | 2 |
| Data Parallel | 1 |
| 数据类型 | BF16 |
| seed | 20261029 |
| max_model_len | 4096 |
| max_num_seqs | 64 |
| max_num_batched_tokens | 4096 |
| Decode graph capture | 1、16、64 |
| EP | 关闭 |
| MTP | 关闭 |
| FlashComm1 | 关闭 |
| HCCL deterministic | true |

主分支和远端主分支均冻结在 `1a546299c58aa806777e43d976e8b3f78959b1f4`。
实验工作分支为 `feat/operator-verification-streams-v1`，当时 HEAD 为 `39fb1c3d943e99845ec379d9ea453f3c37a157ca`。

全模型吞吐复测使用 64 条、每条 44 token 的 reference 请求集。

```text
source  /data_work/lzx/rsi/exp_qwen4_35b/results/verify_1797991036/reference.json
sha256  f7d4ba893e75e66b6ff8459069cc58021d20004e59c57085a4261c3ddc1d63d2
```

phase2 请求集只用于已有 Trace 和等待点分析。

```text
source  runs/l2-stream/phase2/inputs.json
sha256  97ef9c65973592c5b41fc8b7b56d0c9fad3013e7d27aa62cb1a9345750786a9f
```

## 全模型复测

每个 batch 进行 5 次复测，结果使用中位数。吞吐单位为 token/s，E2E、TTFT 和 TPOT 单位为 ms。

### 汇总结果

| Batch | 串行 tok/s | 原生多流原始 tok/s | 原生多流稳定 tok/s | 串行 E2E | 原生多流稳定 E2E | 稳定吞吐变化 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 32.929 | 13.071 | 31.402 | 728.851 | 764.824 | -4.64% |
| 16 | 442.389 | 426.747 | 426.747 | 868.013 | 899.831 | -3.54% |
| 64 | 1183.620 | 1190.968 | 1190.968 | 1297.714 | 1289.707 | +0.62% |

原生多流 batch 1 的前 3 次包含懒编译开销，稳定值只使用后 2 次。该 batch 的稳定样本数为 2。

### 延迟指标

| Batch | 串行 TTFT | 原生多流 TTFT | 串行 TPOT | 原生多流 TPOT |
|---:|---:|---:|---:|---:|
| 1 | 156.939 | 185.622 | 24.528 | 25.183 |
| 16 | 158.261 | 188.472 | 30.903 | 30.981 |
| 64 | 310.761 | 316.351 | 42.890 | 42.320 |

### 原始吞吐序列

| Batch | 串行 5 次 tok/s | 原生多流 5 次 tok/s |
|---:|---|---|
| 1 | 32.331、32.875、32.929、33.618、33.284 | 11.880、12.400、13.071、30.571、32.233 |
| 16 | 439.025、431.644、445.097、444.707、442.389 | 427.476、424.759、425.512、428.248、426.747 |
| 64 | 1183.507、1183.620、1185.696、1182.035、1185.220 | 1186.499、1190.968、1192.096、1189.416、1191.578 |

串行实际开关为两张卡 `dual=false`。原生多流实际开关为两张卡 `dual=true`。所有 batch 的输出 digest 在同一模式内保持一致。

当前请求集下，原生多流只有 batch 64 出现轻微正向变化。batch 1 和 batch 16 仍低于串行基线。

## 自研多流 micro benchmark

测试使用两张卡上的本地 GMM 加 AllReduce 图对。串行和双流交替测量 5 组，调用总数为 240，输出校验为 true。

| Rank | 串行中位数 us | 双流中位数 us | 双流相对收益 |
|---:|---:|---:|---:|
| 0 | 169.948 | 140.290 | 21.14% |
| 1 | 168.288 | 134.376 | 25.24% |

该结果反映局部图对的通信计算重叠效果，尚不能代表全模型端到端收益。

## Trace 等待点

等待点分析使用 TP2、graph size 64 的 phase2 Trace，对比 `run1/native` 和 `run1/early`。
首个 `model01/D1F0` 文件因 `Ambiguous SwiGlu streams` 无法形成可靠配对，未用于结论。

### 关键等待位点

单位为 us。

| 位点 | native rank0 | native rank1 | early rank0 | early rank1 |
|---|---:|---:|---:|---:|
| Matmul → SwiGlu | 107.096 | 108.748 | 105.346 | 108.248 |
| SwiGlu → 下投影 Matmul | 37.029 | 36.159 | 无显式等待 | 无显式等待 |
| MoeTokenUnpermute → placeholder | 15.999 | 16.530 | 3.280 | 4.560 |
| EVENT WAIT → 下投影 Matmul | 12.820 | 12.990 | 13.030 | 12.640 |

### 共享窗口

| 指标 | native rank0 | native rank1 | early rank0 | early rank1 |
|---|---:|---:|---:|---:|
| 下投影开始 us | 41.65 | 40.84 | 4.48 | 4.52 |
| 下投影结束 us | 53.58 | 51.42 | 42.14 | 41.73 |
| shared ready us | 77.48 | 75.15 | 65.39 | 64.44 |
| GMM2 总时长 us | 38.71 | 38.15 | 38.95 | 39.12 |
| merge wait us | 16.00 | 16.53 | 3.28 | 4.56 |
| overlap 计数 | - | - | 160/160 | 160/160 |

### 结论

1. 提前下投影把启动点从约 41 us 提前到约 4.5 us，并把 merge wait 从约 16 us 降至约 3 至 4.6 us。
2. 提前下投影使下投影占用窗口扩大到约 37 us，GMM2 总时长没有下降，当前 Trace 只证明重叠关系成立。
3. early trace 中 activation start 约为 0.58 us，native 约为 0.62 us，提前激活的单独收益依据不足。
4. early trace 的 overlap 计数为 160/160。局部图对已观察到 21.14% 和 25.24% 收益，全模型端到端收益仍需 fresh trace 和重复测量确认。
5. 当前建议保持 native 为默认路径，自研策略使用 guarded dispatch，并在规格不匹配、版本未就绪或任一 rank 异常时回退。

## 测试与产物

L2 stream 单测结果为 23 项全部通过。

实验产物保存在被忽略的目录 `runs/l2-stream/baseline-20261228/`，其中包括：

- `manifest.json`
- `results.json`
- `report.md`
- `serial/`
- `native/`
- `self-developed-micro3/`
- `waits_phase2_native.json`
- `waits_phase2_early.json`

## 限制项

- 原生多流 batch 1 的稳定样本只有 2 次
- 原生多流第二轮稳定复测受到运行环境的 NPU 多进程启动和 Ninja 依赖问题影响，未纳入正式结果
- 原生多流独立 profiler 窗口出现 schedule warning，吞吐结果文件已正常落盘
- 等待点分析使用 phase2 已有 Trace，尚未完成同一轮全模型复测 Trace 的统一解析
- 自研多流 micro benchmark 是局部图对测试

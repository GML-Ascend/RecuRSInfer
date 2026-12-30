# Qwen4 RSI 算子接入提示

本文只描述 RSI 优化算子返回后的服务接入要求。算子优化需求见 `RSI_QWEN4_HANDOFF_20261230.md`。

## 双方职责

服务侧负责算子发现、注册、shape 匹配、正确性复测、服务复测和回退。

RSI 侧负责算子内核优化，并提供带版本和支持范围的制品。

## RSI 制品清单

每个制品需要提供：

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
```

建议附带 `manifest.json`：

```json
{
  "op_name": "GroupedMatmul",
  "variant": "GMM2",
  "version": "rsi-20261230-001",
  "dtype": "bfloat16",
  "layout": "ND;NCL;ND;ND;ND;ND;ND;ND",
  "tp": 2,
  "supported_m": [8, 128, 512],
  "group_count": 256
}
```

## 服务侧自动接入

服务启动时自动完成：

1. 读取制品和 manifest
2. 注册算子版本
3. 校验 shape、dtype、layout、TP 和 CANN 版本
4. 对支持 shape 做预热和正确性检查
5. 检查双 Rank 版本一致性

运行时按照算子名称和实际 shape 选择实现。未匹配到优化版本时使用当前原生实现。候选版本异常、超时或正确性检查失败时回退原生实现。

## 验收顺序

1. 算子级逐元素正确性
2. 算子级耗时和显存
3. 双 Rank 一致性
4. 在线服务端到端复测
5. 异常回退和请求连续性

端到端吞吐单独报告，不能替代算子级性能结果。

## 不属于 RSI kernel 需求的内容

以下属于服务框架或调度侧工作：

- 提前下投影
- 提前激活
- 通信与计算重叠
- native/early 图选择
- 当前 CANN 9.3 环境中的 GDN 预热 AICore 错误

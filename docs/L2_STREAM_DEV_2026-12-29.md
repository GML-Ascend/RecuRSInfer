# L2 Stream 开发记录 2026-12-29

## 今日交付

- 新增 `GraphRegistry`，按 decode batch 桶管理 native 和 early 图句柄。
- 选择规则固定为覆盖当前请求数的最小桶。当前配置为 `1/16/64`。
- early 图未就绪时回退 native。请求数超过最大桶时回退原生 eager 路径。
- 图选择要求发生在 decode step 边界，registry 不在请求路径捕获或修改 stream 依赖。
- 新增 worker 日志显存解析工具 `tools/graph_memory_report.py`。

## 显存结果

对比已有 Qwen4 TP2 BF16 日志，native 三个图和 sync01 中新增 early-64 图的 NPU graph memory 如下。

| Rank | native | native + early-64 | 增量 |
|---|---:|---:|---:|
| TP0 | 296.70 MiB | 310.33 MiB | 13.63 MiB |
| TP1 | 295.55 MiB | 303.73 MiB | 8.19 MiB |

该增量来自已有 `baseline-20261228/native` 与 `sync01/run1` 的差值，按日志中的 TP rank 配对。完整的 `1/16/64` early 图组仍需在同一干净进程中重新捕获后确认。

## 回归验证

- 新增 graph registry 和显存工具测试共 7 项通过。
- 全仓库单元测试共 149 项，其中原有 scope 检查暴露出新增文件没有登记在 `docs/TEAM.md`，已补齐分工表路径。
- 提交前已重新运行全量测试，149 项全部通过。

## NPU 实测状态

本日尝试在逻辑设备 `10,11` 上运行 Qwen4 TP2 多桶捕获。模型加载和扩展编译已完成，FULL graph capture 首阶段在 lightning indexer metadata 处报 `max_seqlen_q=-1`，未形成可用的三桶 early 结果。此前使用 `12,13` 的尝试映射成 8 个 worker，已停止并清理残留进程。

该错误目前作为 capture 环境或输入元数据问题保留，不能用于判断 native/early 的性能收益。已有 `sync01/run1` 的 64 桶结果继续作为今天的显存参考。

## Commit

- `4ce7989 feat: add bucketed graph registry and memory report`
- `a1130b6 docs: record bucket graph development results`
- `f066cfc docs: finalize l2 stream verification status`
- `4674135 fix: match graph memory records by rank`
- `b9ceb34 fix(qwen4): pass positive lightning metadata sequence bounds`（vllm-ascend checkout）
- `d228943 fix: record qwen4 lightning metadata compatibility patch`
- `a24ebca docs: assign qwen4 patch helper to repository scope`

## Qwen4 TP2 lightning metadata 修复复测

- 修复位置：vllm-ascend 的 `qwen4_exp/input_adapter.py`。
- `lightning_indexer_metadata` 现在显式传入正的 `max_seqlen_q` 和 `max_seqlen_k`。Q 上界沿用当前 metadata 的 query bound，K 上界取压缩 key 长度最大值，并以 1 兜底，避免 CANN 9.3 pyshim 的 `-1` 默认值。
- 复测环境：Qwen4-35B-A3B、BF16、TP2、真实 NPU 逻辑卡 `4,5`、FULL graph capture 桶 `1/16/64`。
- 复测结果：模型加载完成，FULL graph capture 已越过 lightning indexer metadata，日志中不再出现 `max_seqlen_q=-1` 或 `max_seqlen_k=-1`。随后在 GBSA metadata 阶段因当前 CANN 9.1 的 `libopapi.so` 缺少 `aclnnGenericBlockSparseAttentionMetadata` 停止，因此本次不能宣称三桶图全部捕获完成，也没有记录性能收益。
- 复现工具：`tools/patch_qwen4_lightning_metadata.py`，具备幂等补丁逻辑。对应单元测试已覆盖首次修改和重复执行行为。

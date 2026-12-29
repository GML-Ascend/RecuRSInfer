#!/usr/bin/env bash
set -eo pipefail
cd "$(dirname "$0")"
: "${MODEL:?Set MODEL to a local model directory}"
export RSI_RUN="$(realpath -m "${RSI_RUN:-runs/default}")"
mkdir -p "$RSI_RUN"
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
scheduler=()
export RSI_EXEC=decode_graph
execution=(--compilation-config '{"mode":0,"cudagraph_mode":"FULL_DECODE_ONLY","cudagraph_capture_sizes":[1,2,4,8,12,16]}')
profiler=()
if [[ "${PROFILE:-0}" == 1 ]]; then
  mkdir -p "$RSI_RUN/profile"
  settings=$(python -c 'import os,json;print(json.dumps(dict(profiler="torch",torch_profiler_dir=os.environ["RSI_RUN"]+"/profile",torch_profiler_with_stack=False,torch_profiler_record_shapes=True)))')
  profiler=(--profiler-config "$settings")
fi
cache=()
if [[ -n "${KV_BLOCKS:-}" ]]; then
  cache=(--num-gpu-blocks-override "$KV_BLOCKS")
fi
parallel=()
if [[ -n "${DP:-}" && "${DP}" != 1 ]]; then
  parallel+=(--data-parallel-size "$DP")
fi
if [[ -n "${EP:-}" && "${EP}" != 0 ]]; then
  parallel+=(--enable-expert-parallel)
fi
if [[ "${NATIVE:-0}" != 1 ]]; then
  scheduler=(--scheduler-cls recursinfer.scheduler.ReplayScheduler)
fi
model_args=()
if [[ "${RSI_QWEN4:-0}" == 1 ]]; then
  # Qwen4's PLE host table is ~19 GiB per rank; vllm-ascend forces dp_shared_memory=True once
  # DP/PCP > 1, which pins one 38 GiB shared segment in /dev/shm (16 GiB in this container) and
  # fails with aclrtHostRegisterV2 rc=107017.  The env-gated venv patch
  # (docs/patches/vllm_ascend_engram_dp_shared.patch) keeps dp_shared_memory=False, so every
  # rank pins a private HostUvaBuffer exactly like the working TP path.
  export RECURSINFER_DISABLE_DP_SHARED_MEMORY="${RECURSINFER_DISABLE_DP_SHARED_MEMORY:-1}"
  model_args=(--dtype bfloat16 --tokenizer "$MODEL/tokenizer-compat" --seed 20261029 --safetensors-load-strategy prefetch --engram-config '{"dp_shared_memory":false}')
fi
# vLLM >= 0.35 renamed the negative prefix-caching flag to --disable-prefix-caching (older builds: --no-enable-prefix-caching)
if vllm serve --help=all 2>/dev/null | grep -q -- '--disable-prefix-caching'; then
  no_prefix=(--disable-prefix-caching)
else
  no_prefix=(--no-enable-prefix-caching)
fi
ascend_args=()
if [[ -n "${RSI_EPLB_PLACEMENT_PATH:-}" ]]; then
  eplb_additional_config=$(PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}" python -c 'import json,os; print(json.dumps({"eplb_config":{"mode":os.environ.get("RSI_EPLB_MODE","static"),"load_collection_phase":os.environ.get("RSI_EPLB_PHASE","all"),"expert_placement_path":os.environ["RSI_EPLB_PLACEMENT_PATH"]}}))')
  ascend_args=(--additional-config "$eplb_additional_config")
fi
echo "$$" > "$RSI_RUN/server.pid"
exec vllm serve "$MODEL" --host 127.0.0.1 --port "${PORT:-18149}" \
  --served-model-name replay --tensor-parallel-size "${TP:-2}" "${parallel[@]}" \
  --max-model-len "${MAX_LEN:-4096}" --max-num-seqs 16 --max-num-batched-tokens "${MAX_NUM_BATCHED_TOKENS:-4096}" \
  --gpu-memory-utilization "${MEM_FRACTION:-0.78}" --language-model-only \
  --enable-chunked-prefill "${no_prefix[@]}" --no-async-scheduling \
  "${scheduler[@]}" "${cache[@]}" "${profiler[@]}" "${execution[@]}" \
  --generation-config vllm "${model_args[@]}" "${ascend_args[@]}" "$@"

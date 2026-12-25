#!/bin/bash
# Resume R15 fresh-session setup after NNAL download SSL interrupted.
set -ex
source /usr/local/Ascend/cann-9.2.1/set_env.sh
TSINGHUA=https://pypi.tuna.tsinghua.edu.cn/simple
HUAWEI_PYPI=https://repo.huaweicloud.com/repository/pypi/simple
HUAWEI_ASCEND=https://repo.huaweicloud.com/ascend/repos/pypi
PIP="sudo -E /opt/venv/bin/pip"
PY=/opt/venv/bin/python

# 2b. NNAL/ATB matching CANN 9.2.1 (resume partial download if present)
if [ ! -d /usr/local/Ascend/nnal/atb ]; then
  for i in 1 2 3 4 5 6; do
    curl -L --retry 8 --retry-delay 3 --retry-all-errors --connect-timeout 30 \
      -C - -o /opt/atomgit/nnal.run \
      "https://ascend-repo.obs.cn-east-2.myhuaweicloud.com/CANN/CANN%209.2.1/Ascend-cann-nnal_9.2.1_linux-aarch64.run" && break
    sleep 5
  done
  sudo bash -c 'source /usr/local/Ascend/cann-9.2.1/set_env.sh && bash /opt/atomgit/nnal.run --install --quiet'
fi
source /usr/local/Ascend/nnal/atb/set_env.sh

# 3. Clean baseline source snapshot via codeload tarball
cd /opt/atomgit
if [ ! -d vllm-ascend ]; then
  curl -L -sS --retry 5 --retry-delay 3 --retry-all-errors --max-time 240 \
    "https://codeload.github.com/GML-Ascend/vllm-ascend/tar.gz/refs/heads/perf/glm53-p0-mrv2-sched-opt" \
    -o /opt/atomgit/vllm-ascend.tar.gz
  mkdir -p /opt/atomgit/vllm-ascend
  tar -xzf /opt/atomgit/vllm-ascend.tar.gz --strip-components=1 -C /opt/atomgit/vllm-ascend
  cd /opt/atomgit/vllm-ascend
  git init -q
  git add -A
  git -c user.email=notebook@local -c user.name=notebook commit -qm "vllm-ascend perf/glm53-p0-mrv2-sched-opt snapshot"
fi
cd /opt/atomgit/vllm-ascend
git log -1 --oneline
$PIP install --no-cache-dir \
  -i "$TSINGHUA" --trusted-host pypi.tuna.tsinghua.edu.cn \
  --extra-index-url "$HUAWEI_ASCEND" --trusted-host repo.huaweicloud.com \
  "transformers==5.19.0" "xgrammar>=0.1.30" "compressed_tensors>=0.11.0" \
  "fastapi>=0.133.0,<0.137.0" "fastokens==0.3.5" concurrent-log-handler \
  msgpack quart numba einops pyyaml regex pybind11 flash-linear-attention-npu-a2==26.9.1
sudo -E bash -c 'source /usr/local/Ascend/cann-9.2.1/set_env.sh && cd /opt/atomgit/vllm-ascend && COMPILE_CUSTOM_KERNELS=0 /opt/venv/bin/pip install --no-cache-dir --no-build-isolation --no-deps -e .'
$PIP install --no-cache-dir -i "$TSINGHUA" --trusted-host pypi.tuna.tsinghua.edu.cn "huggingface_hub>=2.0.0,<3.0"

# 4. Download tokenizer/model. atomgit-hub pins hub 1.1.7, so temporarily downgrade/restore.
if [ ! -f /opt/atomgit/models/Qwen3-4B/config.json ]; then
  $PIP install --no-cache-dir -i "$TSINGHUA" --trusted-host pypi.tuna.tsinghua.edu.cn "huggingface_hub==1.1.7"
  $PY /opt/atomgit/dl_model.py hf_mirrors/Qwen/Qwen3-4B /opt/atomgit/models/Qwen3-4B
  $PIP install --no-cache-dir -i "$TSINGHUA" --trusted-host pypi.tuna.tsinghua.edu.cn "huggingface_hub>=2.0.0,<3.0"
fi
echo RESUME_R15_OK
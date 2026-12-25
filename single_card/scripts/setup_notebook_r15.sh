#!/bin/bash
# R15 fresh-session environment restore (new file; does not overwrite earlier scripts).
# Based on week1/scripts/setup_notebook.sh, but downloads vllm-ascend source tarball
# from codeload because git clone hit GnuTLS/HTTP2 framing errors on 2026-12-17.
set -ex
source /usr/local/Ascend/cann-9.2.1/set_env.sh
TSINGHUA=https://pypi.tuna.tsinghua.edu.cn/simple
HUAWEI_PYPI=https://repo.huaweicloud.com/repository/pypi/simple
HUAWEI_ASCEND=https://repo.huaweicloud.com/ascend/repos/pypi
PIP="sudo -E /opt/venv/bin/pip"
PY=/opt/venv/bin/python

# 1. Core PyTorch / torch-npu stack matching vllm-ascend 397f70e requirements
$PIP install --no-cache-dir \
  -i "$TSINGHUA" --trusted-host pypi.tuna.tsinghua.edu.cn \
  --extra-index-url "$HUAWEI_ASCEND" --trusted-host repo.huaweicloud.com \
  torch==2.10.0 torch-npu==2.10.0.post7 triton-ascend==3.6.0.post2 \
  torchvision==0.25.0 torchaudio==2.10.0 setuptools_scm wheel atomgit

# 2. vLLM 0.34.0 aarch64 wheel + runtime deps (Huawei PyPI mirror)
mkdir -p /tmp/whl
$PIP download --no-deps --dest /tmp/whl -i "$HUAWEI_PYPI" --trusted-host repo.huaweicloud.com vllm==0.34.0
$PY - <<'PY'
import zipfile, glob
whl = glob.glob('/tmp/whl/vllm-0.34.0*.whl')[0]
z = zipfile.ZipFile(whl)
md = [n for n in z.namelist() if n.endswith('METADATA')][0]
keep = []
for line in z.read(md).decode().splitlines():
    if not line.startswith('Requires-Dist:'):
        continue
    pkg = line.split(':', 1)[1].strip()
    if 'extra ==' in pkg:
        continue
    low = pkg.lower()
    if any(x in low for x in ['torch', 'flashinfer', 'tvm', 'tilelang', 'nvidia', 'nvtx',
                              'cutlass', 'quack', 'humming', 'tokenspeed', 'pynv', 'zentorch']):
        continue
    keep.append(pkg)
open('/tmp/vllm_deps.txt', 'w').write('\n'.join(keep))
print('deps', len(keep))
PY
$PIP install --no-cache-dir \
  -i "$TSINGHUA" --trusted-host pypi.tuna.tsinghua.edu.cn \
  --extra-index-url "$HUAWEI_ASCEND" --trusted-host repo.huaweicloud.com \
  -r /tmp/vllm_deps.txt
$PIP install --no-cache-dir --no-deps /tmp/whl/vllm-0.34.0-*.whl
if [ -f /opt/venv/lib/python3.11/site-packages/vllm/cumem_allocator.abi3.so ]; then
  sudo mv /opt/venv/lib/python3.11/site-packages/vllm/cumem_allocator.abi3.so \
          /opt/venv/lib/python3.11/site-packages/vllm/cumem_allocator.abi3.so.disabled
fi

# 2b. NNAL/ATB matching CANN 9.2.1
if [ ! -d /usr/local/Ascend/nnal/atb ]; then
  curl -L -sS -o /opt/atomgit/nnal.run \
    "https://ascend-repo.obs.cn-east-2.myhuaweicloud.com/CANN/CANN%209.2.1/Ascend-cann-nnal_9.2.1_linux-aarch64.run"
  sudo bash -c 'source /usr/local/Ascend/cann-9.2.1/set_env.sh && bash /opt/atomgit/nnal.run --install --quiet'
fi
source /usr/local/Ascend/nnal/atb/set_env.sh

# 3. Clean baseline source snapshot: GML-Ascend/vllm-ascend @ perf/glm53-p0-mrv2-sched-opt
cd /opt/atomgit
if [ ! -d vllm-ascend ]; then
  curl -L -sS --max-time 180 \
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
echo SETUP_R15_OK
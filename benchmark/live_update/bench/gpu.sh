#!/usr/bin/env bash
set -euo pipefail
Q=$(realpath "$1")
shift
if (($# == 0)); then set -- cold warm live both; fi
vp=${BENCH_SYSTEM_ROOT:-}
if [[ -z "$vp" ]]; then
    : "${BENCH_IMAGE:?Set BENCH_IMAGE to the SGLang container image}"
    : "${BENCH_DEPS:?Set BENCH_DEPS to the offline wheel directory containing unpack.py}"
    : "${BENCH_MODEL:?Set BENCH_MODEL to the Qwen3-0.6B folder}"
fi
img=${BENCH_IMAGE:-"$vp/sqsh/sglang-nightly-dev-20261119-6b374a55.sqsh"}
deps=${BENCH_DEPS:-"$vp/upstream_try_20261007/sglang_vmm_fd/wc20_ep16_deepep_eplb_20261209/deps"}
model=${BENCH_MODEL:-"$vp/models/Qwen3-0.6B"}
runid=${BENCH_RUN_ID:-"${SLURM_JOB_ID:?Run inside a Slurm allocation}"}
[[ "$runid" =~ ^[a-zA-Z0-9_-]+$ ]]
mkdir "$Q/results/$runid"
srun -N1 -n1 --gpus-per-node=2 -c16 --mem=144G --container-image="$img" \
    --container-mounts="$Q:/bench:ro,$model:/model:ro,$deps:/deps:ro,$Q/results/$runid:/output:rw" \
    --container-workdir=/tmp --no-container-mount-home --no-container-remap-root \
    --container-writable --no-container-entrypoint bash -s "$runid" "$@" <<'INNER'
set -euo pipefail
export BENCH_RUN_ID=$1; shift
d=$(mktemp -d /tmp/agent-bench.XXXXXXXX)
cd "$d"; mkdir shim
printf 'from orjson import *\n' > shim/meteorjson.py
unset CC CXX SGLANG_LIVE_UPDATE_PKG_ROOT SGLANG_LIVE_UPDATE_RECORD_DIR HF_TOKEN HUGGING_FACE_HUB_TOKEN HTTP_PROXY HTTPS_PROXY ALL_PROXY http_proxy https_proxy all_proxy SGLANG_IS_IN_CI SGLANG_LIVE_UPDATE_CUDA_GRAPH
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export NO_PROXY=localhost,127.0.0.1 no_proxy=localhost,127.0.0.1 NCCL_RAS_ENABLE=0
export PATH="/opt/sglang/bin:$PATH" MODEL=/model TP=2 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export SGLANG_SKIP_SGL_KERNEL_VERSION_CHECK=1 SGLANG_UNIFIED_RADIX_TREE_CORE_BACKEND=python SGLANG_PROFILE_V2=0
export SGLANG_ENABLE_CUDA_GRAPH_DEDUP=0 PYTHONUNBUFFERED=1
(cd /bench; sha256sum --check --quiet SHA256SUMS)
nvidia-smi --query-gpu=uuid,name,driver_version,memory.total --format=csv | tee /output/hardware.csv
cat /bench/spec.json > /output/spec.json
sha256sum /bench/SHA256SUMS /model/{tokenizer_config.json,model.safetensors,config.json} | tee /output/inputs.sha256
/opt/sglang/bin/python -I /deps/unpack.py "$d/wheels" | tee /output/dependencies.txt | tail -1
res=0
for lane in "$@"; do
    case "$lane" in cold|warm|live|both) ;; *) echo "Unknown lane $lane"; exit 2;; esac
    cd "$d"; mkdir "$lane"; cd "$lane"; mkdir home tmp
    export LANE="$lane" ARTIFACTS=/output/"$lane"
    mkdir "$ARTIFACTS"
    export HOME="$PWD/home" TMPDIR="$PWD/tmp" XDG_CACHE_HOME="$PWD/home/cache"
    export SGLANG_JIT_CACHE_DIR="$PWD/cache/jit" SGLANG_CACHE_DIR="$PWD/cache/sgl"
    export TRITON_CACHE_DIR="$PWD/cache/triton" FLASHINFER_WORKSPACE_BASE="$PWD/cache"
    export TORCHINDUCTOR_CACHE_DIR="$PWD/cache/inductor" CUDA_CACHE_PATH="$PWD/cache/cuda"
    export SGLANG_CUTE_AOT_CACHE_DIR="$PWD/cache/cute" SGLANG_DG_CACHE_DIR="$PWD/cache/dg" DG_JIT_CACHE_DIR="$PWD/cache/dg"
    export SGLANG_WEIGHT_CACHE_SOCKET_TEMPLATE="$PWD/{device_uuid}.sock" SGLANG_WEIGHT_CACHE_READY_TEMPLATE="$PWD/{device_uuid}.ready"
    export PYTHONPATH="$PWD/python:$d/wheels:$d/shim:/opt/sglang/lib/python3.12/site-packages"
    tar -xzf /bench/both.tgz
    echo START "$lane" "$(date -u +%s)"
    rc=0
    /opt/sglang/bin/python -B /bench/runner/run.py || rc=$?
    echo FINISH "$lane" "$rc" "$(date -u +%s)"
    if ((rc)); then res=$rc;fi
done
exit "$res"
INNER

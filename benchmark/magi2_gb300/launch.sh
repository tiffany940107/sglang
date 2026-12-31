#!/usr/bin/env bash
# One process per tray. Each server spawns four local workers.
set -euo pipefail
umask 077
stage=$(cd "$(dirname "$0")" && pwd -P)
export GB8_NODE=$1 GB8_MASTER=$2 GB8_SECOND=$3 MODEL_PATH=$4 BENCH_OUT=$5
[[ "$GB8_NODE" =~ ^[01]$ && "$GB8_MASTER" != "$GB8_SECOND" ]]
[[ "$MODEL_PATH" = /* && -d "$MODEL_PATH" && "$BENCH_OUT" = /* ]]
export GB8_OVERLAP=1 SGLANG_MAGI2_SM103_EP_OVERLAP=1
export SGLANG_MAGI2_ASYM_KV_OFFLOAD=fallback SGLANG_MAGI2_MHC_PREPACK=0
export SGLANG_MAGI2_MHC_TF32=0 SGLANG_MAGI2_FUSE_ATTN_POST=0
unset SGLANG_MAGI2_SM103_FP8_MOE
case "$(cat "$stage/profile")" in
    baseline)
        export GB8_MODE=sol SGLANG_MAGI2_BASE_TIER=fp8_experts_fast
        export SGLANG_MAGI2_LONGCHENG=0
        ;;
    optimized)
        export GB8_MODE=sol2 SGLANG_MAGI2_BASE_TIER=nvfp4_cost
        export SGLANG_MAGI2_LONGCHENG=1 SGLANG_MAGI2_LONGCHENG_LAYERS=all
        export SGLANG_MAGI2_MOE_SCHEDULE=parallel SGLANG_MAGI2_LC_DEFER=1
        export SGLANG_MAGI2_LC_OUTER=1 SGLANG_MAGI2_LC_DENSE=1 SGLANG_MAGI2_LC_RING_CE=0
        export SOL2_BETA=1.35 SOL2_HEAD_CHUNK=8
        ;;
    *) echo "Unknown profile" >&2; exit 2 ;;
esac
log="$BENCH_OUT/node-$GB8_NODE"
mkdir -p "$BENCH_OUT"
mkdir "$log" # Reject stale output and concurrent runs.
nvidia-smi -q > "$log/gpu.txt"
nvidia-smi topo -m > "$log/topology.txt"
export LOCAL_SIZE=4 LOCAL_WORLD_SIZE=4
export PYTORCH_ALLOC_CONF=expandable_segments:True
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 OMP_NUM_THREADS=4 MAX_JOBS=4
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export PYTHONPATH="$stage/src${PYTHONPATH:+:$PYTHONPATH}"
work=$(mktemp -d)
export TORCH_EXTENSIONS_DIR="$work/extensions" XDG_CACHE_HOME="$work/cache"
export TRITON_CACHE_DIR="$work/triton" HF_HOME="$work/hf"
cd "$work"
python3 -m pip list --disable-pip-version-check --format=freeze > "$log/packages.txt"
exec python3 -Bu "$stage/driver.py"

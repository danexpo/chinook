#!/usr/bin/env bash
# Launcher for fnfl-qwen4 llama-server (Qwen4-35B-A3B UD-Q8_K_XL + MTP Q8_0 + CPU vision).
# Ensure both V100 GPUs are free before launching.
# Default: 4 shared slots, 1,048,576 pooled q8 KV cells (64 pages of 16,384 = 4x full 262,144/slot),
# ~28.9 GiB / 32 GiB per V100 (~2.2 GiB/card free after graphs), CPU vision, direct peer P2P routes,
# staged prompt HC up, grouped prompt dense, 6-gram lookup drafting, and evict-only host-RAM state cache.
set -euo pipefail

FNFL_DIR="${FNFL_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
MODEL_DIR="${MODEL_DIR:-${FNFL_DIR}/models/qwen4-35b-a3b-q8}"
BIN="${FNFL_DIR}/build-fnfl-dev/bin/llama-server"

HOST="${FNFL_HOST:-127.0.0.1}"
PORT="${FNFL_PORT:-8082}"
SLOTS="${FNFL_PARALLEL:-4}"
CTX="${FNFL_CTX:-1048576}"
DFLASH2="${FNFL_DFLASH2:-}"
DFLASH2_TAP="${FNFL_DFLASH2_TAP:-block-input}"
DFLASH2_TAU="${FNFL_DFLASH2_TAU:-ev}"
DFLASH2_RETRIEVE="${FNFL_DFLASH2_RETRIEVE:-32}"
HYBRID="${FNFL_HYBRID:-0}"
MTP_TAU="${FNFL_MTP_TAU:-ev}"
SPEC_D="${FNFL_SPEC_D:-$([ -n "$DFLASH2" ] && echo 7 || echo 3)}"
ADAPTIVE_D="${FNFL_ADAPTIVE_D:-1}"
LOOKUP="${FNFL_LOOKUP:-6}"
PROMPT_CACHE="${FNFL_PC:-evict}"
CACHE_RAM="${FNFL_CACHE_RAM:-8192}"
PC_MIN_TOKENS="${FNFL_PC_MIN_TOKENS:-1024}"
WRITER_PAUSE_MS="${FNFL_WRITER_PAUSE_MS:-100}"
REASONING_BUDGET="${FNFL_REASONING_BUDGET:-16384}"
TEMP="${FNFL_TEMP:-1.0}"
TOP_P="${FNFL_TOP_P:-0.95}"
TOP_K="${FNFL_TOP_K:-20}"
MIN_P="${FNFL_MIN_P:-0.0}"

# Dual-V100: scaled CUDA launch queues (PXA, +4-10% prefill); an explicit CUDA_SCALE_LAUNCH_QUEUES wins
export CUDA_SCALE_LAUNCH_QUEUES="${CUDA_SCALE_LAUNCH_QUEUES:-4x}"
export LD_LIBRARY_PATH="${FNFL_DIR}/build-fnfl-dev/bin:/usr/local/cuda-12.9/lib64:/usr/local/cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

DFLASH2_ARGS=()
if [ -n "$DFLASH2" ]; then
  DFLASH2_ARGS=(--fnfl-dflash2 "$DFLASH2" --fnfl-dflash2-tap "$DFLASH2_TAP" --fnfl-dflash2-tau "$DFLASH2_TAU" --fnfl-dflash2-retrieve "$DFLASH2_RETRIEVE")
  if [ "$HYBRID" = "1" ] || [ "$HYBRID" = "on" ] || [ "$HYBRID" = "true" ]; then
    DFLASH2_ARGS+=(--fnfl-hybrid)
    if [ -n "$MTP_TAU" ] && [ "$MTP_TAU" != "0" ] && [ "$MTP_TAU" != "off" ]; then
      DFLASH2_ARGS+=(--fnfl-mtp-tau "$MTP_TAU")
    fi
  fi
elif [ -n "$MTP_TAU" ] && [ "$MTP_TAU" != "0" ] && [ "$MTP_TAU" != "off" ]; then
  DFLASH2_ARGS=(--fnfl-mtp-tau "$MTP_TAU")
fi

PC_ARGS=()
if [ "$PROMPT_CACHE" = "evict" ]; then
  PC_ARGS=(--fnfl-pc-evict-only --cache-ram "$CACHE_RAM" --fnfl-pc-min-tokens "$PC_MIN_TOKENS")
elif [ "$PROMPT_CACHE" = "1" ] || [ "$PROMPT_CACHE" = "all" ]; then
  PC_ARGS=(--fnfl-pc --cache-ram "$CACHE_RAM" --fnfl-pc-min-tokens "$PC_MIN_TOKENS")
fi

exec "$BIN" \
  --host "$HOST" \
  --port "$PORT" \
  --alias qwen4-35b-a3b \
  -m "${MODEL_DIR}/Qwen4-35B-A3B-UD-Q8_K_XL-00001-of-00002.gguf" \
  -md "${MODEL_DIR}/mtp-Qwen4-35B-A3B-Q8_0.gguf" \
  --fnfl-draft-subset "${FNFL_DIR}/models/draft-vocab-qwen3.8-flash-next.txt" \
  --mmproj "${MODEL_DIR}/mmproj-BF16.gguf" \
  --fnfl-vision-host \
  --fnfl-vision-host-threads 8 \
  --fnfl-spec-d "$SPEC_D" \
  --fnfl-adaptive-d "$ADAPTIVE_D" \
  --fnfl-draft-attention sparse \
  --fnfl-ple-table lazy \
  --fnfl-writer-pause-ms "$WRITER_PAUSE_MS" \
  --fnfl-graph-copy-skip on \
  --fnfl-hc-up-staged on \
  --fnfl-dense-grouped on \
  --fnfl-lookup "$LOOKUP" \
  "${DFLASH2_ARGS[@]}" \
  "${PC_ARGS[@]}" \
  --jinja \
  -np "$SLOTS" \
  -c "$CTX" \
  --reasoning-budget "$REASONING_BUDGET" \
  --temp "$TEMP" \
  --top-p "$TOP_P" \
  --top-k "$TOP_K" \
  --min-p "$MIN_P" \
  --metrics \
  --slots \
  "$@"

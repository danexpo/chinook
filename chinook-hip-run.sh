#!/usr/bin/env bash
# Launcher for Chinook (AMD RDNA2 HIP build: 2x RX 6900 XT 16GB, gfx1030 / ROCm 7.2+)
# Runs Qwen4-35B-A3B UD-Q4_K_XL (with bundled blk.40 MTP) 100% resident in VRAM (~11 GiB/card),
# with 2-slot or 4-slot pooled Q8 KV (2 MiB ROCm VMM pages), adaptive MTP depth, EV tau gating,
# and 6-gram lookup drafting.
set -euo pipefail

CHINOOK_DIR="${CHINOOK_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)}"
MODEL_PATH="${MODEL_PATH:-${CHINOOK_DIR}/models/qwen4-35b-a3b/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf}"
BIN="${CHINOOK_BIN:-${CHINOOK_DIR}/build-chinook-hip/bin/llama-server}"
if [ ! -x "$BIN" ] && [ -x "${CHINOOK_DIR}/build-fnfl-hip/bin/llama-server" ]; then
  BIN="${CHINOOK_DIR}/build-fnfl-hip/bin/llama-server"
fi
MMPROJ_PATH="${CHINOOK_MMPROJ:-}"
VISION_THREADS="${CHINOOK_VISION_THREADS:-8}"
PC_MODE="${CHINOOK_PC:-evict}"
CACHE_RAM="${CHINOOK_CACHE_RAM:-8192}"
PC_MIN_TOKENS="${CHINOOK_PC_MIN_TOKENS:-1024}"

HOST="${CHINOOK_HOST:-127.0.0.1}"
PORT="${CHINOOK_PORT:-8080}"
SLOTS="${CHINOOK_PARALLEL:-2}"
CTX="${CHINOOK_CTX:-32768}"
SPEC_D="${CHINOOK_SPEC_D:-4}"
ADAPTIVE_D="${CHINOOK_ADAPTIVE_D:-1}"
MTP_TAU="${CHINOOK_MTP_TAU:-ev}"
LOOKUP="${CHINOOK_LOOKUP:-6}"
REASONING_BUDGET="${CHINOOK_REASONING_BUDGET:-16384}"
TEMP="${CHINOOK_TEMP:-1.0}"
TOP_P="${CHINOOK_TOP_P:-0.95}"
TOP_K="${CHINOOK_TOP_K:-20}"
MIN_P="${CHINOOK_MIN_P:-0.0}"

# Mandatory on 2x RX 6900 XT (gfx1030) for reliable PCIe P2P coherent ring exchanges
export HSA_ENABLE_SDMA=0
export HSA_USERPTR_FOR_PAGED_MEM=0
# Chinook autoconfig knobs, passed through only when set (export of an unset name exports nothing):
# CHINOOK_AUTOCONFIG=0 (off), CHINOOK_HOST_EMBD=1|0 (qwen35 token_embd in host RAM: force|never),
# CHINOOK_NO_AUTO_MMPROJ=1 (no sibling mmproj-BF16.gguf), CHINOOK_EXPLAIN=1 (print CHINOOK_PLAN and exit)
export CHINOOK_AUTOCONFIG CHINOOK_HOST_EMBD CHINOOK_NO_AUTO_MMPROJ CHINOOK_EXPLAIN
export LD_LIBRARY_PATH="$(dirname "$BIN"):${ROCM_PATH:-/opt/rocm}/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

TAU_ARGS=()
if [ -n "$MTP_TAU" ] && [ "$MTP_TAU" != "0" ] && [ "$MTP_TAU" != "off" ]; then
  TAU_ARGS=(--fnfl-mtp-tau "$MTP_TAU")
fi

VISION_ARGS=()
if [ -n "$MMPROJ_PATH" ]; then
  VISION_ARGS=(--mmproj "$MMPROJ_PATH" --fnfl-vision-host --fnfl-vision-host-threads "$VISION_THREADS")
fi

PC_ARGS=()
case "$PC_MODE" in
  evict|evict-only)
    PC_ARGS=(--fnfl-pc-evict-only --cache-ram "$CACHE_RAM" --fnfl-pc-min-tokens "$PC_MIN_TOKENS")
    ;;
  on|1|always)
    PC_ARGS=(--fnfl-pc --cache-ram "$CACHE_RAM" --fnfl-pc-min-tokens "$PC_MIN_TOKENS")
    ;;
  off|0|none|"")
    ;;
  *)
    echo "Unknown CHINOOK_PC='$PC_MODE' (expected: evict, on, off)" >&2
    exit 1
    ;;
esac

exec "$BIN" \
  --host "$HOST" \
  --port "$PORT" \
  --alias qwen4-35b-a3b \
  -m "$MODEL_PATH" \
  "${VISION_ARGS[@]}" \
  --fnfl-draft-subset "${CHINOOK_DIR}/models/draft-vocab-qwen3.8-flash-next.txt" \
  --fnfl-spec-d "$SPEC_D" \
  --fnfl-adaptive-d "$ADAPTIVE_D" \
  "${TAU_ARGS[@]}" \
  "${PC_ARGS[@]}" \
  --fnfl-draft-attention sparse \
  --fnfl-ple-table lazy \
  --fnfl-lookup "$LOOKUP" \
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

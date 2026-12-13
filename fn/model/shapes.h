#pragma once

// Model shapes for qwen4exp targets:
//   - default (FNFL_MODEL_QWEN4):            Qwen4-35B-A3B (40L, D=2048, 256 experts, top-8)
//   - FNFL_MODEL_FLASH_NEXT (FNFL_MODEL_FN): Qwen3.8-Flash-Next (48L, D=2560, 512 experts, top-10)
//   - FNFL_MODEL_FLASH_NEXT_CODER (FNFL_MODEL_FN): Qwen3.8-Flash-Next Coder pruned (48L, D=2560, 256 target / 512 draft experts, top-10)

#include <cstdint>

namespace fn {

constexpr const char * arch = "qwen4exp";

#ifdef FNFL_MODEL_FN
constexpr int32_t n_layer = 48;
constexpr int32_t n_embd = 2560; // D
constexpr int32_t n_ctx_train = 262144;

constexpr int32_t n_hc = 4; // hyper-connection streams
constexpr int32_t n_hc_lowrank = 320;

constexpr int32_t n_head = 24;
constexpr int32_t n_head_kv = 2;
constexpr int32_t n_embd_head = 256; // key and value length
constexpr int32_t full_attn_interval = 4;

#ifdef FNFL_MODEL_FLASH_NEXT_CODER
constexpr int32_t n_expert = 256;
constexpr int32_t n_expert_draft = 512;
#else
constexpr int32_t n_expert = 512;
constexpr int32_t n_expert_draft = 512;
#endif
constexpr int32_t n_expert_used = 10;
constexpr int32_t n_expert_used_train = 10; // the checkpoint's expert_used_count (Eq. 4's k_train)
constexpr int32_t n_ff_expert = 640;
constexpr int32_t n_ff_shared = 640;

constexpr int32_t ssm_d_conv = 4;
constexpr int32_t ssm_d_state = 128;
constexpr int32_t ssm_n_group = 16;
constexpr int32_t ssm_dt_rank = 48;
constexpr int32_t ssm_d_inner = 6144;
#else
constexpr int32_t n_layer = 40;
constexpr int32_t n_embd = 2048; // D
constexpr int32_t n_ctx_train = 1048576;

constexpr int32_t n_hc = 4; // hyper-connection streams
constexpr int32_t n_hc_lowrank = 256;

constexpr int32_t n_head = 16;
constexpr int32_t n_head_kv = 2;
constexpr int32_t n_embd_head = 256; // key and value length
constexpr int32_t full_attn_interval = 4;

constexpr int32_t n_expert = 256;
constexpr int32_t n_expert_draft = 256;
#ifndef FNFL_QWEN4_TOPK
#define FNFL_QWEN4_TOPK 8
#endif
constexpr int32_t n_expert_used = FNFL_QWEN4_TOPK; // routed experts a token (FNFL_QWEN4_TOPK; the checkpoint's: 8)
constexpr int32_t n_expert_used_train = 8;          // the checkpoint's expert_used_count (Eq. 4's k_train)
static_assert(n_expert_used >= 1 && n_expert_used <= 16,
              "FNFL_QWEN4_TOPK is 1..16 (down's 5-row dn_smem fits Volta's 96 KiB up to 16)");
#if defined(FNFL_HIP) || defined(FNFL_SMEM_64K) || defined(FNFL_PASCAL) || defined(FNFL_TURING)
// down's routing capacity (experts.cu dn_smem<5>, ~95 KiB at top-k 16) needs Volta's 96 KiB a block
static_assert(n_expert_used <= 8, "FNFL_QWEN4_TOPK above 8 is Volta-only (96 KiB shared memory a block): not for "
                                  "HIP, Turing (64 KiB) or Pascal (48 KiB)");
#endif
constexpr int32_t n_ff_expert = 512;
constexpr int32_t n_ff_shared = 512;

constexpr int32_t ssm_d_conv = 4;
constexpr int32_t ssm_d_state = 128;
constexpr int32_t ssm_n_group = 16;
constexpr int32_t ssm_dt_rank = 32;
constexpr int32_t ssm_d_inner = 4096;
#endif

constexpr float rms_eps = 1e-6f;

static_assert(n_layer % full_attn_interval == 0, "full-attention layers must tile the layer sequence");
static_assert(n_head % n_head_kv == 0, "query heads must group over the KV heads");

} // namespace fn

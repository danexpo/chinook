#pragma once

// P1 (lab-ctxcp, <internal-notes> notes/02): the state blob's wire format - what a slot's
// dump holds so the server's prompt cache can hand it to a slot later and prefiller::begin restores
// from it exactly as from a prompt-end checkpoint whose KV survived. Host-only by construction: the
// format, the section plan and every check run with no CUDA (fnfl-safety state-blob-test); the
// CUDA-side dump/adopt read and write device classes *through* a plan this file computes.
//
// A blob is: ctx_blob_head, its section table (n_secs entries), payload to 64-byte alignment. One
// section per (class, part, card) with bytes, in canonical order (ctx_class_names); the state
// section (cls kState) first, both cards, holding a checkpoint's bytes (model::checkpoint_bytes:
// the GDN states and histories and the draft's retained carry) - the same bytes prefiller::save
// writes into a ck_ entry, so adopt can memcpy a state section into a book slot and record it.
//
// A cell-linear part (a KV K/V, the q8 scales, an index keys part) dumps its rows [0, n): prefix
// bytes = cap / cells * n, required exact; every other part dumps whole (summaries tables, GDN and
// convolution state classes - small, capacity-sized). Adopt refuses any plan whose capacities
// differ from the blob's: q8-vs-bf16 or a different geometry never cross-loads (fmt guards too).

#include "fn/model/state.h"

#include <cstdint>
#include <string>
#include <vector>

namespace fn::runtime {

constexpr uint32_t ctx_blob_magic   = 0x31425346u;  // 'FSB1' little-endian
constexpr uint32_t ctx_blob_version = 2;            // v2: carries 256-bit engine_fp and 64-bit tok_xxh64
constexpr int32_t  ctx_cls_state    = -1;           // the checkpoint's bytes, not a reserved class
constexpr int32_t  ctx_sec_align    = 64;
constexpr size_t   ctx_fp_bytes     = 32;           // SHA-256 identity digest width

// the resident KV format at dump; adopt requires equality (a blob is format-bound)
enum class ctx_kv_fmt : int32_t { unknown = 0, resident_bf16 = 1, resident_q8 = 2, host_tier = 3 };

struct ctx_blob_head {
    uint32_t magic = ctx_blob_magic, version = ctx_blob_version;
    int32_t  fmt = 0;             // ctx_kv_fmt
    int32_t  pad_ = 0;
    int64_t  cells = 0;           // a slot's capacity at dump (state_params::n_cells)
    int64_t  n = 0;               // processed rows dumped: 1 .. cells
    uint64_t key = 0;             // the slot's prompt_key (FNV-1a) over the n tokens
    int64_t  draft_n = 0, index_n = 0;
    int64_t  prompt_len = 0;      // the ledger's prompt_len (guard only)
    uint32_t cur = 0;             // the ledger's committed slot (SR1)
    int32_t  gdn_steps = -1;      // ME11: the checkpoint's selector steps (ck_gdn_steps_)
    int64_t  state_bytes = 0;     // model::checkpoint_bytes at dump (a state section, a card)
    int32_t  n_secs = 0;
    int32_t  pad2_ = 0;
    uint64_t tok_xxh64 = 0;       // independent XXH64 over tok[0..n) (128-bit prefix check with key)
    uint8_t  engine_fp[ctx_fp_bytes] = {}; // SHA-256 identity: model/weights/adapters/build/backend/state config
    // the n_secs ctx_blob_sec follow the header; payload from ctx_payload_off
};
static_assert(sizeof(ctx_blob_head) <= 256, "ctx_blob_head must fit in the 256-byte header region");

bool        ctx_fp_nonzero(const uint8_t fp[ctx_fp_bytes]);
uint64_t    ctx_fp_u64(const uint8_t fp[ctx_fp_bytes]);
std::string ctx_fp_hex(const uint8_t fp[ctx_fp_bytes], size_t n_bytes = 8);

struct ctx_blob_sec {
    int32_t cls = 0;   // index into the canonical class order, or ctx_cls_state
    int32_t part = 0;  // index into buffer_class::parts (0 for a state section)
    int32_t card = 0;
    int64_t cap = 0;   // the part's capacity bytes on this card at dump (cross-check at adopt)
    int64_t bytes = 0; // payload bytes in this blob (prefix or whole)
    int64_t offset = 0; // from the blob's start, after the header table
};

// canonical class order (the dump walks state_class over these, in this order; absent classes are
// skipped and their ids carry no sections); the order target::clear_slot's list walks (target.cpp
// :963-1033), plus the draft index classes clear_slot leaves to the draft's own life. ME1's tier
// classes are never in the list: a tier-backed slot is refused before any plan is built.
const std::vector<const char *> & ctx_class_names();

// how a part dumps, by (class, part) name (state.cpp:140-260 names the parts): rows of a cell-
// linear part follow one of the slot's three counters; state tables dump whole; a weight copy
// (the draft indexer's GGUF copies) belongs to the load, never to a prompt.
enum class ctx_part_mode { skip, whole, rows_n, rows_draft, rows_index, summaries_n, summaries_index };
ctx_part_mode ctx_part_dump_mode(const std::string & cls, const std::string & part);

// the slot's three counters a plan reads (ledger's n, the draft's and the index's positions)
struct ctx_rows {
    int64_t n = 0, draft_n = 0, index_n = 0;
};

// build the section plan and the blob's total size. classes[i] is ctx_class_names()[i]'s reserved
// class plan (nullptr: absent). n: 1..cells. state_bytes: model::checkpoint_bytes at dump.
// Fails when n is out of range, a cell-linear part's capacity is not a multiple of cells, or a
// class plan is present but empty on both cards, or a mode's counter is outside 0 .. cells.
bool ctx_blob_plan(std::vector<ctx_blob_sec> & secs, int64_t & total,
                   const std::vector<const model::buffer_class *> & classes, int64_t cells,
                   const ctx_rows & rows, int64_t state_bytes, std::string & err);

// header + table at dst (dst's own bytes; payload regions untouched), then the read-back helpers.
// read_head validates magic/version and the table's shape: offsets increasing, aligned, sections
// inside total, one per (cls, part, card) at most. A total under the header (or a null blob) refuses
// before any byte is read, so a truncated file never reads past its mapping.
void ctx_blob_write(uint8_t * dst, const ctx_blob_head & head, const std::vector<ctx_blob_sec> & secs);
bool ctx_blob_read(const uint8_t * blob, int64_t total, ctx_blob_head & head,
                   std::vector<ctx_blob_sec> & secs, std::string & err);
inline int64_t ctx_blob_table_bytes(int32_t n_secs) {
    return 256 + int64_t(n_secs) * sizeof(ctx_blob_sec); // header padded to 256, then the table
}
inline uint64_t ctx_blob_align(int64_t v) { return (uint64_t(v) + (ctx_sec_align - 1)) & ~uint64_t(ctx_sec_align - 1); }

// the bytes a read-back blob actually spans: the header table (aligned) or the last section's end,
// whichever is larger; equals ctx_blob_plan's total for a planned blob. A container that stores blobs
// (fn/runtime/cartridge_store.h) checks it against its own payload length: a blob must not claim
// bytes past the container, and a container carries no slack past its blob.
int64_t ctx_blob_extent(const ctx_blob_head & head, const std::vector<ctx_blob_sec> & secs);

// adopt-side refusal without touching the slot: the blob's engine_fp matches expected_fp (non-zero),
// cells/fmt/state_bytes equal this engine's, every section's (cls, part, card) exists in this engine's
// plans with cap equal to the blob's, and n is inside this engine's cells.
bool ctx_blob_adopt_check(const ctx_blob_head & head, const std::vector<ctx_blob_sec> & secs,
                          const std::vector<const model::buffer_class *> & classes, int64_t cells,
                          ctx_kv_fmt fmt, int64_t state_bytes, const uint8_t expected_fp[ctx_fp_bytes],
                          std::string & err);

// P1a host checks (no CUDA): fnfl-safety state-blob-test
bool ctx_blob_self_test(std::string & report);

}  // namespace fn::runtime

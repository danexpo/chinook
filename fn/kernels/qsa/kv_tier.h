#pragma once

// ME1: the device steps of the host-backed KV tier (fn/model/kv_tier.h runs them; the 16 GB configuration). The whole K
// and V history of every attention layer stays in mapped pinned host memory; the device holds a recent window of each
// layer and one gather area a card. An attention launch (attend.h; draft.h's DA-TC in its sparse form) reads a cell c
// at k_cache + c * 256 for the cell IDs its selection body names and writes its new cells at depth + t, so the tier
// hands it a k_cache whose cells lo .. lo + W - 1 are the window's, and a copy of the body whose block IDs below lo
// are remapped to the gathered copies of those blocks. The launches, their order of cells and their arithmetic are
// unchanged: a row reads the same K and V values in the same order as from a resident cache (kv-tier-test checks the
// outputs bitwise).
//
// Contract:
//   remap:  one CTA of 1,024 threads. In: the B rows' selection bodies (qsa.h's layout; DA-TC's sparse body is the
//           same form) and their byte offsets [B + 1], lo (a multiple of 4) and base. Out: the body with every
//           whole-block ID b < lo / 4 replaced by base + s, where s is b's slot among the distinct such blocks of
//           all B rows in ascending block order (a union for the transport only: each row keeps its own blocks, order
//           and tail), list[s] = b, count = the slots; every other word copied. A tail cell below lo, more than
//           max_gather distinct blocks, or a block ID the dedup table cannot place set err_bit in err; every cell
//           below lo is then pointed at cell lo (block lo / 4) and count is 0, so the attention reads only window
//           cells in a round that fails on its error word.
//   gather: the count blocks of list copied from the host history into the gather area, K and V, slot s at cells
//           4 s .. 4 s + 3 (the block's cells in order). 16-byte integer copies; bitwise.
//   shapes: B in 1 .. max_rows (8); lo in 0 .. max_tier_cells; at most max_gather slots (8 rows x 512 blocks); cells
//           of 256 16-bit values (BF16 for the target, F16 for the draft; the copy does not look at them).
//   budget: remap reads B x 2,068 bytes and writes as much. The distinct blocks below lo are found in an
//           open-addressed shared table of dedup_entries words (32 KiB: fits RDNA's 64 KiB LDS and Pascal's 48 KiB),
//           sized by the round (at most max_gather blocks, load <= 1/2) and not by lo, then sorted in place (bitonic),
//           so the dedup is O(1) a block at any context length (1,048,576 cells and past it); one CTA. gather moves
//           4 KB a slot from host memory over PCIe (zero-copy loads, many CTAs to keep enough reads in flight).
//
// Block-4 clock-LRU cache (remap_lru, gather_lru, gather_q8; opt-in, kv_tier::enable_lru): a layer's persistent
// device cache of `slots` blocks (cache slot s at cells 4 s .. 4 s + 3 of the cache area, read by the launch as block
// ID base + s), kept across rounds:
//   remap_lru: one CTA of 1,024 threads. The distinct blocks below lo / 4 of the B rows (the dedup above, ascending).
//           A block in the cache (block_to_slot[b] >= 0) is a hit: its slot is pinned for the round and its reference
//           bit set; no transfer. The misses, in ascending block order, take victims from the clock: from the hand,
//           a slot pinned this round is skipped, a slot with its reference bit set has it cleared and is skipped,
//           otherwise it is the next victim (pinned; its old block, if any, evicted from block_to_slot). The hand
//           ends past the last victim. The victims' tables are updated, (block, slot) appended to the gather list,
//           every block ID b < lo / 4 of the body replaced by base + block_to_slot[b], and the counters (hits, misses,
//           evictions) advanced. The parallel sweep (1,024 slots a step, a CTA scan) makes the same choices as the
//           one-slot-at-a-time clock (fnfl-kv-tier-lru-test checks it against a CPU model, table for table). The
//           errors are remap's, plus more distinct blocks than slots; on an error no table changes, the gather list
//           is empty and the body is pointed at the window as above.
//   gather_lru: the gather list's blocks, 16-bit cells (BF16 / F16), host history to their cache slots.
//   gather_q8: the same for the KV8 format (kv_q8.cuh): a block's int8 codes, K and V (1,024 bytes each: half of a
//           BF16 block), and its cells' four FP16 group scales each (8 bytes a cell), K and V, from the host scale
//           rows (the layer's pointer, base + 4 o, and the host stride) to the cache's (its pointer and stride).
//   invalidation: lru_invalidate_from(b0) drops every cached block >= b0 (a rollback, a truncation, a window moved
//           down over cached blocks, host cells rewritten); lru_reset drops every block, clears the reference bits
//           and the hand (a reset or the arena reused by a prompt's staging).
//   shapes: slots a multiple of 32 in min_cache_slots .. max_cache_slots; the block_to_slot table covers n_blocks
//           blocks (lo / 4 <= n_blocks); a round's distinct blocks below lo at most min(slots, max_gather).
//   budget: the remap's 32 KiB dedup table plus a pin bitmap of max_cache_slots bits (2 KiB); the tables
//           4 n_blocks + 5 slots + 32 bytes. A hit moves nothing over PCIe; a miss moves 4 KiB (BF16) or 2,112 bytes
//           (Q8) a block.

#include "fn/kernels/qsa/qsa.h"

#include <cstdint>

namespace fn::qsa::tier {

constexpr int32_t cell_values = 256;                                // a cell's 16-bit values (one KV head)
constexpr int32_t max_gather = max_rows * top_blocks;              // 4,096 blocks
constexpr int32_t max_body_words = max_rows * max_row_words;       // 8 rows of the longest row
constexpr int32_t gather_cells = max_gather * ratio;               // 16,384
constexpr int32_t max_tier_cells = 1048576;                        // 1M cells: the tier's own ceiling
constexpr int32_t max_tier_blocks = max_tier_cells / ratio;        // 262,144 blocks
constexpr int32_t dedup_entries = 2 * max_gather;                  // 8,192 words, 32 KiB of shared memory
constexpr int32_t min_cache_slots = 1024;                          // the sweep's step
constexpr int32_t max_cache_slots = 16384;                         // 64K cells; the pin bitmap's 2 KiB
constexpr int32_t q8_cell_bytes = cell_values;                     // int8 codes a cell
constexpr int32_t q8_cell_scales = 4;                              // FP16 group-64 scales a cell and layer

static_assert(max_tier_cells % ratio == 0, "whole blocks");
static_assert((dedup_entries & (dedup_entries - 1)) == 0, "the dedup table is a power of two");

struct remap_args {
    const uint32_t * body;   // the rows' selection body (device)
    const int32_t * offsets; // [rows + 1] its byte offsets (device)
    int32_t rows;
    int32_t lo;              // cells below lo are not in the window (lo % 4 == 0)
    int32_t base;            // the remapped ID of slot 0
    uint32_t * out_body;     // [max_body_words]
    int32_t * table;         // unused since the shared dedup (kept for the tables part's layout); may be null
    int32_t * list;          // [max_gather] slot -> block
    int32_t * count;         // [1]
    unsigned long long * total; // optional [1]: += count (the blocks gathered, for the counters)
    uint32_t * err;          // the card's error word
    uint32_t err_bit;
    // ME3 (the graphs): optional device word; when set, lo is *lo_d (read on the device) and the remapped ID of slot 0
    // is base + *lo_d / 4 (base then the window-independent part). At lo 0 the body is copied unchanged, count 0
    const int64_t * lo_d = nullptr;
};

struct gather_args {
    const int32_t * list;
    const int32_t * count;
    const uint16_t * host_k; // [cells][256] device-visible pinned host memory
    const uint16_t * host_v;
    uint16_t * area_k;       // [gather_cells][256] device memory
    uint16_t * area_v;
};

// a layer's LRU cache tables (device memory; lru_reset before first use)
struct lru_tables {
    int32_t * block_to_slot = nullptr;       // [n_blocks] -1: not cached
    int32_t * slot_to_block = nullptr;       // [slots] -1: empty
    uint8_t * slot_ref = nullptr;            // [slots] the clock's reference bits
    int32_t * clock_hand = nullptr;          // [1]
    unsigned long long * stats = nullptr;    // [3] hits, misses, evictions (distinct blocks a round)
    int32_t slots = 0;
    int32_t n_blocks = 0;
};

enum lru_stat : int32_t { lru_hits = 0, lru_misses = 1, lru_evictions = 2, lru_n_stats = 3 };

// the bytes of one layer's tables, and their carving from one device allocation of that size (256-byte aligned)
int64_t lru_table_bytes(int32_t slots, int32_t n_blocks);
bool lru_bind(void * mem, int32_t slots, int32_t n_blocks, lru_tables & out);

struct remap_lru_args {
    const uint32_t * body;
    const int32_t * offsets;
    int32_t rows;
    int32_t lo;
    int32_t base;            // the remapped ID of cache slot 0 (graph mode: plus *lo_d / 4, as remap)
    uint32_t * out_body;     // [max_body_words]
    lru_tables t;
    int32_t * gather_block;  // [max_gather] the misses' blocks
    int32_t * gather_slot;   // [max_gather] their cache slots
    int32_t * count;         // [1] the misses
    unsigned long long * total; // optional [1]: += the misses
    uint32_t * err;
    uint32_t err_bit;
    const int64_t * lo_d = nullptr;
};

struct gather_lru_args {
    const int32_t * gather_block;
    const int32_t * gather_slot;
    const int32_t * count;
    const uint16_t * host_k; // [cells][256] device-visible pinned host memory
    const uint16_t * host_v;
    uint16_t * cache_k;      // [4 slots][256] the cache area
    uint16_t * cache_v;
};

struct gather_q8_args {
    const int32_t * gather_block;
    const int32_t * gather_slot;
    const int32_t * count;
    const int8_t * host_k;         // [cells][256] codes, device-visible pinned host memory
    const int8_t * host_v;
    const uint16_t * host_k_scale; // the layer's scales: cell c's group g at [c * host_scale_stride + g]
    const uint16_t * host_v_scale;
    int32_t host_scale_stride;     // FP16 a cell (kv8::scale_stride in the model's layout; >= 4, a multiple of 4)
    int8_t * cache_k;              // [4 slots][256]
    int8_t * cache_v;
    uint16_t * cache_k_scale;      // cache cell c's group g at [c * cache_scale_stride + g]
    uint16_t * cache_v_scale;
    int32_t cache_scale_stride;
};

// Enqueue on stream; false (nothing enqueued) for arguments outside the contract or a failed launch
bool remap(const remap_args & a, void * stream);
bool gather(const gather_args & a, void * stream);
bool remap_lru(const remap_lru_args & a, void * stream);
bool gather_lru(const gather_lru_args & a, void * stream);
bool gather_q8(const gather_q8_args & a, void * stream);
bool lru_reset(const lru_tables & t, void * stream);
bool lru_invalidate_from(const lru_tables & t, int32_t first_block, void * stream);
bool lru_reset_stats(const lru_tables & t, void * stream);

} // namespace fn::qsa::tier

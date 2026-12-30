#pragma once

// fn::model: what FNFL holds once the model is loaded (R1). Per card: the weights in one allocation, laid out region by
// region as fn/model/placement.h and fn/loader/loader.h say; every state and workspace class in its own allocation,
// sized by fn/model/state.h; the host PLE table stays mapped, pinned in place with --ple-table full (PN1). fn::runtime
// holds one model. No CUDA type appears here.

#include "fn/model/placement.h"
#include "fn/model/state.h"
#include "fn/xchg/xchg.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace fn::model {

// One device allocation; frees itself on its device. The owner must outlive every queued GPU consumer (callers drain
// both devices before a model is destroyed).
class device_buffer {
  public:
    device_buffer() = default;
    ~device_buffer();
    device_buffer(const device_buffer &) = delete;
    device_buffer & operator=(const device_buffer &) = delete;
    device_buffer(device_buffer && o) noexcept;
    device_buffer & operator=(device_buffer && o) noexcept;

    // false (and err set) when cudaMalloc fails; the buffer stays empty
    bool allocate(int32_t device, size_t bytes, std::string & err);
    // ME1: pinned host memory instead (cudaHostAlloc, portable): the device reads and writes it by copies (UVA,
    // cudaMemcpyDefault)
    // mapped: also mapped into the device address space (cudaHostAllocMapped; under UVA at the host address)
    bool allocate_host(int32_t device, size_t bytes, std::string & err, bool mapped = false);
    // ME2b: a non-owning view of device memory another owner allocated and frees (the expert pool's lent region);
    // release forgets it
    void view(int32_t device, uint8_t * p, size_t bytes);
    void release();

    uint8_t * data() const { return p_; }
    size_t size() const { return n_; }
    int32_t device() const { return dev_; }
    bool host() const { return host_; }

  private:
    int32_t dev_ = -1;
    uint8_t * p_ = nullptr;
    size_t n_ = 0;
    bool host_ = false;
    bool owned_ = true;
};

// An owned, page-aligned anonymous host allocation (mmap; transparent huge pages asked for): the PLE table when the
// loader converts it at load (a Q5_0 or Q5_1 table held as Q8_0), so the pin and the warm see whole pages of their own
class host_table {
  public:
    host_table() = default;
    ~host_table();
    host_table(const host_table &) = delete;
    host_table & operator=(const host_table &) = delete;

    // false (and err set) when the mapping fails; the table stays empty
    bool allocate(uint64_t bytes, std::string & err);
    void release();
    uint8_t * data() const { return p_; }
    uint64_t size() const { return n_; }

  private:
    uint8_t * p_ = nullptr;
    uint64_t n_ = 0;  // the bytes asked for
    uint64_t map_ = 0; // the mapping's bytes (page-rounded)
};

// A read-only mapping of a whole file (the GGUF shards and the draft file).
class mapped_file {
  public:
    mapped_file() = default;
    ~mapped_file();
    mapped_file(const mapped_file &) = delete;
    mapped_file & operator=(const mapped_file &) = delete;

    bool open(const std::string & path, std::string & err);
    const uint8_t * data() const { return p_; }
    uint64_t size() const { return n_; }
    const std::string & path() const { return path_; }

  private:
    std::string path_;
    const uint8_t * p_ = nullptr;
    uint64_t n_ = 0;
};

// A weight region on one card: a tensor alone, or the tensors that share a kernel layout (HC down with its inject,
// EX1 gate with its up).
struct region_place {
    layout lay = layout::gguf;
    int32_t members[2] = {-1, -1}; // tensors[] indices; members[1] = -1 for a single tensor
    int64_t offset = 0;            // in the card's weight allocation, 256-byte aligned
    int64_t bytes = 0;
    // ME1: cached, a target routed-expert region the expert cache holds in host memory (no device bytes; region_ptr
    // is null); alias, on one device (model::single) card 1's copy of a tensor replicated whole on both cards, which
    // reads card 0's region (no device bytes of its own)
    bool cached = false;
    bool alias = false;
    // TTTS1: a tensor outside this box's window (model::win): no device bytes, region_ptr null
    bool    absent     = false;
};

class kv_pool;

// A reserved buffer class (fn/model/state.h): one allocation per card, its parts at buffer_class::offset. MU1: a pooled
// class of a multi-slot load is a view of its slot's virtual range in the KV pool (pool set): only its mapped pages
// and its fixed parts hold memory (live_bytes)
struct reserved_class {
    buffer_class plan;
    device_buffer buf[2];
    const kv_pool * pool = nullptr; // MU1: the pool whose virtual range buf views, null: an allocation of its own
    int32_t pool_slot = -1;

    uint8_t * part_ptr(int32_t p, int32_t card) const;
    // the bytes of part p on card that hold memory now: the part's bytes, or (pooled) its mapped prefix
    int64_t live_bytes(int32_t p, int32_t card) const;
};

// TTTS2: how the loader turns a tensor's file bytes into its resident bytes, both exact: none (a copy or the layout's
// repack); f32_bf16, an F32 tensor whose every value is a BF16 value, held as BF16 (each value's high 16 bits, refused
// when a low half is not zero). TTTS3: TTTS2's q8_f32 (the PLE key and value widened to F32 rows) is gone; they stay
// Q8_0
// ggml-org Q4_K_M: q5_0_q8_0 (exact: Q5_0's scale and its codes - 16) and q5_1_q8_0 (requantized) for the PLE host
// table and the PLE key/value; q4_k_bf16, q5_k_bf16 and q6_k_bf16 (decoded, rounded to BF16) for the BF16-read
// tensors (GDN alpha and beta, the indexer projections)
// GSQ-RCO (ISTA-DASLab Qwen4-35B-A3B-GSQ-RCO): iq1_s_q8_0 and iq1_m_q8_0 (routed gate/up and down: no IQ1 codec),
// iq2_xxs_q8_0 .. iq3_s_q8_0 (routed down: no IQ down codec), each 256-value block decoded (fn/quant/decode) and
// requantized to 8 Q8_0 blocks; bf16_q8_0 also takes a BF16 PLE host table (ngram-BF16.gguf)
// q4_k_q5_k (exact): a Q4_K super-block as Q5_K, the same d, dmin, scales and low nibbles with zero fifth bits
enum class src_conv : uint8_t {
    none,
    f32_bf16,
    bf16_q8_0,
    q8_bf16,
    q5_k_q8_0,
    q4_k_q8_0,
    q6_k_q8_0,
    iq4_xs_q8_0,
    bf16_f32,
    q5_0_q8_0,
    q5_1_q8_0,
    q4_k_bf16,
    q5_k_bf16,
    q6_k_bf16,
    iq1_s_q8_0,
    iq1_m_q8_0,
    iq2_xxs_q8_0,
    iq2_xs_q8_0,
    iq2_s_q8_0,
    iq3_xxs_q8_0,
    iq3_s_q8_0,
    q4_k_q5_k,  // ggml-org Q4_K_M's Q4_K routed down for EX1 (no Q4_K down codec): exact, Q5_K with zero fifth bits
    q8_0_q5_k,  // HR3 (PR E, FNFL_DRAFT_EXPERTS_Q5K=1): the MTP draft's Q8_0 routed experts requantized Q5_K (lossy)
};

// Where one tensor's bytes come from: its file mapping and data offset (set by the loader at open).
struct tensor_source {
    const mapped_file * file = nullptr;
    uint64_t offset = 0;
    int64_t             row_bytes = 0;  // bytes of one GGUF row (ne0 elements), in the file's format
    // TTTS2: the file's format geometry (its header's block) and the conversion to the resident format (tensor_place,
    // model::tp); 0: the resident format's (no conversion)
    int32_t             src_blk = 0, src_bb = 0;
    src_conv            conv      = src_conv::none;
    std::string         file_type; // original GGUF type_name (for load-time LoRA merge before src_conv)
    // Load-time LoRA merged bytes owned by model::lora_owned (already in resident format, conv == none)
    const uint8_t *     owned       = nullptr;
    uint64_t            owned_bytes = 0;
    // TTTS1 (split-test, fn/loader fill_weights_synth): the tensor's whole GGUF bytes in host memory, read in place of
    // the mapping while set (no model data); null: the mapping
    const uint8_t *     synth     = nullptr;
    // Per-expert F32 tensor scales (e.g. NVFP4 companion *.scale tensor [n_expert]); empty means 1.0f
    std::vector<float>  exp_scales;

    const uint8_t * data() const {
        if (synth != nullptr) return synth;
        if (owned != nullptr) return owned;
        return file != nullptr ? file->data() + offset : nullptr;
    }
};

constexpr int64_t region_align = 256;

class model {
  public:
    int32_t device[2] = {-1, -1};
    // ME1: both logical cards on one device (device[0] == device[1]): no peer access, one copy of the replicated
    // tensors; expert_cache: the target's routed experts are not placed on the device (fn/runtime/expert_cache.h)
    bool single = false;
    bool expert_cache = false;
    // MEKV (--kv-host, one or two devices): the host-backed KV tier (fn/model/kv_tier.h): the target and draft KV in
    // host
    // memory; ME3 (--kv-window): its window in cells (kv_tier::window_cells by default)
    bool kv_host = false;
    int32_t kv_window = 32768;
    // VISH (--fnfl-vision-host): the projector's encoder runs on the host's CPU (fn/vision/host_vision.h), so
    // its weight and work classes are host-placed; threads is the encoder's worker count
    bool vision_host = false;
    int32_t vision_host_threads = 8;
    int32_t vision_host_slice = 1;   // VISH: encoder blocks one host read step finishes
    int32_t vision_host_cpus = 0;    // VISH: cores the host encoder threads are confined to (0: unset)
    bool    vision_host_f16 = false; // VISH: the graphs multiply half-width weights
    int32_t vision_host_cache_mb = 1024; // VISH: host-RAM LRU cache budget in MiB for merged image embeddings (0 off)
    // KV8 (--fnfl-kv-format q8): the target KV classes hold the 8-bit format (state_params::kv_q8), set by
    // reserve_state
    bool kv_q8 = false;
    // Feature #13 (--fnfl-qsa-cert / CHINOOK_QSA_CERT=1): opt-in SYM_INT8 coarse summary storage allocated
    bool qsa_cert = false;
    // Skip loading/converting/allocating the MTP draft block (blk.<n_layer>) when MTP drafting is off
    bool skip_draft = false;
    // TTTS1: the layers and extras this box holds (fn/model/state.h window; the loader's load_params::win), and the
    // cells a slot of the reservation (reserve_state's state_params::n_cells)
    window  win;
    int32_t n_cells = 0;
    // Resolved prefill chunk capacity (rows) for PB1 arena, PF1 staging, and VIS1 lane 0 (set by open_model/reserve_state)
    int32_t prompt_chunk_rows = prefill_stage_rows;

    struct lora_stamp {
        std::string path;
        float       scale = 1.0f;
        int64_t     size  = 0;
        int64_t     mtime_sec  = 0;
        int64_t     mtime_nsec = 0;
    };

    std::vector<std::unique_ptr<mapped_file>> files; // target shards, then the draft file
    std::vector<std::unique_ptr<std::vector<uint8_t>>> lora_owned; // host buffers of LoRA-merged tensors
    std::vector<lora_stamp> lora_stamps;             // adapter metadata included in source_fingerprint()
    std::vector<tensor_source> sources;              // per tensors[] entry
    std::vector<int32_t> region_of;                  // per tensors[] entry; -1 for the host PLE table

    // ME7: this load's placement entries: placement.h's tensors with the MTP draft's routed expert tensors resolved
    // from the draft file (Q8_0 as placed, or the opt-in Q2_0: fn/loader open_model), and the cards' weight bytes
    // they sum to. Empty before open_model; tp(t) is the entry every loader reader and the draft take
    std::vector<tensor_place> place;
    int64_t placed_card_bytes[2] = {weight_card_bytes[0], weight_card_bytes[1]};
    const char * draft_expert_format = "Q8_0"; // ME7: the draft's routed gate/up/down format, as resolved
    const tensor_place & tp(int32_t t) const { return place.empty() ? tensors[t] : place[size_t(t)]; }

    std::vector<region_place> regions[2]; // per card, indexed like placement regions
    int64_t weight_bytes[2] = {0, 0};     // the regions' bytes, without alignment gaps
    int64_t weight_alloc[2] = {0, 0};     // the allocation, with them
    device_buffer weights[2];

    // ggml-org Q4_K_M: the PLE table converted at load (a Q5_0 or Q5_1 file table held as Q8_0), empty when the table
    // stays in its mapping. Declared before ple_pin and ple_warm, so it is unmapped after both let go of it
    host_table ple_owned;
    // the PLE table (host): in its mapping, or ple_owned's bytes
    const uint8_t * ple_table = nullptr;
    uint64_t ple_bytes = 0;
    std::string ple_source_path; // file path that supplied per_layer_token_embd.weight (model shard or --fnfl-ple-gguf)
    // PN1: its pin (fn/runtime/ple_host.h ple_pin) when the residency is full, null when lazy. Held type-erased because
    // fn/model sits below fn/runtime; declared after files, so it unregisters before the mapping is unmapped.
    std::shared_ptr<void> ple_pin;
    // STALL: the lazy table's background warm (fn/runtime/ple_host.h ple_warm), null when off or pinned. Declared
    // last of the two, so its thread stops before the pin and the mapping go
    std::shared_ptr<void> ple_warm;

    // GGUF keys the state sizes need
    int32_t ple_conv_kernel = 0;
    int32_t ple_ngram = 0;

    // MU1: the slots (1..4; fn/model/state.h slot_class) and, with more than one, the shared KV pool. Declared before
    // the classes, which hold views of its ranges, so it is destroyed after them
    int32_t n_slots = 1;
    std::unique_ptr<kv_pool> pool;

    // every buffer beside the weights, in reservation order (fn/model/state.h), and the exchange rings; MU1: with more
    // than one slot, slot 0's slot classes are here and slot s's (s >= 1) in slot_state[s - 1]
    std::vector<std::unique_ptr<reserved_class>> state;
    std::vector<std::vector<std::unique_ptr<reserved_class>>> slot_state;
    std::unique_ptr<fn::xchg::rings> rings;

    // per tensors[] entry: 1 once fn::model::pack_dense has repacked it on both cards into DP2's layout (LP1)
    std::vector<uint8_t> dense_packed;

    // device address of a tensor's region on a card (nullptr when the card holds none of it)
    uint8_t * region_ptr(int32_t tensor, int32_t card) const;
    // the tensor's index in placement.h, -1 when absent
    static int32_t find(const char * name);
    // a reserved class by name, nullptr when absent; MU1: a slot class is the bound slot's (slot_scope)
    const reserved_class * state_class(const std::string & name) const;
    // MU1: the slot whose slot classes state_class resolves (0 unless a slot_scope is open)
    int32_t bound_slot() const { return bound_; }

    model();
    ~model();
    model(const model &) = delete;
    model & operator=(const model &) = delete;

  private:
    friend class slot_scope;
    mutable int32_t bound_ = 0;
};

// MU1: while it lives, m.state_class resolves slot s's slot classes (a slot's frame is resolved and cleared under it);
// scopes nest, each restoring the slot it found
class slot_scope {
  public:
    slot_scope(const model & m, int32_t s) : m_(m), prev_(m.bound_) { m.bound_ = s; }
    ~slot_scope() { m_.bound_ = prev_; }
    slot_scope(const slot_scope &) = delete;
    slot_scope & operator=(const slot_scope &) = delete;

  private:
    const model & m_;
    int32_t prev_;
};

// TTTS3: the PLE key and value's placed format, and whether the taps are F32 (UD-Q4_K_XL), from the placed formats:
// the one rule for the pass's weights (pass.cpp) and the state's replica sizes (loader::file_state_params)
fn::ple::kv_fmt ple_kv_of(const model & m);
bool            ple_conv32_of(const model & m);
// TTTS6: the target's attention and GDN dense matrices all Q8_0 (UD-Q4_K_XL): the joint rounds, the joint draft step
// and the joint catch-up then take the dense Q8_0 instances (fn::dense product_args::q8)
bool            dense_q8_of(const model & m);

} // namespace fn::model

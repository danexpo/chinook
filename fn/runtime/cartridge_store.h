#pragma once

// PoC Stream F: the persistent NVMe cartridge store - FSB1 state blobs (fn/runtime/state_blob.h) kept on disk across
// process restarts, content-addressed by (model fingerprint, prefix hash, n tokens), so a repo's "brain" (a long
// system prompt plus files, prefilled once) restores from NVMe instead of being prefilled again. Host-only (POSIX).
//
// One file a cartridge, named after its key (<model_fp:016x>-<prefix_hash:016x>-<n_tokens>.fnc). A file is:
//
//   [cart_head, padded to cart_payload_off = 4096 bytes][payload: the FSB1 blob, payload_bytes]
//
// The payload starts on a page boundary, so a mapping's payload pointer is page-aligned (registrable for a DMA H2D
// copy, and FSB1's 64-byte section offsets stay 64-byte aligned in memory). Integrity is two XXH64 sums: payload_sum
// over the payload, head_sum over the header bytes before it (payload_sum included), so a scan validates every
// header without reading payloads and an open validates the payload too.
//
// Writes are atomic: a temp file in the store's directory (".tmp-<pid>-<seq>"), written, optionally fsync'd, then
// rename(2)d over the final name (and the directory fsync'd); a crash leaves the old file or the new one, never a
// torn one, and scan() deletes stale temp files. Reads map the file (PROT_READ, MAP_PRIVATE) with MADV_SEQUENTIAL and
// MADV_WILLNEED, and hand back a mapped_cartridge whose data() is the FSB1 blob in place: ctx_blob_read() and a
// cudaMemcpy H2D read it with no host copy. Unlinking a mapped file (eviction, a rewrite) leaves the mapping valid.
//
// Quota: the store keeps the bytes of its files (header included) at or under quota_bytes, evicting least-recently-
// used cartridges first; last_used is the file's atime, set explicitly on every open (utimensat, so noatime and
// relatime mounts keep it too), so LRU order survives a restart. A file that fails its checks (bad magic or version,
// header sum, truncated or extended, payload sum, not an FSB1 blob, a name that disagrees with its key) is
// quarantined: deleted and counted, never served.

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace fn::runtime {

struct ctx_blob_head;
struct ctx_blob_sec;

constexpr uint32_t cart_magic       = 0x31434e46u;  // 'FNC1' little-endian
constexpr uint32_t cart_version     = 1;
constexpr int64_t  cart_payload_off = 4096;          // header region; the payload starts on a page boundary

// XXH64 (the reference algorithm, seed 0 by default): the store's integrity sum. Streaming state for a payload
// written in pieces; xxh64() for one span.
struct xxh64_state {
    uint64_t v[4]     = {0, 0, 0, 0};
    uint64_t total    = 0;
    uint64_t seed     = 0;
    uint8_t  buf[32]  = {};
    uint32_t buf_n    = 0;
};
void     xxh64_reset(xxh64_state & s, uint64_t seed = 0);
void     xxh64_update(xxh64_state & s, const void * data, size_t n);
uint64_t xxh64_digest(const xxh64_state & s);
uint64_t xxh64(const void * data, size_t n, uint64_t seed = 0);

struct cart_key {
    uint64_t model_fp    = 0;  // the weights and engine geometry the blob belongs to (fmt, cells, classes)
    uint64_t prefix_hash = 0;  // the token prefix's hash (the server's prompt_key over n_tokens)
    int64_t  n_tokens    = 0;
    bool operator==(const cart_key & o) const {
        return model_fp == o.model_fp && prefix_hash == o.prefix_hash && n_tokens == o.n_tokens;
    }
};

struct cart_head {
    uint32_t magic = cart_magic, version = cart_version;
    uint32_t head_bytes = sizeof(cart_head);
    uint32_t flags = 0;
    cart_key key;
    int64_t  payload_off   = cart_payload_off;
    int64_t  payload_bytes = 0;
    int64_t  created_ns    = 0;   // CLOCK_REALTIME at write
    uint64_t payload_sum   = 0;   // XXH64 of the payload
    uint64_t head_sum      = 0;   // XXH64 of this struct's bytes before head_sum (must stay the last field)
};

struct cart_entry {
    cart_key    key;
    int64_t     payload_bytes = 0;
    int64_t     size_bytes    = 0;  // the file's bytes (header region + payload)
    int64_t     last_used_ns  = 0;  // atime, CLOCK_REALTIME
    int64_t     created_ns    = 0;  // header created_ns, to avoid quarantining a concurrently replaced entry
    std::string path;
};

// A staged temp file written and fsync'd outside the store's index lock, ready for commit_put().
struct cart_staged {
    cart_key    key;
    std::string tmp_path;
    int64_t     payload_bytes = 0;
    uint64_t    file_bytes    = 0;
    int64_t     created_ns    = 0;
};

// a read-only view of one cartridge: the whole file mapped, data() the FSB1 blob. Move-only; unmaps at destruction.
class mapped_cartridge {
public:
    mapped_cartridge() = default;
    ~mapped_cartridge();
    mapped_cartridge(mapped_cartridge && o) noexcept;
    mapped_cartridge & operator=(mapped_cartridge && o) noexcept;
    mapped_cartridge(const mapped_cartridge &) = delete;
    mapped_cartridge & operator=(const mapped_cartridge &) = delete;

    bool            valid() const { return map_ != nullptr; }
    const uint8_t * data() const { return map_ ? map_ + cart_payload_off : nullptr; }
    int64_t         size() const { return head_.payload_bytes; }
    const cart_head & head() const { return head_; }
    // ctx_blob_read over the mapped payload, in place
    bool blob(ctx_blob_head & head, std::vector<ctx_blob_sec> & secs, std::string & err) const;
    void reset();

private:
    friend class cartridge_store;
    const uint8_t * map_     = nullptr;
    size_t          map_len_ = 0;
    cart_head       head_;
};

struct cartridge_store_cfg {
    std::string dir;                    // created if missing (one level, mode 0700)
    uint64_t    quota_bytes    = 0;     // 0: unlimited
    bool        durable        = true;  // fsync the temp file and the directory around rename(2)
    bool        require_fsb1   = true;  // put() and open() refuse a payload ctx_blob_read() refuses
    bool        exclusive_lock = false; // acquire non-blocking flock(LOCK_EX) on <dir>/.lock for process ownership
};

struct cartridge_stats {
    int64_t n_put = 0, n_hit = 0, n_miss = 0, n_evicted = 0, n_quarantined = 0, n_tmp_removed = 0;
    int64_t bytes_evicted = 0;
};

class cartridge_store {
public:
    cartridge_store() = default;
    ~cartridge_store();
    cartridge_store(const cartridge_store &) = delete;
    cartridge_store & operator=(const cartridge_store &) = delete;

    // open the directory and scan() it
    bool init(const cartridge_store_cfg & cfg, std::string & err);
    void close();

    // rebuild the index from the directory: delete stale temp files, validate every header (magic, version, head_sum,
    // file length, name against key), quarantine the bad, then evict down to the quota. Payloads are not read.
    bool scan(std::string & err);

    // write a cartridge atomically (replacing an existing one with the same key), then evict LRU to the quota. The
    // payload is one FSB1 blob of bytes length. Refuses a payload larger than the quota.
    bool put(const cart_key & key, const void * payload, int64_t bytes, std::string & err);

    // split put() for non-blocking background writers: prepare_put() validates, hashes, writes, and fsyncs the temp
    // file without mutating idx_/used_; commit_put() picks eviction victims, renames into place, and updates the
    // index; finish_put() unlinks evicted victims, fsyncs the directory, and touches atime outside the lock.
    bool prepare_put(const cart_key & key, const void * payload, int64_t bytes, cart_staged & out, std::string & err);
    bool commit_put(cart_staged & staged, std::string & err);
    bool commit_put_locked(cart_staged & staged, std::vector<std::string> & victims_out, std::string & path_out,
                           int64_t & atime_ns_out, std::string & err);
    void finish_put(const std::vector<std::string> & victims, const std::string & committed_path, int64_t atime_ns) const;

    // map a cartridge. verify: XXH64 over the payload against payload_sum (reads every page; the restore benchmark's
    // cost). A failed check quarantines the file. Updates last_used.
    bool open(const cart_key & key, mapped_cartridge & out, bool verify, std::string & err);

    // split open() so payload verification can run outside the index lock: open_mapped() mmaps + checks the header
    // and touches atime; verify_mapped() checks payload XXH64 + FSB1; quarantine_entry() drops+unlinks if still current.
    bool open_mapped(const cart_key & key, mapped_cartridge & out, std::string & err);
    bool verify_mapped(const mapped_cartridge & m, std::string & err) const;
    bool quarantine_entry(const cart_key & key, int64_t expected_created_ns, bool adjust_hit_to_miss = false);
    void record_miss() { ++st_.n_miss; }

    // refresh LRU atime on an already-present entry without rewriting it
    bool touch_key(const cart_key & key);

    // the longest cached prefix: candidates are (n_tokens, prefix_hash) pairs for prefixes of one prompt; returns the
    // index of the largest n_tokens present for model_fp, or -1
    int32_t best_prefix(uint64_t model_fp, const std::vector<std::pair<int64_t, uint64_t>> & candidates) const;

    bool contains(const cart_key & key) const { return find(key) >= 0; }
    bool erase(const cart_key & key);
    // evict least-recently-used cartridges until used + incoming <= quota (no-op without a quota)
    void evict_to(uint64_t incoming);

    uint64_t used_bytes() const { return used_; }
    const std::vector<cart_entry> & entries() const { return idx_; }
    const cartridge_stats & stats() const { return st_; }
    const cartridge_store_cfg & cfg() const { return cfg_; }
    std::string path_for(const cart_key & key) const;

private:
    int32_t find(const cart_key & key) const;
    void    drop(size_t i, bool unlink_file);
    void    quarantine(const std::string & path);
    void    touch(cart_entry & e);

    cartridge_store_cfg     cfg_;
    std::vector<cart_entry> idx_;
    uint64_t                used_ = 0;
    std::atomic<uint64_t>   tmp_seq_{0};
    int                     lock_fd_ = -1;
    cartridge_stats         st_;
};

// Host-only self-test for cartridge_store (exclusive_lock, split put/open, quarantine, LRU): fnfl-safety
bool cartridge_store_self_test(std::string & report);

// header checks shared by scan() and open(): magic, version, head_bytes, payload_off, head_sum, and file_bytes ==
// payload_off + payload_bytes
bool cart_head_check(const cart_head & h, int64_t file_bytes, std::string & err);
uint64_t cart_head_sum(const cart_head & h);

}  // namespace fn::runtime

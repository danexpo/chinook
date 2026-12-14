#pragma once

// Host-RAM LRU cache for --fnfl-vision-host merged image embeddings ([nx * ny][out_width] F32).
// Pure C++ (zero CUDA/HIP headers) so it can be unit-tested on CPU and shared cleanly by vision_service.

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <list>
#include <memory>
#include <unordered_map>
#include <vector>

namespace fn::runtime {

struct vision_cache_key {
    uint64_t digest     = 0;  // vision::content_digest over encoded bytes and resized geometry
    uint64_t patch_hash = 0;  // 64-bit hash over normalized patch float rows
    int32_t  nx         = 0;
    int32_t  ny         = 0;

    bool operator==(const vision_cache_key & o) const {
        return digest == o.digest && patch_hash == o.patch_hash && nx == o.nx && ny == o.ny;
    }
};

struct vision_cache_key_hash {
    size_t operator()(const vision_cache_key & k) const noexcept {
        uint64_t h = k.digest ^ (k.patch_hash * 0x9e3779b97f4a7c15ull);
        h ^= (uint64_t(uint32_t(k.nx)) << 32) | uint32_t(k.ny);
        h ^= h >> 30;
        h *= 0xbf58476d1ce4e5b9ull;
        h ^= h >> 27;
        h *= 0x94d049bb133111ebull;
        h ^= h >> 31;
        return static_cast<size_t>(h);
    }
};

// Fast 64-bit hash over normalized patch floats (secondary collision guard alongside vision::content_digest).
inline uint64_t hash_vision_patch_rows(const float * data, size_t n_floats) noexcept {
    constexpr uint64_t k = 0x9e3779b97f4a7c15ull;
    uint64_t           h = 0xd6e8feb86659fd93ull;
    const auto         mix = [&](uint64_t w) noexcept {
        h = (h ^ w) * k;
        h ^= h >> 29;
    };
    const uint8_t * bytes = reinterpret_cast<const uint8_t *>(data);
    const size_t    n     = n_floats * sizeof(float);
    size_t          i     = 0;
    for (; i + 8 <= n; i += 8) {
        uint64_t w = 0;
        std::memcpy(&w, bytes + i, 8);
        mix(w);
    }
    if (i < n) {
        uint64_t tail = 0;
        std::memcpy(&tail, bytes + i, n - i);
        mix(tail);
    }
    mix(uint64_t(n_floats));
    return h;
}

class vision_embedding_cache {
  public:
    using value_ptr = std::shared_ptr<const std::vector<float>>;

    explicit vision_embedding_cache(size_t capacity_bytes = 0) : cap_bytes_(capacity_bytes) {}

    void set_capacity(size_t capacity_bytes) {
        cap_bytes_ = capacity_bytes;
        evict_to_fit(0);
    }

    size_t capacity() const noexcept { return cap_bytes_; }
    size_t bytes() const noexcept { return used_bytes_; }
    size_t entries() const noexcept { return lru_.size(); }
    int64_t hits() const noexcept { return hits_; }
    int64_t misses() const noexcept { return misses_; }
    int64_t evictions() const noexcept { return evictions_; }

    void clear() {
        index_.clear();
        lru_.clear();
        used_bytes_ = 0;
    }

    // Look up by key without mutating hit/miss stats if disabled; on hit moves entry to MRU front.
    value_ptr find(const vision_cache_key & key, bool count_miss = true) {
        if (cap_bytes_ == 0) {
            return nullptr;
        }
        auto it = index_.find(key);
        if (it == index_.end()) {
            if (count_miss) {
                ++misses_;
            }
            return nullptr;
        }
        lru_.splice(lru_.begin(), lru_, it->second);
        ++hits_;
        return it->second->rows;
    }

    // Insert or replace an entry. Returns false if disabled, null/empty, or larger than capacity.
    bool put(const vision_cache_key & key, value_ptr rows) {
        if (cap_bytes_ == 0 || !rows || rows->empty()) {
            return false;
        }
        const size_t entry_bytes = rows->size() * sizeof(float);
        if (entry_bytes > cap_bytes_) {
            return false;
        }
        auto existing = index_.find(key);
        if (existing != index_.end()) {
            used_bytes_ -= existing->second->bytes;
            lru_.erase(existing->second);
            index_.erase(existing);
        }
        evict_to_fit(entry_bytes);
        lru_.push_front(entry{ key, std::move(rows), entry_bytes });
        index_.emplace(key, lru_.begin());
        used_bytes_ += entry_bytes;
        return true;
    }

  private:
    struct entry {
        vision_cache_key key;
        value_ptr        rows;
        size_t           bytes = 0;
    };

    void evict_to_fit(size_t incoming_bytes) {
        while (!lru_.empty() && used_bytes_ + incoming_bytes > cap_bytes_) {
            const entry & back = lru_.back();
            used_bytes_ -= back.bytes;
            index_.erase(back.key);
            lru_.pop_back();
            ++evictions_;
        }
    }

    size_t                                                                        cap_bytes_  = 0;
    size_t                                                                        used_bytes_ = 0;
    int64_t                                                                       hits_       = 0;
    int64_t                                                                       misses_     = 0;
    int64_t                                                                       evictions_  = 0;
    std::list<entry>                                                              lru_;
    std::unordered_map<vision_cache_key, std::list<entry>::iterator, vision_cache_key_hash> index_;
};

}  // namespace fn::runtime

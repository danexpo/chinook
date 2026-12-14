#include "fn/runtime/vision_cache.h"

#include <cstdio>
#include <cstring>
#include <memory>
#include <vector>

namespace {

int fails = 0;

void check(bool ok, const char * what) {
    std::printf("vision-cache-test: %s: %s\n", what, ok ? "PASS" : "FAIL");
    if (!ok) {
        ++fails;
    }
}

fn::runtime::vision_embedding_cache::value_ptr make_rows(size_t n_floats, float base) {
    auto v = std::make_shared<std::vector<float>>(n_floats);
    for (size_t i = 0; i < n_floats; ++i) {
        (*v)[i] = base + float(i) * 0.125f;
    }
    return v;
}

}  // namespace

int main() {
    using namespace fn::runtime;

    // 1. Disabled cache (capacity == 0) stores nothing and never counts hits/misses
    {
        vision_embedding_cache c(0);
        const vision_cache_key k{ 0x1111ull, 0x2222ull, 4, 4 };
        check(!c.put(k, make_rows(64, 1.0f)), "disabled put returns false");
        check(c.find(k) == nullptr, "disabled find returns null");
        check(c.bytes() == 0 && c.entries() == 0 && c.hits() == 0 && c.misses() == 0,
              "disabled counters and bytes stay zero");
    }

    // 2. Patch hash sensitivity and 128-bit key discrimination
    {
        std::vector<float> a(17, 1.0f);
        std::vector<float> b = a;
        b[16]                = 1.0001f;  // tail non-8-byte-aligned float
        const uint64_t ha    = hash_vision_patch_rows(a.data(), a.size());
        const uint64_t hb    = hash_vision_patch_rows(b.data(), b.size());
        check(ha != hb, "hash_vision_patch_rows detects tail float change");

        vision_embedding_cache c(4096);
        const vision_cache_key k1{ 0xdeadbeefull, ha, 8, 6 };
        const vision_cache_key k_same_digest{ 0xdeadbeefull, hb, 8, 6 };
        const vision_cache_key k_same_patch{ 0xdeadbeefull, ha, 6, 8 };
        auto                   v1 = make_rows(32, 3.5f);
        check(c.put(k1, v1), "put k1 succeeds");
        auto got = c.find(k1);
        check(got != nullptr && got->size() == v1->size() &&
                  std::memcmp(got->data(), v1->data(), v1->size() * sizeof(float)) == 0,
              "find k1 returns bitwise identical rows");
        check(c.find(k_same_digest) == nullptr, "same digest with different patch_hash misses");
        check(c.find(k_same_patch) == nullptr, "same digest+patch with different nx/ny misses");
    }

    // 3. LRU eviction order, overwrite accounting, over-budget rejection, and dynamic shrink
    {
        // 3 entries of 100 floats (400 B each) -> cap 800 B fits 2 entries
        vision_embedding_cache c(800);
        const vision_cache_key ka{ 1, 10, 2, 2 };
        const vision_cache_key kb{ 2, 20, 2, 2 };
        const vision_cache_key kc{ 3, 30, 2, 2 };
        const vision_cache_key kbig{ 4, 40, 8, 8 };

        check(!c.put(kbig, make_rows(201, 0.0f)), "single entry over capacity is rejected");
        check(c.put(ka, make_rows(100, 1.0f)), "put A");
        check(c.put(kb, make_rows(100, 2.0f)), "put B");
        check(c.entries() == 2 && c.bytes() == 800, "A+B fill 800 B");

        // Touch A so B becomes LRU; inserting C must evict B, keeping A
        check(c.find(ka) != nullptr, "touch A moves A to MRU");
        check(c.put(kc, make_rows(100, 3.0f)), "put C evicts LRU");
        check(c.evictions() == 1 && c.entries() == 2 && c.bytes() == 800, "exact 1 eviction and 800 B");
        check(c.find(kb) == nullptr, "B was evicted");
        check(c.find(ka) != nullptr && c.find(kc) != nullptr, "A and C retained");

        // Replacing A with smaller entry updates byte accounting cleanly
        check(c.put(ka, make_rows(50, 9.0f)), "replace A with 200 B entry");
        check(c.entries() == 2 && c.bytes() == 600, "byte count updated to 600 B");
        auto ga = c.find(ka);
        check(ga != nullptr && ga->size() == 50 && (*ga)[0] == 9.0f, "replaced A has new value");

        // Shrinking capacity evicts oldest (C)
        c.set_capacity(400);
        check(c.entries() == 1 && c.bytes() == 200 && c.find(ka) != nullptr && c.find(kc) == nullptr,
              "set_capacity shrinks LRU cleanly");

        c.clear();
        check(c.entries() == 0 && c.bytes() == 0, "clear empties cache");
    }

    std::printf("vision-cache-test: %s\n", fails == 0 ? "PASS" : "FAIL");
    return fails == 0 ? 0 : 1;
}

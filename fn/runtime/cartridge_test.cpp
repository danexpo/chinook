// fnfl-cartridge-test (PoC Stream F): the persistent NVMe FSB1 cartridge store (fn/runtime/cartridge_store.h) and the
// pre-RoPE KV chunk stitcher + CacheBlend divergence scorer (fn/runtime/kv_stitch.h).
//   1. store: XXH64 vectors; write / mmap-read / reload in a fresh store instance; corruption (flipped payload byte,
//      flipped header byte, bad magic, truncated file, stale temp file, a non-FSB1 payload); LRU quota eviction and
//      its order across a restart; write + cold / warm mmap restore + H2D throughput on 256 and 512 MiB cartridges.
//   2. GPU stitch: four reordered chunks ([System 1K] + [File C 8K] + [File A 8K] + [File B 8K] = 25,600 tokens, and a
//      65,536-token five-chunk layout) under NeoX RoPE and YaRN 2x, FP16 and FP32: the stitched K against an FP64
//      direct-RoPE reference at the target positions, bitwise against the kernel's direct single-sequence rotation,
//      V bitwise; latency and effective bandwidth.
//   3. GPU divergence: per-token scores bitwise against the CPU replay, the top-15% selection 100% against the CPU
//      reference (ties included), latency at 32K tokens.
// Exit 0 when every check passes. Run on ROCm with HSA_ENABLE_SDMA=0 HSA_USERPTR_FOR_PAGED_MEM=0.
// usage: fnfl-cartridge-test [--dir DIR] [--no-gpu] [--no-bench]   (DIR default /tmp/fnfl-cartridge-test-<pid>)

// the standard headers first: GCC 16's <chrono> pulls <format>, whose [[__gnu__::__noinline__]] the HIP headers'
// __noinline__ macro breaks when they come first
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include "fn/runtime/cartridge_store.h"
#include "fn/runtime/kv_stitch.h"
#include "fn/runtime/state_blob.h"

#include <cuda_runtime.h>

using namespace fn::runtime;

static int n_pass = 0, n_fail = 0;
static void expect(bool ok, const char * what, const std::string & detail = "") {
    if (ok) {
        ++n_pass;
        printf("  PASS  %s%s%s\n", what, detail.empty() ? "" : "  ", detail.c_str());
    } else {
        ++n_fail;
        printf("  FAIL  %s%s%s\n", what, detail.empty() ? "" : "  ", detail.c_str());
    }
    fflush(stdout);
}

static double now_ms() {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static uint64_t splitmix(uint64_t & s) {
    uint64_t z = (s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

#define CK(x)                                                                                              \
    do {                                                                                                   \
        const cudaError_t e_ = (x);                                                                        \
        if (e_ != cudaSuccess) {                                                                           \
            printf("fnfl-cartridge-test: %s:%d: %s: %s\n", __FILE__, __LINE__, #x, cudaGetErrorString(e_)); \
            exit(2);                                                                                       \
        }                                                                                                  \
    } while (0)

// ======================================================================================================================
// store
// ======================================================================================================================

// a synthetic FSB1 blob of exactly `total` bytes (rounded down to 64): K and V of one class on two cards, random bytes
static std::vector<uint8_t> make_fsb1(int64_t total, uint64_t seed, int64_t cells = 4096) {
    std::vector<ctx_blob_sec> secs(4);
    const int64_t table = int64_t(ctx_blob_align(ctx_blob_table_bytes(4)));
    const int64_t each  = ((total - table) / 4) & ~int64_t(63);
    int64_t       off   = table;
    for (int32_t i = 0; i < 4; ++i) {
        secs[size_t(i)] = ctx_blob_sec{0, i & 1, i >> 1, each, each, off};
        off += each;
    }
    std::vector<uint8_t> b(static_cast<size_t>(off));
    uint64_t s = seed;
    for (size_t i = 0; i + 8 <= b.size(); i += 8) {
        const uint64_t r = splitmix(s);
        std::memcpy(&b[i], &r, 8);
    }
    ctx_blob_head h;
    h.fmt = int32_t(ctx_kv_fmt::resident_bf16);
    h.cells = cells;
    h.n = cells;
    h.key = seed;
    ctx_blob_write(b.data(), h, secs);
    return b;
}

static void rm_tree(const std::string & dir) {
    DIR * d = opendir(dir.c_str());
    if (!d) return;
    while (dirent * de = readdir(d)) {
        if (std::strcmp(de->d_name, ".") && std::strcmp(de->d_name, "..")) unlink((dir + "/" + de->d_name).c_str());
    }
    closedir(d);
    rmdir(dir.c_str());
}

static int32_t count_files(const std::string & dir) {
    int32_t n = 0;
    DIR *   d = opendir(dir.c_str());
    if (!d) return -1;
    while (dirent * de = readdir(d)) n += de->d_name[0] != '.' || std::strncmp(de->d_name, ".tmp-", 5) == 0;
    closedir(d);
    return n;
}

static bool patch_byte(const std::string & path, int64_t off) {
    const int fd = open(path.c_str(), O_RDWR);
    if (fd < 0) return false;
    uint8_t c = 0;
    bool ok = pread(fd, &c, 1, off) == 1;
    c ^= 0x5a;
    ok = ok && pwrite(fd, &c, 1, off) == 1;
    close(fd);
    return ok;
}

static void store_tests(const std::string & dir) {
    printf("[store] directory %s\n", dir.c_str());
    std::string err;
    // err only on a failing line: a passing line would otherwise show a stale message from an earlier refusal
    const auto chk = [&](bool ok, const char * what) { expect(ok, what, ok ? std::string() : err); };
    // XXH64 against the reference vectors, and streaming equals one-shot
    {
        std::vector<uint8_t> b(4099);
        uint64_t s = 7;
        for (auto & x : b) x = uint8_t(splitmix(s));
        xxh64_state st;
        xxh64_reset(st, 99);
        for (size_t o = 0; o < b.size();) {
            const size_t k = std::min<size_t>(b.size() - o, 1 + (o * 13) % 37);
            xxh64_update(st, b.data() + o, k);
            o += k;
        }
        expect(xxh64("", 0) == 0xEF46DB3751D8E999ull && xxh64("a", 1) == 0xD24EC4F1A98C6E5Bull &&
                   xxh64_digest(st) == xxh64(b.data(), b.size(), 99),
               "xxh64: reference vectors; streaming == one-shot");
    }
    rm_tree(dir);
    const uint64_t fp = 0x5157454e34000001ull;  // a model fingerprint
    const cart_key ka{fp, 0xaaaa, 1024}, kb{fp, 0xbbbb, 9216}, kc{fp, 0xcccc, 17408}, kd{fp, 0xdddd, 25600};
    const auto pa = make_fsb1(1 << 20, 1), pb = make_fsb1(1 << 20, 2), pc = make_fsb1(1 << 20, 3),
               pd = make_fsb1(1 << 20, 4);
    // write / read / reload
    {
        cartridge_store s;
        cartridge_store_cfg cfg;
        cfg.dir = dir;
        bool ok = s.init(cfg, err) && s.put(ka, pa.data(), int64_t(pa.size()), err) &&
                  s.put(kb, pb.data(), int64_t(pb.size()), err) && s.put(kc, pc.data(), int64_t(pc.size()), err);
        chk(ok && s.entries().size() == 3 && count_files(dir) == 3, "put: three cartridges, three files");
        mapped_cartridge m;
        ctx_blob_head    h;
        std::vector<ctx_blob_sec> secs;
        ok = s.open(kb, m, true, err) && m.size() == int64_t(pb.size()) && std::memcmp(m.data(), pb.data(), pb.size()) == 0 &&
             m.blob(h, secs, err) && h.key == 2 && secs.size() == 4 &&
             (reinterpret_cast<uintptr_t>(m.data()) & 4095) == 0;
        chk(ok, "open: verified mmap view equals the blob, parses in place, page-aligned payload");
        std::vector<uint8_t> bad = pa;
        bad[0] ^= 1;  // not FSB1
        chk(!s.put(kd, bad.data(), int64_t(bad.size()), err) && !s.contains(kd), "put refuses a non-FSB1 payload");
        mapped_cartridge m2;
        expect(!s.open(kd, m2, true, err) && s.stats().n_miss == 1, "open: a missing key misses");
    }
    {
        // a stale temp file from a writer that died mid-write
        const int fd = open((dir + "/.tmp-99999-0").c_str(), O_WRONLY | O_CREAT, 0600);
        if (fd >= 0) {
            (void)!write(fd, "partial", 7);
            close(fd);
        }
        cartridge_store s;
        cartridge_store_cfg cfg;
        cfg.dir = dir;
        bool ok = s.init(cfg, err) && s.entries().size() == 3 && s.stats().n_tmp_removed == 1;
        const cart_key *             keys[3] = {&ka, &kb, &kc};
        const std::vector<uint8_t> * pays[3] = {&pa, &pb, &pc};
        for (int32_t i = 0; i < 3; ++i) {
            mapped_cartridge m;
            ok = ok && s.open(*keys[i], m, true, err) && std::memcmp(m.data(), pays[i]->data(), pays[i]->size()) == 0;
        }
        const std::vector<std::pair<int64_t, uint64_t>> cand = {{512, 0x1}, {1024, 0xaaaa}, {9216, 0xbbbb}, {30000, 0x2}};
        ok = ok && s.best_prefix(fp, cand) == 2 && s.best_prefix(fp + 1, cand) == -1;
        chk(ok, "reload: a fresh instance scans three, all verify, stale temp removed, best_prefix longest");
    }
    // corruption
    {
        cartridge_store s;
        cartridge_store_cfg cfg;
        cfg.dir = dir;
        s.init(cfg, err);
        // flipped payload byte: the header is intact so scan keeps it; a verified open rejects and quarantines it
        patch_byte(s.path_for(ka), cart_payload_off + (512 << 10));
        mapped_cartridge m;
        const bool r1 = !s.open(ka, m, true, err) && !s.contains(ka) && access(s.path_for(ka).c_str(), F_OK) != 0;
        chk(r1, "flipped payload byte: verified open rejects (payload checksum), file quarantined");
        // flipped header byte (payload_bytes field), bad magic, truncated file: scan quarantines all three
        patch_byte(s.path_for(kb), 48);
        patch_byte(s.path_for(kc), 0);
        s.put(kd, pd.data(), int64_t(pd.size()), err);
        const std::string pdp = s.path_for(kd);
        const bool tr = truncate(pdp.c_str(), cart_payload_off + int64_t(pd.size()) - 4096) == 0;
        cartridge_store s2;
        s2.init(cfg, err);
        expect(tr && s2.entries().empty() && s2.stats().n_quarantined == 3 && count_files(dir) == 0,
               "flipped header byte / bad magic / truncated file: scan quarantines all three");
        // a truncated file the index still holds: open rejects it by length
        cartridge_store s3;
        s3.init(cfg, err);
        s3.put(kd, pd.data(), int64_t(pd.size()), err);
        (void)!truncate(pdp.c_str(), 100);
        mapped_cartridge m3;
        chk(!s3.open(kd, m3, false, err) && !s3.contains(kd), "truncated under an open index: open rejects");
    }
    // LRU quota
    {
        rm_tree(dir);
        const uint64_t one = uint64_t(cart_payload_off) + pa.size();
        cartridge_store s;
        cartridge_store_cfg cfg;
        cfg.dir = dir;
        cfg.quota_bytes = one * 3 + one / 2;  // three and a half cartridges
        bool ok = s.init(cfg, err) && s.put(ka, pa.data(), int64_t(pa.size()), err) &&
                  s.put(kb, pb.data(), int64_t(pb.size()), err) && s.put(kc, pc.data(), int64_t(pc.size()), err);
        mapped_cartridge m;
        ok = ok && s.open(ka, m, false, err);  // A becomes the most recent; B is now the LRU
        m.reset();
        ok = ok && s.put(kd, pd.data(), int64_t(pd.size()), err);
        chk(ok && s.contains(ka) && !s.contains(kb) && s.contains(kc) && s.contains(kd) && s.used_bytes() <= cfg.quota_bytes &&
                   s.stats().n_evicted == 1 && count_files(dir) == 3,
               "quota: the fourth put evicts the LRU (B, not the reopened A)");
        ok = s.open(kc, m, false, err);  // order now: A < D < C
        m.reset();
        cartridge_store s2;
        ok = ok && s2.init(cfg, err) && s2.entries().size() == 3;
        const auto pe = make_fsb1(1 << 20, 5);
        const cart_key ke{fp, 0xeeee, 4096};
        ok = ok && s2.put(ke, pe.data(), int64_t(pe.size()), err);
        chk(ok && !s2.contains(ka) && s2.contains(kc) && s2.contains(kd) && s2.contains(ke),
               "quota: LRU order survives a restart (atime): after reopening C, a new instance evicts A");
        std::vector<uint8_t> big = make_fsb1(int64_t(cfg.quota_bytes), 6);
        expect(!s2.put(cart_key{fp, 0xf, 1}, big.data(), int64_t(big.size()), err), "quota: a cartridge over the quota refuses");
        cartridge_store_cfg small = cfg;
        small.quota_bytes = one * 2;
        cartridge_store s3;
        expect(s3.init(small, err) && s3.entries().size() == 2 && s3.used_bytes() <= small.quota_bytes,
               "quota: a smaller quota at scan evicts down to it");
    }
    // canonical filename filter + failed overwrite preserves prior index entry
    {
        rm_tree(dir);
        cartridge_store s;
        cartridge_store_cfg cfg;
        cfg.dir = dir;
        bool ok = s.init(cfg, err) && s.put(ka, pa.data(), int64_t(pa.size()), err);
        // drop a non-canonical filename (leading zero on token count) alongside ka; scan must ignore it
        const std::string noncanon = dir + "/0000000000000001-0000000000000002-01024.fnc";
        const int fd = open(noncanon.c_str(), O_WRONLY | O_CREAT, 0600);
        if (fd >= 0) {
            (void)!write(fd, "junk", 4);
            close(fd);
        }
        cartridge_store s2;
        ok = ok && s2.init(cfg, err) && s2.entries().size() == 1 && s2.contains(ka) &&
             s2.stats().n_quarantined == 0 && access(noncanon.c_str(), F_OK) == 0;
        expect(ok, "scan: ignores non-canonical .fnc filenames without indexing or quarantining");
        unlink(noncanon.c_str());

        if (geteuid() != 0) {
            const uint64_t prev_used = s2.used_bytes();
            const bool ro_ok = chmod(dir.c_str(), 0500) == 0;
            const bool put_fail = !s2.put(ka, pb.data(), int64_t(pb.size()), err);
            (void)chmod(dir.c_str(), 0700);
            mapped_cartridge m;
            const bool kept = ro_ok && put_fail && s2.contains(ka) && s2.used_bytes() == prev_used &&
                              s2.open(ka, m, true, err) && m.size() == int64_t(pa.size()) &&
                              std::memcmp(m.data(), pa.data(), pa.size()) == 0;
            expect(kept, "put: failed overwrite restores previous index entry and used_bytes");
        }
    }
    rm_tree(dir);
}

// write + restore throughput on one big cartridge
static void store_bench(const std::string & dir, int64_t mib, int32_t dev) {
    std::string err;
    rm_tree(dir);
    cartridge_store s;
    cartridge_store_cfg cfg;
    cfg.dir = dir;
    cfg.durable = true;
    if (!s.init(cfg, err)) {
        expect(false, "bench: init", err);
        return;
    }
    const int64_t bytes = mib << 20;
    const auto    blob  = make_fsb1(bytes, uint64_t(mib));
    const cart_key key{0x5157454e34000001ull, uint64_t(mib) * 0x1001, mib * 1024};
    const double t0 = now_ms();
    const bool   put_ok = s.put(key, blob.data(), int64_t(blob.size()), err);
    const double t_put = now_ms() - t0;
    // drop the file's clean pages: the next open reads the NVMe (dm-crypt included)
    auto drop_cache = [&]() {
        const int fd = open(s.path_for(key).c_str(), O_RDONLY);
        if (fd >= 0) {
            posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
            close(fd);
        }
    };
    drop_cache();
    mapped_cartridge m;
    double t1 = now_ms();
    bool   ok = put_ok && s.open(key, m, true, err);
    const double t_cold = now_ms() - t1;
    ok = ok && std::memcmp(m.data(), blob.data(), blob.size()) == 0;
    m.reset();
    t1 = now_ms();
    ok = ok && s.open(key, m, true, err);
    const double t_warm = now_ms() - t1;
    m.reset();
    t1 = now_ms();
    ok = ok && s.open(key, m, false, err);
    const double t_map = now_ms() - t1;
    m.reset();
    // NVMe -> GPU: a cold unverified mapping uploaded straight from the page cache it faults in, 64 MiB at a time
    double t_h2d_cold = 0, t_h2d_warm = 0;
    {
        CK(cudaSetDevice(dev));
        void *        d = nullptr;
        const int64_t chunk = int64_t(64) << 20;
        CK(cudaMalloc(&d, size_t(chunk)));
        auto upload = [&](const mapped_cartridge & mm) {
            for (int64_t o = 0; o < mm.size(); o += chunk) {
                CK(cudaMemcpy(d, mm.data() + o, size_t(std::min(chunk, mm.size() - o)), cudaMemcpyHostToDevice));
            }
            CK(cudaDeviceSynchronize());
        };
        drop_cache();
        t1 = now_ms();
        ok = ok && s.open(key, m, false, err);
        if (ok) upload(m);
        t_h2d_cold = now_ms() - t1;
        m.reset();
        t1 = now_ms();
        ok = ok && s.open(key, m, false, err);
        if (ok) upload(m);
        t_h2d_warm = now_ms() - t1;
        m.reset();
        CK(cudaFree(d));
    }
    const double mb = double(blob.size()) / 1e6;
    char detail[600];
    std::snprintf(detail, sizeof detail,
                  "\n        write+xxh64+fsync+rename  %8.1f ms  %7.0f MB/s"
                  "\n        cold restore (mmap+verify) %8.1f ms  %7.0f MB/s   (page cache dropped: NVMe via dm-crypt)"
                  "\n        warm restore (mmap+verify) %8.1f ms  %7.0f MB/s"
                  "\n        map only (no verify)       %8.3f ms"
                  "\n        cold mmap -> H2D (GPU %d)   %8.1f ms  %7.0f MB/s"
                  "\n        warm mmap -> H2D (GPU %d)   %8.1f ms  %7.0f MB/s",
                  t_put, mb / (t_put / 1e3), t_cold, mb / (t_cold / 1e3), t_warm, mb / (t_warm / 1e3), t_map, dev,
                  t_h2d_cold, mb / (t_h2d_cold / 1e3), dev, t_h2d_warm, mb / (t_h2d_warm / 1e3));
    const std::string what = "bench: " + std::to_string(mib) + " MiB FSB1 cartridge round trip";
    expect(ok, what.c_str(), std::string(detail) + (ok ? "" : "  " + err));
    rm_tree(dir);
}

// ======================================================================================================================
// stitch
// ======================================================================================================================

static float h2f(uint16_t h) {
    const uint32_t s = uint32_t(h >> 15) << 31, e = (h >> 10) & 31u;
    uint32_t       m = h & 1023u, u;
    if (e == 0) {
        if (m == 0) {
            u = s;
        } else {
            int32_t ee = -1;
            do { m <<= 1; ++ee; } while ((m & 1024u) == 0);
            u = s | (uint32_t(127 - 15 - ee) << 23) | ((m & 1023u) << 13);
        }
    } else if (e == 31) {
        u = s | 0x7f800000u | (m << 13);
    } else {
        u = s | ((e + 112u) << 23) | (m << 13);
    }
    float f;
    std::memcpy(&f, &u, 4);
    return f;
}

static uint16_t f2h(float f) {  // round to nearest even
    uint32_t x;
    std::memcpy(&x, &f, 4);
    const uint32_t sign = (x >> 16) & 0x8000u, ax = x & 0x7fffffffu;
    if (ax >= 0x7f800000u) return uint16_t(sign | 0x7c00u | (ax > 0x7f800000u ? 0x200u : 0u));
    if (ax >= 0x477ff000u) return uint16_t(sign | 0x7c00u);
    if (ax < 0x38800000u) return uint16_t(sign | uint32_t(std::nearbyint(std::fabs(f) * 16777216.0f)));
    uint32_t       h = (((ax >> 23) - 112u) << 10) | ((ax & 0x7fffffu) >> 13);
    const uint32_t rest = ax & 0x1fffu;
    if (rest > 0x1000u || (rest == 0x1000u && (h & 1u))) ++h;
    return uint16_t(sign | h);
}

struct host_chunk {
    std::string          name;
    int32_t              n_tok = 0;
    std::vector<float>   k, v;          // decoded values (the reference's inputs)
    std::vector<uint8_t> k_bits, v_bits; // the device encoding
    void *               dk = nullptr;
    void *               dv = nullptr;
};

static void fill_chunk(host_chunk & c, int32_t row, stitch_dtype dt, uint64_t seed) {
    const size_t n = size_t(c.n_tok) * size_t(row);
    const size_t esz = dt == stitch_dtype::f16 ? 2 : 4;
    c.k.resize(n);
    c.v.resize(n);
    c.k_bits.resize(n * esz);
    c.v_bits.resize(n * esz);
    uint64_t s = seed;
    for (int32_t which = 0; which < 2; ++which) {
        std::vector<float> &   dst = which ? c.v : c.k;
        std::vector<uint8_t> & bits = which ? c.v_bits : c.k_bits;
        for (size_t i = 0; i < n; ++i) {
            // roughly unit-scale keys (post k-norm magnitudes), a few outliers up to 6
            const uint64_t r = splitmix(s);
            float          x = float(int64_t(r >> 40) - (int64_t(1) << 23)) / float(1 << 22);  // [-2, 2)
            if ((r & 0xff) == 0) x *= 3.0f;
            if (dt == stitch_dtype::f16) {
                const uint16_t h = f2h(x);
                dst[i] = h2f(h);
                std::memcpy(&bits[i * 2], &h, 2);
            } else {
                dst[i] = x;
                std::memcpy(&bits[i * 4], &x, 4);
            }
        }
    }
}

struct stitch_case {
    const char *         name;
    std::vector<int32_t> sizes;   // chunk lengths, storage order
    std::vector<int32_t> order;   // destination order (indices into sizes)
    std::vector<std::string> names;
};

// one case: build chunks, stitch them in `order`, check against the FP64 reference, the direct single-sequence
// rotation (bitwise) and V (bitwise), time it
static void stitch_case_run(const stitch_case & sc, const stitch_geom & g, const char * rope_name, int32_t dev,
                            int32_t pos_base = 0) {
    std::string err;
    kv_stitcher ks;
    if (!ks.init(g, err)) {
        expect(false, "stitch: init", err);
        return;
    }
    CK(cudaSetDevice(dev));
    const int32_t row = g.n_kv * g.head_dim;
    const size_t  esz = g.dtype == stitch_dtype::f16 ? 2 : 4;
    std::vector<host_chunk> ch(sc.sizes.size());
    int64_t total = 0;
    for (size_t i = 0; i < ch.size(); ++i) {
        ch[i].name = sc.names[i];
        ch[i].n_tok = sc.sizes[i];
        fill_chunk(ch[i], row, g.dtype, 1000 + i * 77 + uint64_t(g.dtype) * 5);
        CK(cudaMalloc(&ch[i].dk, ch[i].k_bits.size()));
        CK(cudaMalloc(&ch[i].dv, ch[i].v_bits.size()));
        CK(cudaMemcpy(ch[i].dk, ch[i].k_bits.data(), ch[i].k_bits.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(ch[i].dv, ch[i].v_bits.data(), ch[i].v_bits.size(), cudaMemcpyHostToDevice));
        total += sc.sizes[i];
    }
    const size_t cache_bytes = size_t(total) * size_t(row) * esz;
    void *k_dst = nullptr, *v_dst = nullptr, *k_dir = nullptr, *raw_cat = nullptr;
    CK(cudaMalloc(&k_dst, cache_bytes));
    CK(cudaMalloc(&v_dst, cache_bytes));
    CK(cudaMemset(k_dst, 0xff, cache_bytes));
    CK(cudaMemset(v_dst, 0xff, cache_bytes));
    std::vector<stitch_chunk> desc;
    std::vector<int32_t>      dst_of(ch.size(), 0);
    std::string               layout;
    int32_t                   pos = 0;
    for (int32_t o : sc.order) {
        dst_of[size_t(o)] = pos;
        desc.push_back(stitch_chunk{ch[size_t(o)].dk, ch[size_t(o)].dv, ch[size_t(o)].n_tok, pos});
        layout += (layout.empty() ? "" : " + ") + ch[size_t(o)].name + "@" + std::to_string(pos);
        pos += ch[size_t(o)].n_tok;
    }
    bool ok = ks.apply(desc, k_dst, v_dst, total, nullptr, err, pos_base);
    CK(cudaDeviceSynchronize());
    std::vector<uint8_t> k_out(cache_bytes), v_out(cache_bytes);
    CK(cudaMemcpy(k_out.data(), k_dst, cache_bytes, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(v_out.data(), v_dst, cache_bytes, cudaMemcpyDeviceToHost));

    // FP64 reference
    const int32_t half_rot = g.n_rot / 2;
    const double  ms = ks.mscale();
    double  max_err = 0, max_excess = 0, sum_err = 0;
    int64_t n_el = 0, n_exact = 0, max_ulp = 0;
    bool    v_ok = true;
    std::vector<double> rot(static_cast<size_t>(row));
    for (size_t ci = 0; ci < ch.size(); ++ci) {
        const host_chunk & c = ch[ci];
        for (int32_t t = 0; t < c.n_tok; ++t) {
            const int32_t p  = dst_of[ci] + t;
            const int32_t rp = ks.rot_pos(pos_base + p);
            const float * kr = &c.k[size_t(t) * size_t(row)];
            for (int32_t h = 0; h < g.n_kv; ++h) {
                const float * x = kr + size_t(h) * size_t(g.head_dim);
                double *      y = &rot[size_t(h) * size_t(g.head_dim)];
                for (int32_t q = 0; q < half_rot; ++q) {
                    const double a = double(rp) * double(ks.theta()[size_t(q)]);
                    const double cs = std::cos(a) * ms, sn = std::sin(a) * ms;
                    y[q] = double(x[q]) * cs - double(x[q + half_rot]) * sn;
                    y[q + half_rot] = double(x[q]) * sn + double(x[q + half_rot]) * cs;
                }
                for (int32_t d = g.n_rot; d < g.head_dim; ++d) y[d] = x[d];
            }
            const size_t base = size_t(p) * size_t(row);
            for (int32_t e = 0; e < row; ++e) {
                const double ref = rot[size_t(e)];
                double       got;
                if (g.dtype == stitch_dtype::f16) {
                    uint16_t hb;
                    std::memcpy(&hb, &k_out[(base + size_t(e)) * 2], 2);
                    got = h2f(hb);
                    const uint16_t rb = f2h(float(ref));
                    const double   floor_err = std::fabs(double(h2f(rb)) - ref);
                    const double   excess = std::fabs(got - ref) - floor_err;
                    max_excess = std::max(max_excess, excess);
                    // ulp distance in the sign-magnitude order
                    auto ord = [](uint16_t b) { return (b & 0x8000) ? -int64_t(b & 0x7fff) : int64_t(b); };
                    const int64_t du = std::llabs(ord(hb) - ord(rb));
                    // ulps only for |ref| >= 0.25: x0 c - x1 s cancels toward zero, where fp32's ~1e-7 absolute error
                    // spans several fine FP16 ulps (the excess-over-rounding bound is the check; ulps are reported)
                    if (std::fabs(ref) >= 0.25) max_ulp = std::max(max_ulp, du);
                    n_exact += du == 0;
                } else {
                    float gf;
                    std::memcpy(&gf, &k_out[(base + size_t(e)) * 4], 4);
                    got = gf;
                }
                const double er = std::fabs(got - ref);
                max_err = std::max(max_err, er);
                sum_err += er;
                ++n_el;
            }
            if (std::memcmp(&v_out[base * esz], &c.v_bits[size_t(t) * size_t(row) * esz], size_t(row) * esz) != 0) {
                v_ok = false;
            }
        }
    }
    // the direct path: the same raw keys as one sequence at positions 0 .. total - 1, rotated in one chunk
    {
        std::vector<uint8_t> cat(cache_bytes);
        for (size_t ci = 0; ci < ch.size(); ++ci) {
            std::memcpy(&cat[size_t(dst_of[ci]) * size_t(row) * esz], ch[ci].k_bits.data(), ch[ci].k_bits.size());
        }
        CK(cudaMalloc(&raw_cat, cache_bytes));
        CK(cudaMalloc(&k_dir, cache_bytes));
        CK(cudaMemcpy(raw_cat, cat.data(), cache_bytes, cudaMemcpyHostToDevice));
        std::vector<stitch_chunk> one = {stitch_chunk{raw_cat, nullptr, int32_t(total), 0}};
        ok = ok && ks.apply(one, k_dir, nullptr, total, nullptr, err, pos_base);
        CK(cudaDeviceSynchronize());
        CK(cudaMemcpy(cat.data(), k_dir, cache_bytes, cudaMemcpyDeviceToHost));
        ok = ok && std::memcmp(cat.data(), k_out.data(), cache_bytes) == 0;
    }
    // timing
    for (int32_t i = 0; i < 3; ++i) ks.apply(desc, k_dst, v_dst, total, nullptr, err, pos_base);
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    const int32_t iters = 20;
    CK(cudaEventRecord(e0, nullptr));
    for (int32_t i = 0; i < iters; ++i) ks.apply(desc, k_dst, v_dst, total, nullptr, err, pos_base);
    CK(cudaEventRecord(e1, nullptr));
    CK(cudaEventSynchronize(e1));
    float ms_tot = 0;
    CK(cudaEventElapsedTime(&ms_tot, e0, e1));
    const double us = double(ms_tot) * 1e3 / iters;
    const double gbps = double(cache_bytes) * 4.0 / (us * 1e-6) / 1e9;  // read K_raw + V, write K + V
    CK(cudaEventDestroy(e0));
    CK(cudaEventDestroy(e1));

    const bool  f16 = g.dtype == stitch_dtype::f16;
    const bool  acc_ok = f16 ? (max_excess < 1e-4) : (max_err < 1e-5);
    char        detail[700];
    if (f16) {
        std::snprintf(detail, sizeof detail,
                      "\n        %s\n        K vs FP64 direct RoPE: max excess over FP16 rounding %.2e (< 1e-4), "
                      "max |err| %.2e, mean %.2e, %.4f%% bit-exact to RNE(ref), max %lld ulp for |ref| >= 0.25"
                      "\n        bitwise == direct single-sequence rotation: %s; V bitwise: %s"
                      "\n        stitch %.1f us, %.1f GB/s effective (%.1f MiB moved)",
                      layout.c_str(), max_excess, max_err, sum_err / double(n_el), 100.0 * double(n_exact) / double(n_el),
                      (long long)max_ulp, ok ? "yes" : "NO", v_ok ? "yes" : "NO", us, gbps,
                      double(cache_bytes) * 4.0 / 1048576.0);
    } else {
        std::snprintf(detail, sizeof detail,
                      "\n        %s\n        K vs FP64 direct RoPE: max |err| %.2e (< 1e-5), mean %.2e"
                      "\n        bitwise == direct single-sequence rotation: %s; V bitwise: %s"
                      "\n        stitch %.1f us, %.1f GB/s effective (%.1f MiB moved)",
                      layout.c_str(), max_err, sum_err / double(n_el), ok ? "yes" : "NO", v_ok ? "yes" : "NO", us,
                      gbps, double(cache_bytes) * 4.0 / 1048576.0);
    }
    const std::string what = std::string("stitch ") + sc.name + " " + std::to_string(total) + " tok" +
                             (pos_base ? " at position " + std::to_string(pos_base) : std::string()) + ", " + rope_name +
                             ", " + (f16 ? "FP16" : "FP32") + " (n_kv " + std::to_string(g.n_kv) + ", head_dim " +
                             std::to_string(g.head_dim) + ", n_rot " + std::to_string(g.n_rot) + ")";
    expect(ok && v_ok && acc_ok, what.c_str(), detail + (err.empty() ? "" : "  " + err));
    for (auto & c : ch) {
        CK(cudaFree(c.dk));
        CK(cudaFree(c.dv));
    }
    CK(cudaFree(k_dst));
    CK(cudaFree(v_dst));
    CK(cudaFree(k_dir));
    CK(cudaFree(raw_cat));
}

static void stitch_guards(int32_t dev) {
    CK(cudaSetDevice(dev));
    std::string err;
    kv_stitcher ks;
    stitch_geom g;
    g.rope.mode = fn::kv::rope_ntk;
    g.rope.factor = 2.0f;
    g.rope.orig_ctx = 4096;
    const bool ntk_no = !ks.init(g, err);
    g = stitch_geom{};
    g.n_rot = 66;
    const bool rot_no = !ks.init(g, err);
    g = stitch_geom{};
    ks.init(g, err);
    void * d = nullptr;
    CK(cudaMalloc(&d, 1 << 20));
    const int32_t row_bytes = g.n_kv * g.head_dim * 2;
    const int32_t rows = (1 << 20) / row_bytes;
    const bool over = !ks.apply({stitch_chunk{d, nullptr, 8, 0}, stitch_chunk{d, nullptr, 8, 4}}, d, nullptr, rows, nullptr, err);
    const bool cap  = !ks.apply({stitch_chunk{d, nullptr, 8, rows - 4}}, d, nullptr, rows, nullptr, err);
    const bool mis  = !ks.apply({stitch_chunk{static_cast<uint8_t *>(d) + 2, nullptr, 8, 0}}, d, nullptr, rows, nullptr, err);
    const bool vnd  = !ks.apply({stitch_chunk{d, d, 8, 0}}, d, nullptr, rows, nullptr, err);
    CK(cudaFree(d));
    expect(ntk_no && rot_no && over && cap && mis && vnd,
           "stitch guards: Dynamic NTK, n_rot % 4, overlap, past cap, misaligned, V without a V destination refuse");
}

// ======================================================================================================================
// divergence
// ======================================================================================================================

static void diverge_run(int32_t n_tok, int32_t dim, diverge_metric metric, float frac, bool ties, int32_t dev) {
    CK(cudaSetDevice(dev));
    std::string err;
    const size_t n = size_t(n_tok) * size_t(dim);
    std::vector<uint16_t> a(n), b(n);
    uint64_t s = 4242 + uint64_t(dim) + (ties ? 1 : 0);
    for (int32_t t = 0; t < n_tok; ++t) {
        // per-token deviation: most tokens near-identical, a heavy tail strongly divergent (a stitched chunk's
        // cross-attention misses are concentrated), and with ties half the tokens exactly identical (score 0)
        const uint64_t r = splitmix(s);
        float mag = float(r % 1000) / 1000.0f;
        mag = mag * mag * mag * 0.5f;
        if (ties && (t % 2) == 0) mag = 0.0f;
        for (int32_t d = 0; d < dim; ++d) {
            const uint64_t q = splitmix(s);
            const float    x = float(int64_t(q >> 40) - (int64_t(1) << 23)) / float(1 << 23);
            const float    e = float(int64_t((q >> 8) & 0xffff) - 32768) / 32768.0f;
            a[size_t(t) * size_t(dim) + size_t(d)] = f2h(x);
            b[size_t(t) * size_t(dim) + size_t(d)] = mag == 0.0f ? f2h(x) : f2h(x + mag * e);
        }
    }
    const int32_t k = stitch_topk_count(n_tok, frac);
    void *   da = nullptr, *db = nullptr;
    float *  dsc = nullptr;
    int32_t * dsel = nullptr;
    CK(cudaMalloc(&da, n * 2));
    CK(cudaMalloc(&db, n * 2));
    CK(cudaMalloc(&dsc, size_t(n_tok) * 4));
    CK(cudaMalloc(&dsel, size_t(std::max(k, 1)) * 4));
    CK(cudaMemcpy(da, a.data(), n * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(db, b.data(), n * 2, cudaMemcpyHostToDevice));
    bool ok = score_stitch_divergence(da, db, stitch_dtype::f16, n_tok, dim, metric, k, dsc, dsel, nullptr, err);
    CK(cudaDeviceSynchronize());
    std::vector<float>   gsc(static_cast<size_t>(n_tok));
    std::vector<int32_t> gsel(static_cast<size_t>(k));
    CK(cudaMemcpy(gsc.data(), dsc, size_t(n_tok) * 4, cudaMemcpyDeviceToHost));
    if (k > 0) CK(cudaMemcpy(gsel.data(), dsel, size_t(k) * 4, cudaMemcpyDeviceToHost));
    std::vector<float> rsc;
    score_stitch_divergence_ref(a.data(), b.data(), stitch_dtype::f16, n_tok, dim, metric, rsc);
    int64_t sc_mis = 0;
    for (int32_t t = 0; t < n_tok; ++t) sc_mis += std::memcmp(&gsc[size_t(t)], &rsc[size_t(t)], 4) != 0;
    std::vector<int32_t> rsel;
    select_topk_ref(rsc, k, rsel);
    int64_t sel_match = 0;
    for (int32_t i = 0; i < k; ++i) sel_match += gsel[size_t(i)] == rsel[size_t(i)];
    // an independent FP64 scoring's selection: overlap (informational; differs only where fp32 rounding reorders
    // near-equal scores at the threshold)
    std::vector<double> d64(static_cast<size_t>(n_tok));
    for (int32_t t = 0; t < n_tok; ++t) {
        double s0 = 0, s1 = 0, s2 = 0;
        for (int32_t d = 0; d < dim; ++d) {
            const double x = h2f(a[size_t(t) * size_t(dim) + size_t(d)]), y = h2f(b[size_t(t) * size_t(dim) + size_t(d)]);
            if (metric == diverge_metric::l2) {
                s0 += (x - y) * (x - y);
            } else {
                s0 += x * y;
                s1 += x * x;
                s2 += y * y;
            }
        }
        d64[size_t(t)] = metric == diverge_metric::l2 ? s0 : (s1 * s2 > 0 ? 1.0 - s0 / std::sqrt(s1 * s2) : 0.0);
    }
    std::vector<int32_t> idx(static_cast<size_t>(n_tok));
    for (int32_t i = 0; i < n_tok; ++i) idx[size_t(i)] = i;
    std::stable_sort(idx.begin(), idx.end(), [&](int32_t x, int32_t y) { return d64[size_t(x)] > d64[size_t(y)]; });
    std::vector<char> in64(size_t(n_tok), 0);
    for (int32_t i = 0; i < k; ++i) in64[size_t(idx[size_t(i)])] = 1;
    int64_t ov = 0;
    for (int32_t i = 0; i < k; ++i) ov += in64[size_t(gsel[size_t(i)])];
    // timing: score + select, and score alone
    for (int32_t i = 0; i < 3; ++i) score_stitch_divergence(da, db, stitch_dtype::f16, n_tok, dim, metric, k, dsc, dsel, nullptr, err);
    cudaEvent_t e0, e1;
    CK(cudaEventCreate(&e0));
    CK(cudaEventCreate(&e1));
    const int32_t iters = 50;
    float t_all = 0, t_score = 0;
    CK(cudaEventRecord(e0, nullptr));
    for (int32_t i = 0; i < iters; ++i) score_stitch_divergence(da, db, stitch_dtype::f16, n_tok, dim, metric, k, dsc, dsel, nullptr, err);
    CK(cudaEventRecord(e1, nullptr));
    CK(cudaEventSynchronize(e1));
    CK(cudaEventElapsedTime(&t_all, e0, e1));
    CK(cudaEventRecord(e0, nullptr));
    for (int32_t i = 0; i < iters; ++i) score_stitch_divergence(da, db, stitch_dtype::f16, n_tok, dim, metric, 0, dsc, nullptr, nullptr, err);
    CK(cudaEventRecord(e1, nullptr));
    CK(cudaEventSynchronize(e1));
    CK(cudaEventElapsedTime(&t_score, e0, e1));
    CK(cudaEventDestroy(e0));
    CK(cudaEventDestroy(e1));
    const double us_all = double(t_all) * 1e3 / iters, us_score = double(t_score) * 1e3 / iters;
    char detail[500];
    std::snprintf(detail, sizeof detail,
                  "\n        k %d (%.0f%%): scores bitwise vs CPU replay %lld/%d mismatches; selection == CPU reference "
                  "%lld/%d (%.2f%%); overlap with FP64 scoring %.2f%%"
                  "\n        score+select %.1f us (score %.1f us, select %.1f us), %.1f GB/s scored",
                  k, frac * 100.0, (long long)sc_mis, n_tok, (long long)sel_match, k,
                  k ? 100.0 * double(sel_match) / k : 100.0, k ? 100.0 * double(ov) / k : 100.0, us_all, us_score,
                  us_all - us_score, double(n) * 4.0 / (us_score * 1e-6) / 1e9);
    const std::string what = std::string("divergence ") + (metric == diverge_metric::l2 ? "L2" : "cosine") + ", " +
                             std::to_string(n_tok) + " tok x " + std::to_string(dim) + " FP16" + (ties ? ", half tied at 0" : "");
    expect(ok && sc_mis == 0 && sel_match == k, what.c_str(), detail + (err.empty() ? "" : "  " + err));
    CK(cudaFree(da));
    CK(cudaFree(db));
    CK(cudaFree(dsc));
    CK(cudaFree(dsel));
}

static void diverge_edges(int32_t dev) {
    CK(cudaSetDevice(dev));
    std::string err;
    const int32_t n_tok = 1000, dim = 64;
    std::vector<uint16_t> a(size_t(n_tok * dim), f2h(0.5f)), b = a;
    for (int32_t t = 0; t < n_tok; t += 3) b[size_t(t * dim)] = f2h(0.75f);  // every third token diverges equally
    void *   da = nullptr, *db = nullptr;
    float *  dsc = nullptr;
    int32_t * dsel = nullptr;
    CK(cudaMalloc(&da, a.size() * 2));
    CK(cudaMalloc(&db, b.size() * 2));
    CK(cudaMalloc(&dsc, size_t(n_tok + 1) * 4));
    CK(cudaMalloc(&dsel, size_t(n_tok) * 4));
    CK(cudaMemcpy(da, a.data(), a.size() * 2, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(db, b.data(), b.size() * 2, cudaMemcpyHostToDevice));
    bool ok = true;
    for (int32_t k : {0, 1, 100, 334, 335, 999, 1000}) {
        ok = ok && score_stitch_divergence(da, db, stitch_dtype::f16, n_tok, dim, diverge_metric::l2, k, dsc, dsel, nullptr, err);
        CK(cudaDeviceSynchronize());
        std::vector<int32_t> g(static_cast<size_t>(k));
        if (k) CK(cudaMemcpy(g.data(), dsel, size_t(k) * 4, cudaMemcpyDeviceToHost));
        std::vector<float> sc;
        score_stitch_divergence_ref(a.data(), b.data(), stitch_dtype::f16, n_tok, dim, diverge_metric::l2, sc);
        std::vector<int32_t> r;
        select_topk_ref(sc, k, r);
        ok = ok && g == r;
    }
    // misaligned scores pointer (4-byte aligned, not 16-byte aligned) for both L2 and cosine
    for (diverge_metric mt : {diverge_metric::l2, diverge_metric::cosine}) {
        ok = ok && score_stitch_divergence(da, db, stitch_dtype::f16, n_tok, dim, mt, 150, dsc + 1, dsel, nullptr, err);
        CK(cudaDeviceSynchronize());
        std::vector<int32_t> g(150);
        CK(cudaMemcpy(g.data(), dsel, 150 * 4, cudaMemcpyDeviceToHost));
        std::vector<float> sc;
        score_stitch_divergence_ref(a.data(), b.data(), stitch_dtype::f16, n_tok, dim, mt, sc);
        std::vector<int32_t> r;
        select_topk_ref(sc, 150, r);
        ok = ok && g == r;
    }
    ok = ok && stitch_topk_count(32768, 0.15f) == 4916 && stitch_topk_count(100, 0.15f) == 15 &&
         stitch_topk_count(10, 0.0f) == 0 && stitch_topk_count(10, 1.5f) == 10;
    expect(ok, "divergence edges: k = 0, 1, all-ties boundaries (334 / 335 of 1000), n - 1, n; misaligned scores; topk counts", err);
    CK(cudaFree(da));
    CK(cudaFree(db));
    CK(cudaFree(dsc));
    CK(cudaFree(dsel));
}

static int32_t pick_device() {
    int32_t n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n < 1) return -1;
    int32_t best = 0;
    size_t  best_free = 0;
    for (int32_t d = 0; d < n; ++d) {
        size_t fr = 0, tot = 0;
        if (cudaSetDevice(d) == cudaSuccess && cudaMemGetInfo(&fr, &tot) == cudaSuccess && fr > best_free) {
            best_free = fr;
            best = d;
        }
    }
    printf("[gpu] %d device(s); using device %d (%.1f GiB free)\n", n, best, double(best_free) / 1073741824.0);
    return best;
}

int main(int argc, char ** argv) {
    std::string dir = "/tmp/fnfl-cartridge-test-" + std::to_string(getpid());
    bool gpu = true, bench = true;
    for (int i = 1; i < argc; ++i) {
        if (!std::strcmp(argv[i], "--dir") && i + 1 < argc) dir = argv[++i];
        else if (!std::strcmp(argv[i], "--no-gpu")) gpu = false;
        else if (!std::strcmp(argv[i], "--no-bench")) bench = false;
        else {
            printf("usage: fnfl-cartridge-test [--dir DIR] [--no-gpu] [--no-bench]\n");
            return 2;
        }
    }
    store_tests(dir);
    int32_t dev = gpu ? pick_device() : -1;
    if (gpu && dev < 0) {
        expect(false, "a GPU (pass --no-gpu to skip the GPU tests)");
        gpu = false;
    }
    if (bench && gpu) {
        store_bench(dir, 256, dev);
        store_bench(dir, 512, dev);
    }
    if (gpu) {
        stitch_guards(dev);
        const stitch_case c25 = {"25K reordered", {1024, 8192, 8192, 8192}, {0, 3, 1, 2},
                                 {"System", "File A", "File B", "File C"}};
        const stitch_case c25b = {"25K other order", {1024, 8192, 8192, 8192}, {0, 1, 2, 3},
                                  {"System", "File A", "File B", "File C"}};
        const stitch_case c64 = {"64K reordered", {1024, 16128, 16128, 16128, 16128}, {0, 4, 3, 1, 2},
                                 {"System", "File A", "File B", "File C", "File D"}};
        for (stitch_dtype dt : {stitch_dtype::f16, stitch_dtype::f32}) {
            stitch_geom g;  // qwen4: n_kv 2, head_dim 256, partial NeoX n_rot 64, base 1e7
            g.dtype = dt;
            stitch_geom y = g;
            y.rope.mode = fn::kv::rope_yarn;
            y.rope.factor = 2.0f;
            y.rope.orig_ctx = 32768;
            for (const stitch_case * sc : {&c25, &c64}) {
                stitch_case_run(*sc, g, "NeoX", dev);
                stitch_case_run(*sc, y, "YaRN 2x", dev);
            }
            stitch_case_run(c25b, g, "NeoX", dev);
            // the same 25K layout in a cache window whose row 0 sits at position 1,000,000 (fp32 angle carry)
            stitch_case_run(c25, g, "NeoX", dev, 1000000);
            stitch_geom y1m = y;
            y1m.rope.orig_ctx = 262144;
            y1m.rope.factor = 4.0f;
            stitch_case_run(c25, y1m, "YaRN 4x (orig 256K)", dev, 1000000);
            stitch_geom full = g;  // full rotary head (n_rot == head_dim)
            full.head_dim = 128;
            full.n_rot = 128;
            full.n_kv = 8;
            full.freq_base = 1.0e6f;
            stitch_case_run(c25, full, "NeoX full-rotary", dev);
            stitch_geom dca = g;
            dca.rope.mode = fn::kv::rope_dca;
            dca.rope.dca_chunk = 8192;
            dca.rope.dca_local = 1024;
            stitch_case_run(c25, dca, "DCA 8192/1024", dev);
        }
        diverge_edges(dev);
        diverge_run(32768, 512, diverge_metric::l2, 0.15f, false, dev);
        diverge_run(32768, 512, diverge_metric::cosine, 0.15f, false, dev);
        diverge_run(32768, 512, diverge_metric::l2, 0.15f, true, dev);
        diverge_run(32768, 2560, diverge_metric::l2, 0.15f, false, dev);
        diverge_run(32768, 2560, diverge_metric::cosine, 0.15f, false, dev);
    }
    rm_tree(dir);
    printf("fnfl-cartridge-test: %d passed, %d failed\n", n_pass, n_fail);
    return n_fail == 0 ? 0 : 1;
}

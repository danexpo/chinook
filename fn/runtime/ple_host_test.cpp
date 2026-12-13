// CPU unit tests for native in-place BF16 PLE loading, fast-path BF16 row decode,
// ple_gather / ple_prefetch parity, and --fnfl-ple-gguf validation (issue #38).

#include "fn/borrowed/gguf_meta.h"
#include "fn/quant/decode.h"
#include "fn/quant/formats.h"
#include "fn/runtime/ple_host.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace {

int g_pass = 0;
int g_fail = 0;

#define CHECK(cond, msg)                                                                           \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));                 \
            ++g_fail;                                                                              \
            return false;                                                                          \
        }                                                                                          \
    } while (0)

// Minimal GGUF v3 binary writer (no gguf.h dependency; complies with check-includes.py)
namespace gguf_w {

constexpr uint32_t k_type_u32   = 4;
constexpr uint32_t k_type_i32   = 5;
constexpr uint32_t k_type_str   = 8;
constexpr uint32_t k_type_arr   = 9;
constexpr uint32_t k_type_u64   = 10;
constexpr uint32_t k_type_i64   = 11;

constexpr uint32_t k_ggml_f32   = 0;
constexpr uint32_t k_ggml_q8_0  = 8;
constexpr uint32_t k_ggml_bf16  = 30;

struct kv {
    std::string key;
    uint32_t    vtype = 0;
    uint32_t    arr_type = 0;
    std::string str_val;
    int64_t     int_val = 0;
    std::vector<int64_t> arr_vals;
};

struct tensor {
    std::string          name;
    std::vector<uint64_t> ne;
    uint32_t             ggml_type = k_ggml_bf16;
    std::vector<uint8_t> data;
};

void push_u32(std::vector<uint8_t> & out, uint32_t v) {
    for (int i = 0; i < 4; ++i) out.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xffu));
}

void push_u64(std::vector<uint8_t> & out, uint64_t v) {
    for (int i = 0; i < 8; ++i) out.push_back(static_cast<uint8_t>((v >> (8 * i)) & 0xffu));
}

void push_str(std::vector<uint8_t> & out, const std::string & s) {
    push_u64(out, s.size());
    out.insert(out.end(), s.begin(), s.end());
}

kv kv_str(std::string k, std::string v) {
    kv x;
    x.key     = std::move(k);
    x.vtype   = k_type_str;
    x.str_val = std::move(v);
    return x;
}

kv kv_u32(std::string k, uint32_t v) {
    kv x;
    x.key     = std::move(k);
    x.vtype   = k_type_u32;
    x.int_val = v;
    return x;
}

kv kv_i64(std::string k, int64_t v) {
    kv x;
    x.key     = std::move(k);
    x.vtype   = k_type_i64;
    x.int_val = v;
    return x;
}

kv kv_arr_i64(std::string k, std::vector<int64_t> v) {
    kv x;
    x.key      = std::move(k);
    x.vtype    = k_type_arr;
    x.arr_type = k_type_i64;
    x.arr_vals = std::move(v);
    return x;
}

kv kv_arr_u64(std::string k, std::vector<int64_t> v) {
    kv x;
    x.key      = std::move(k);
    x.vtype    = k_type_arr;
    x.arr_type = k_type_u64;
    x.arr_vals = std::move(v);
    return x;
}

bool write_file(const std::string & path, const std::vector<kv> & kvs, const std::vector<tensor> & tensors) {
    std::vector<uint8_t> buf;
    // magic "GGUF", version 3
    buf.push_back('G');
    buf.push_back('G');
    buf.push_back('U');
    buf.push_back('F');
    push_u32(buf, 3);
    push_u64(buf, tensors.size());
    push_u64(buf, kvs.size());

    for (const kv & item : kvs) {
        push_str(buf, item.key);
        push_u32(buf, item.vtype);
        if (item.vtype == k_type_str) {
            push_str(buf, item.str_val);
        } else if (item.vtype == k_type_u32 || item.vtype == k_type_i32) {
            push_u32(buf, static_cast<uint32_t>(item.int_val));
        } else if (item.vtype == k_type_u64 || item.vtype == k_type_i64) {
            push_u64(buf, static_cast<uint64_t>(item.int_val));
        } else if (item.vtype == k_type_arr) {
            push_u32(buf, item.arr_type);
            push_u64(buf, item.arr_vals.size());
            for (int64_t v : item.arr_vals) {
                if (item.arr_type == k_type_u32 || item.arr_type == k_type_i32) {
                    push_u32(buf, static_cast<uint32_t>(v));
                } else {
                    push_u64(buf, static_cast<uint64_t>(v));
                }
            }
        }
    }

    constexpr uint64_t align = 32;
    uint64_t off = 0;
    for (const tensor & t : tensors) {
        push_str(buf, t.name);
        push_u32(buf, static_cast<uint32_t>(t.ne.size()));
        for (uint64_t dim : t.ne) {
            push_u64(buf, dim);
        }
        push_u32(buf, t.ggml_type);
        push_u64(buf, off);
        off += (t.data.size() + align - 1) / align * align;
    }

    const size_t pad = (align - (buf.size() % align)) % align;
    buf.insert(buf.end(), pad, 0);
    for (const tensor & t : tensors) {
        buf.insert(buf.end(), t.data.begin(), t.data.end());
        const size_t tpad = (align - (t.data.size() % align)) % align;
        buf.insert(buf.end(), tpad, 0);
    }

    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    if (!f) return false;
    f.write(reinterpret_cast<const char *>(buf.data()), static_cast<std::streamsize>(buf.size()));
    return f.good();
}

} // namespace gguf_w

// Independent F32 widening reference from BF16 bit pattern
uint32_t ref_bf16_bits(uint16_t h) {
    return static_cast<uint32_t>(h) << 16;
}

bool test_decode_row_bf16_exhaustive() {
    // Check all 65,536 BF16 bit patterns (including +/-0, subnormals, normals, +/-inf, NaNs)
    std::vector<uint8_t> raw(65536 * 2 + 1, 0);
    for (uint32_t h = 0; h < 65536; ++h) {
        raw[h * 2 + 0] = static_cast<uint8_t>(h & 0xffu);
        raw[h * 2 + 1] = static_cast<uint8_t>((h >> 8) & 0xffu);
    }
    std::vector<float> out(65536, 0.0f);
    CHECK(fn::quant::decode_row(fn::quant::wfmt::bf16, raw.data(), out.data(), 65536),
          "decode_row(bf16, 65536) failed");
    for (uint32_t h = 0; h < 65536; ++h) {
        uint32_t got = 0;
        std::memcpy(&got, &out[h], 4);
        CHECK(got == ref_bf16_bits(static_cast<uint16_t>(h)), "BF16 decode_row bit mismatch");
    }

    // Unaligned source pointer at exact ple_head_dim (128 for Qwen4, 160 for Flash-Next)
    constexpr int32_t dim = fn::runtime::ple_head_dim;
    std::vector<uint8_t> unaligned(size_t(dim) * 2 + 3, 0xaa);
    for (int32_t i = 0; i < dim; ++i) {
        const uint16_t h = static_cast<uint16_t>(0x3c00u + (i * 137u));
        unaligned[1 + size_t(i) * 2 + 0] = static_cast<uint8_t>(h & 0xffu);
        unaligned[1 + size_t(i) * 2 + 1] = static_cast<uint8_t>((h >> 8) & 0xffu);
    }
    std::vector<float> row_out(size_t(dim), 0.0f);
    CHECK(fn::quant::decode_row(fn::quant::wfmt::bf16, unaligned.data() + 1, row_out.data(), dim),
          "unaligned decode_row(bf16, ple_head_dim) failed");
    for (int32_t i = 0; i < dim; ++i) {
        const uint16_t h = static_cast<uint16_t>(0x3c00u + (i * 137u));
        uint32_t got = 0;
        std::memcpy(&got, &row_out[size_t(i)], 4);
        CHECK(got == ref_bf16_bits(h), "unaligned BF16 decode_row bit mismatch");
    }

    // Error paths
    CHECK(!fn::quant::decode_row(fn::quant::wfmt::bf16, nullptr, row_out.data(), dim), "null src accepted");
    CHECK(!fn::quant::decode_row(fn::quant::wfmt::bf16, raw.data(), nullptr, dim), "null dst accepted");
    CHECK(!fn::quant::decode_row(fn::quant::wfmt::bf16, raw.data(), row_out.data(), 0), "n=0 accepted");

    // F32 fast path (aligned and unaligned, including special values)
    const uint32_t f32_bits[8] = {
        0x00000000u, 0x80000000u, 0x3f800000u, 0xbf800000u,
        0x00000001u, 0x7f800000u, 0xff800000u, 0x7fc01234u,
    };
    std::vector<uint8_t> f32_raw(sizeof(f32_bits) + 3, 0xcc);
    std::memcpy(f32_raw.data() + 1, f32_bits, sizeof(f32_bits));
    float f32_out[8] = {};
    CHECK(fn::quant::decode_row(fn::quant::wfmt::f32, f32_raw.data() + 1, f32_out, 8),
          "unaligned decode_row(f32, 8) failed");
    CHECK(std::memcmp(f32_out, f32_bits, sizeof(f32_bits)) == 0, "decode_row(f32) bit mismatch");
    return true;
}

bool test_ple_gather_and_prefetch_bf16() {
    namespace fs = std::filesystem;
    namespace rt = fn::runtime;
    constexpr int32_t n_rows = 256;
    constexpr int32_t dim    = rt::ple_head_dim;
    constexpr int32_t rb     = dim * 2;
    const size_t table_bytes = size_t(n_rows) * size_t(rb);

    rt::ple_params p;
    p.wfmt       = fn::quant::wfmt::bf16;
    p.row_bytes  = rb;
    p.table_rows = n_rows;

    // Back the table with a real temporary file mapping so ple_prefetch(posix_madvise) exercises the real mmap path
    const fs::path tmp = fs::temp_directory_path() / ("fnfl_ple_bf16_test_" + std::to_string(getpid()) + ".bin");
    struct map_guard {
        fs::path path;
        void *   ptr = MAP_FAILED;
        size_t   len = 0;
        ~map_guard() {
            if (ptr != MAP_FAILED && ptr != nullptr) {
                munmap(ptr, len);
            }
            std::error_code ec;
            fs::remove(path, ec);
        }
    } mg{tmp, MAP_FAILED, table_bytes};

    std::vector<uint8_t> table_buf(table_bytes);
    for (int32_t r = 0; r < n_rows; ++r) {
        for (int32_t c = 0; c < dim; ++c) {
            const uint16_t h = static_cast<uint16_t>(((r * 977 + c * 31) ^ 0x3f80) & 0xffffu);
            table_buf[size_t(r) * rb + size_t(c) * 2 + 0] = static_cast<uint8_t>(h & 0xffu);
            table_buf[size_t(r) * rb + size_t(c) * 2 + 1] = static_cast<uint8_t>((h >> 8) & 0xffu);
        }
    }
    {
        std::ofstream f(tmp, std::ios::binary | std::ios::trunc);
        f.write(reinterpret_cast<const char *>(table_buf.data()), static_cast<std::streamsize>(table_buf.size()));
        CHECK(f.good(), "failed writing temporary BF16 PLE table");
    }
    int fd = open(tmp.c_str(), O_RDONLY);
    CHECK(fd >= 0, "open temp BF16 table failed");
    mg.ptr = mmap(nullptr, table_bytes, PROT_READ, MAP_PRIVATE, fd, 0);
    close(fd);
    CHECK(mg.ptr != MAP_FAILED, "mmap temp BF16 table failed");
    const uint8_t * table = static_cast<const uint8_t *>(mg.ptr);

    // Test gather + prefetch across rows = 1..ple_max_rows
    for (int32_t B = 1; B <= rt::ple_max_rows; ++B) {
        std::vector<int32_t> idx(size_t(B) * rt::ple_heads);
        for (int32_t i = 0; i < B * rt::ple_heads; ++i) {
            idx[size_t(i)] = (i * 19 + B * 7) % n_rows;
        }
        int32_t n_ranges = -1;
        std::string err;
        CHECK(rt::ple_prefetch(p, table, idx.data(), B, n_ranges, err), ("ple_prefetch failed: " + err).c_str());
        CHECK(n_ranges > 0, "ple_prefetch returned 0 ranges on unpinned mapping");

        std::vector<float> e(size_t(B) * rt::ple_input, 0.0f);
        CHECK(rt::ple_gather(p, table, idx.data(), B, e.data()), "ple_gather(bf16) failed");
        for (int32_t t = 0; t < B; ++t) {
            for (int32_t h = 0; h < rt::ple_heads; ++h) {
                const int32_t row = idx[size_t(t) * rt::ple_heads + size_t(h)];
                for (int32_t c = 0; c < dim; ++c) {
                    const uint16_t b16 = static_cast<uint16_t>(((row * 977 + c * 31) ^ 0x3f80) & 0xffffu);
                    uint32_t got = 0;
                    std::memcpy(&got, &e[size_t(t) * rt::ple_input + size_t(h) * dim + size_t(c)], 4);
                    CHECK(got == ref_bf16_bits(b16), "ple_gather(bf16) bit mismatch vs F32 reference widening");
                }
            }
        }
    }

    // Out-of-bounds index rejection
    std::vector<int32_t> bad_idx(rt::ple_heads, 0);
    bad_idx[rt::ple_heads - 1] = n_rows;
    std::vector<float> e1(rt::ple_input, 0.0f);
    CHECK(!rt::ple_gather(p, table, bad_idx.data(), 1, e1.data()), "ple_gather accepted OOB row");
    int32_t nr = 0;
    std::string perr;
    CHECK(!rt::ple_prefetch(p, table, bad_idx.data(), 1, nr, perr), "ple_prefetch accepted OOB row");
    return true;
}

std::vector<gguf_w::kv> make_ple_kvs(int32_t rows_per_head) {
    namespace rt = fn::runtime;
    std::vector<int64_t> offsets(rt::ple_heads);
    std::vector<int64_t> vocabs(rt::ple_heads, rows_per_head);
    for (int32_t h = 0; h < rt::ple_heads; ++h) {
        offsets[size_t(h)] = int64_t(h) * rows_per_head;
    }
    return {
        gguf_w::kv_str("general.architecture", fn::arch),
        gguf_w::kv_arr_i64("qwen4exp.ple.layers", {rt::ple_layer}),
        gguf_w::kv_i64("qwen4exp.ple.ngram_size", rt::ple_ngram),
        gguf_w::kv_i64("qwen4exp.ple.heads_per_ngram", rt::ple_heads_per_ngram),
        gguf_w::kv_i64("qwen4exp.ple.conv_kernel", rt::ple_conv_kernel),
        gguf_w::kv_i64("qwen4exp.ple.eos_token_id", rt::ple_eos),
        gguf_w::kv_i64("qwen4exp.ple.image_token_id", 248056),
        gguf_w::kv_arr_u64("qwen4exp.ple.layer_multipliers", {1000003, 1000033, 1000037}),
        gguf_w::kv_arr_i64("qwen4exp.ple.head_offsets", offsets),
        gguf_w::kv_arr_i64("qwen4exp.ple.head_vocab_sizes", vocabs),
    };
}

gguf_w::tensor make_ple_tensor(uint32_t ggml_type, int64_t ne0, int64_t ne1) {
    gguf_w::tensor t;
    t.name      = "per_layer_token_embd.weight";
    t.ne        = {static_cast<uint64_t>(ne0), static_cast<uint64_t>(ne1)};
    t.ggml_type = ggml_type;
    size_t rb   = 0;
    if (ggml_type == gguf_w::k_ggml_bf16) rb = size_t(ne0) * 2;
    else if (ggml_type == gguf_w::k_ggml_q8_0) rb = size_t(ne0 / 32) * 34;
    else if (ggml_type == gguf_w::k_ggml_f32) rb = size_t(ne0) * 4;
    t.data.assign(size_t(ne1) * rb, 0);
    return t;
}

bool test_read_ple_params_and_override() {
    namespace fs = std::filesystem;
    namespace rt = fn::runtime;
    const fs::path dir = fs::temp_directory_path() / ("fnfl_ple_test_" + std::to_string(getpid()));
    fs::create_directories(dir);
    struct cleanup_guard {
        fs::path d;
        ~cleanup_guard() {
            std::error_code ec;
            fs::remove_all(d, ec);
        }
    } guard{dir};

    constexpr int32_t dim           = rt::ple_head_dim;
    constexpr int32_t rows_per_head = 4;
    constexpr int32_t total_rows    = rt::ple_heads * rows_per_head; // 64

    // 1. Single-file GGUF with native BF16 PLE table
    const std::string single_bf16 = (dir / "single-bf16.gguf").string();
    CHECK(gguf_w::write_file(single_bf16, make_ple_kvs(rows_per_head),
                             {make_ple_tensor(gguf_w::k_ggml_bf16, dim, total_rows)}),
          "write single-bf16.gguf failed");
    {
        rt::ple_params pp;
        std::string err;
        CHECK(rt::read_ple_params(single_bf16, pp, err), ("single-bf16 read_ple_params failed: " + err).c_str());
        CHECK(pp.wfmt == fn::quant::wfmt::bf16, "single-bf16 wfmt should be bf16");
        CHECK(pp.row_bytes == dim * 2, "single-bf16 row_bytes should be ple_head_dim * 2");
        CHECK(pp.table_rows == total_rows, "single-bf16 table_rows mismatch");
    }

    // 2. Split 2-shard model (shard 1 metadata + dummy weight; shard 2 Q8_0 PLE) + standalone BF16 override (only split.* KVs)
    const std::string shard1 = (dir / "model-00001-of-00002.gguf").string();
    const std::string shard2 = (dir / "model-00002-of-00002.gguf").string();
    const std::string ple_bf16 = (dir / "standalone-ple-bf16.gguf").string();
    {
        auto kvs1 = make_ple_kvs(rows_per_head);
        kvs1.push_back(gguf_w::kv_u32("split.no", 0));
        kvs1.push_back(gguf_w::kv_u32("split.count", 2));
        kvs1.push_back(gguf_w::kv_u32("split.tensors.count", 2));
        gguf_w::tensor dummy;
        dummy.name      = "blk.0.attn_norm.weight";
        dummy.ne        = {32};
        dummy.ggml_type = gguf_w::k_ggml_f32;
        dummy.data.assign(32 * 4, 0);
        CHECK(gguf_w::write_file(shard1, kvs1, {dummy}), "write shard1 failed");

        std::vector<gguf_w::kv> kvs2 = {
            gguf_w::kv_u32("split.no", 1),
            gguf_w::kv_u32("split.count", 2),
        };
        CHECK(gguf_w::write_file(shard2, kvs2, {make_ple_tensor(gguf_w::k_ggml_q8_0, dim, total_rows)}),
              "write shard2 failed");
        CHECK(gguf_w::write_file(ple_bf16, kvs2, {make_ple_tensor(gguf_w::k_ggml_bf16, dim, total_rows)}),
              "write standalone-ple-bf16 failed");
    }

    // Without override: reads shard2 Q8_0
    {
        rt::ple_params pp;
        std::string err;
        CHECK(rt::read_ple_params(shard1, pp, err), ("split default read_ple_params failed: " + err).c_str());
        CHECK(pp.wfmt == fn::quant::wfmt::q8_0, "default shard2 wfmt should be q8_0");
        CHECK(pp.row_bytes == dim / 32 * 34, "default shard2 row_bytes mismatch");
    }

    // With override (shard2 present): selects standalone BF16; fnfl_gguf_read_meta reports BF16 byte size
    {
        rt::ple_params pp;
        std::string err;
        CHECK(rt::read_ple_params(shard1, pp, err, ple_bf16), ("override read_ple_params failed: " + err).c_str());
        CHECK(pp.wfmt == fn::quant::wfmt::bf16, "override wfmt should be bf16");
        CHECK(pp.row_bytes == dim * 2, "override row_bytes should be ple_head_dim * 2");
        CHECK(pp.table_rows == total_rows, "override table_rows mismatch");

        fnfl_gguf_meta meta;
        CHECK(fnfl_gguf_read_meta(shard1, meta, err, ple_bf16), ("read_meta with override failed: " + err).c_str());
        const uint64_t expected_bytes = uint64_t(32 * 4) + uint64_t(total_rows) * uint64_t(dim * 2);
        CHECK(meta.size == expected_bytes, "read_meta size did not reflect BF16 override");
        CHECK(meta.n_tensors == 2, "read_meta n_tensors mismatch with override");
    }

    // With override and shard2 ABSENT on disk: both read_ple_params and fnfl_gguf_read_meta succeed
    fs::remove(shard2);
    {
        rt::ple_params pp;
        std::string err;
        CHECK(rt::read_ple_params(shard1, pp, err, ple_bf16),
              ("override without shard2 read_ple_params failed: " + err).c_str());
        CHECK(pp.wfmt == fn::quant::wfmt::bf16, "override without shard2 wfmt should be bf16");

        fnfl_gguf_meta meta;
        CHECK(fnfl_gguf_read_meta(shard1, meta, err, ple_bf16),
              ("read_meta with override and absent shard2 failed: " + err).c_str());
        const uint64_t expected_bytes = uint64_t(32 * 4) + uint64_t(total_rows) * uint64_t(dim * 2);
        CHECK(meta.size == expected_bytes, "read_meta size mismatch with absent shard2");
    }

    // 3. Override with matching ple.* metadata succeeds
    {
        rt::ple_params pp;
        std::string err;
        CHECK(rt::read_ple_params(shard1, pp, err, single_bf16),
              ("override with matching ple.* metadata failed: " + err).c_str());
        CHECK(pp.wfmt == fn::quant::wfmt::bf16, "matching-meta override wfmt should be bf16");
    }

    // 4. Negative cases for --fnfl-ple-gguf validation
    // 4a. Mismatched layer_multipliers
    {
        const std::string bad_mult = (dir / "bad-mult.gguf").string();
        auto kvs = make_ple_kvs(rows_per_head);
        for (auto & item : kvs) {
            if (item.key == "qwen4exp.ple.layer_multipliers") {
                item.arr_vals[1] += 1;
            }
        }
        CHECK(gguf_w::write_file(bad_mult, kvs, {make_ple_tensor(gguf_w::k_ggml_bf16, dim, total_rows)}),
              "write bad-mult failed");
        rt::ple_params pp;
        std::string err;
        CHECK(!rt::read_ple_params(shard1, pp, err, bad_mult), "mismatched layer_multipliers accepted");
        CHECK(err.find("layer_multipliers") != std::string::npos, "error did not name layer_multipliers");
    }

    // 4b. Mismatched general.architecture
    {
        const std::string bad_arch = (dir / "bad-arch.gguf").string();
        CHECK(gguf_w::write_file(bad_arch, {gguf_w::kv_str("general.architecture", "qwen35")},
                                 {make_ple_tensor(gguf_w::k_ggml_bf16, dim, total_rows)}),
              "write bad-arch failed");
        rt::ple_params pp;
        std::string err;
        CHECK(!rt::read_ple_params(shard1, pp, err, bad_arch), "mismatched architecture accepted");
        CHECK(err.find("general.architecture") != std::string::npos, "error did not name general.architecture");
    }

    // 4c. Wrong ne[0] (e.g. Flash-Next 160 vs Qwen4 128)
    {
        const std::string bad_dim = (dir / "bad-dim.gguf").string();
        const int64_t wrong_dim   = (dim == 128) ? 160 : 128;
        CHECK(gguf_w::write_file(bad_dim, {}, {make_ple_tensor(gguf_w::k_ggml_bf16, wrong_dim, total_rows)}),
              "write bad-dim failed");
        rt::ple_params pp;
        std::string err;
        CHECK(!rt::read_ple_params(shard1, pp, err, bad_dim), "wrong ne[0] accepted");
    }

    // 4d. Too few rows (table_rows < offset + vocab)
    {
        const std::string short_rows = (dir / "short-rows.gguf").string();
        CHECK(gguf_w::write_file(short_rows, {}, {make_ple_tensor(gguf_w::k_ggml_bf16, dim, total_rows - 1)}),
              "write short-rows failed");
        rt::ple_params pp;
        std::string err;
        CHECK(!rt::read_ple_params(shard1, pp, err, short_rows), "too-short table_rows accepted");
    }

    // 4e. Unsupported tensor type (F32)
    {
        const std::string bad_type = (dir / "bad-type.gguf").string();
        CHECK(gguf_w::write_file(bad_type, {}, {make_ple_tensor(gguf_w::k_ggml_f32, dim, total_rows)}),
              "write bad-type failed");
        rt::ple_params pp;
        std::string err;
        CHECK(!rt::read_ple_params(shard1, pp, err, bad_type), "F32 PLE table accepted");
    }

    // 4f. Missing per_layer_token_embd.weight in override GGUF
    {
        const std::string no_ple = (dir / "no-ple.gguf").string();
        gguf_w::tensor dummy;
        dummy.name      = "other.weight";
        dummy.ne        = {32};
        dummy.ggml_type = gguf_w::k_ggml_f32;
        dummy.data.assign(32 * 4, 0);
        CHECK(gguf_w::write_file(no_ple, {}, {dummy}), "write no-ple failed");
        rt::ple_params pp;
        std::string err;
        CHECK(!rt::read_ple_params(shard1, pp, err, no_ple), "override missing PLE tensor accepted");
        CHECK(err.find("per_layer_token_embd.weight") != std::string::npos,
              "error did not name missing per_layer_token_embd.weight");

        fnfl_gguf_meta meta;
        CHECK(!fnfl_gguf_read_meta(shard1, meta, err, no_ple), "read_meta accepted override missing PLE tensor");
    }

    // 4g. Nonexistent override file
    {
        rt::ple_params pp;
        std::string err;
        CHECK(!rt::read_ple_params(shard1, pp, err, (dir / "does-not-exist.gguf").string()),
              "nonexistent override accepted");
    }

    // 4h. Mismatched scalar ple.* metadata (eos_token_id)
    {
        const std::string bad_eos = (dir / "bad-eos.gguf").string();
        auto kvs = make_ple_kvs(rows_per_head);
        for (auto & item : kvs) {
            if (item.key == "qwen4exp.ple.eos_token_id") {
                item.int_val += 1;
            }
        }
        CHECK(gguf_w::write_file(bad_eos, kvs, {make_ple_tensor(gguf_w::k_ggml_bf16, dim, total_rows)}),
              "write bad-eos failed");
        rt::ple_params pp;
        std::string err;
        CHECK(!rt::read_ple_params(shard1, pp, err, bad_eos), "mismatched eos_token_id accepted");
        CHECK(err.find("eos_token_id") != std::string::npos, "error did not name eos_token_id");
    }

    // 4i. Missing weight shard caught early via split.tensors.count in fnfl_gguf_read_meta
    {
        const std::string shard3_1 = (dir / "split3-00001-of-00003.gguf").string();
        auto kvs = make_ple_kvs(rows_per_head);
        kvs.push_back(gguf_w::kv_u32("split.no", 0));
        kvs.push_back(gguf_w::kv_u32("split.count", 3));
        kvs.push_back(gguf_w::kv_u32("split.tensors.count", 5)); // shard 2 (missing) would hold 3 weights
        gguf_w::tensor dummy;
        dummy.name      = "blk.0.attn_norm.weight";
        dummy.ne        = {32};
        dummy.ggml_type = gguf_w::k_ggml_f32;
        dummy.data.assign(32 * 4, 0);
        CHECK(gguf_w::write_file(shard3_1, kvs, {dummy}), "write split3 shard 1 failed");
        fnfl_gguf_meta meta;
        std::string err;
        CHECK(!fnfl_gguf_read_meta(shard3_1, meta, err, ple_bf16),
              "read_meta accepted missing non-PLE weight shard");
        CHECK(err.find("missing model shard") != std::string::npos,
              "error did not report missing model shard");
    }

    // 4j. Non-qwen4exp model with --fnfl-ple-gguf fails with clear arch error even if shard 2 is missing
    {
        const std::string q35_1 = (dir / "q35-00001-of-00002.gguf").string();
        std::vector<gguf_w::kv> kvs = {
            gguf_w::kv_str("general.architecture", "qwen35"),
            gguf_w::kv_u32("split.no", 0),
            gguf_w::kv_u32("split.count", 2),
        };
        gguf_w::tensor dummy;
        dummy.name      = "blk.0.attn_norm.weight";
        dummy.ne        = {32};
        dummy.ggml_type = gguf_w::k_ggml_f32;
        dummy.data.assign(32 * 4, 0);
        CHECK(gguf_w::write_file(q35_1, kvs, {dummy}), "write q35 shard 1 failed");
        fnfl_gguf_meta meta;
        std::string err;
        CHECK(!fnfl_gguf_read_meta(q35_1, meta, err, ple_bf16), "read_meta accepted --fnfl-ple-gguf on qwen35");
        CHECK(err.find("only supported on qwen4exp") != std::string::npos,
              "error did not report qwen4exp-only support");
    }

    // 4k. Override GGUF carrying extra tensors alongside per_layer_token_embd.weight succeeds
    {
        const std::string multi_ple = (dir / "multi-tensor-ple.gguf").string();
        gguf_w::tensor extra;
        extra.name      = "blk.0.attn_norm.weight";
        extra.ne        = {32};
        extra.ggml_type = gguf_w::k_ggml_f32;
        extra.data.assign(32 * 4, 0);
        CHECK(gguf_w::write_file(multi_ple, {}, {extra, make_ple_tensor(gguf_w::k_ggml_bf16, dim, total_rows)}),
              "write multi-tensor-ple failed");
        rt::ple_params pp;
        std::string err;
        CHECK(rt::read_ple_params(shard1, pp, err, multi_ple),
              ("multi-tensor override read_ple_params failed: " + err).c_str());
        CHECK(pp.wfmt == fn::quant::wfmt::bf16, "multi-tensor override wfmt should be bf16");
    }

    return true;
}

template <typename Fn> void run_test(const char * name, Fn && fn) {
    if (fn()) {
        std::printf("PASS: %s\n", name);
        ++g_pass;
    } else {
        std::printf("FAIL: %s\n", name);
    }
}

} // namespace

int main() {
    run_test("decode_row_bf16_exhaustive", test_decode_row_bf16_exhaustive);
    run_test("ple_gather_and_prefetch_bf16", test_ple_gather_and_prefetch_bf16);
    run_test("read_ple_params_and_override", test_read_ple_params_and_override);
    std::printf("fnfl-ple-host-test: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}

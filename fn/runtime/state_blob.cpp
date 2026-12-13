// P1 (lab-ctxcp): the state blob's wire format, host-only (see fn/runtime/state_blob.h).
#include "fn/runtime/state_blob.h"

#include <algorithm>
#include <cstdint>
#include <cstring>

namespace fn::runtime {

bool ctx_fp_nonzero(const uint8_t fp[ctx_fp_bytes]) {
    if (fp == nullptr) {
        return false;
    }
    uint8_t acc = 0;
    for (size_t i = 0; i < ctx_fp_bytes; ++i) {
        acc |= fp[i];
    }
    return acc != 0;
}

uint64_t ctx_fp_u64(const uint8_t fp[ctx_fp_bytes]) {
    if (fp == nullptr) {
        return 0;
    }
    uint64_t v = 0;
    for (size_t i = 0; i < 8; ++i) {
        v = (v << 8) | uint64_t(fp[i]);
    }
    return v;
}

std::string ctx_fp_hex(const uint8_t fp[ctx_fp_bytes], size_t n_bytes) {
    if (fp == nullptr) {
        return std::string(n_bytes * 2, '0');
    }
    static constexpr char kHex[] = "0123456789abcdef";
    const size_t n = std::min(n_bytes, ctx_fp_bytes);
    std::string out;
    out.reserve(n * 2);
    for (size_t i = 0; i < n; ++i) {
        out.push_back(kHex[fp[i] >> 4]);
        out.push_back(kHex[fp[i] & 0x0f]);
    }
    return out;
}

const std::vector<const char *> & ctx_class_names() {
    // verbatim from fn/model/state.cpp's reservations, the order target::clear_slot's list walks
    // (target.cpp:966-970, minus "draft round (DR1)": rewind zeroes it deliberately, so it never
    // travels); the draft index classes travel with the KV (target::rewind keeps "the draft index
    // with the KV", target.cpp:1013), so they join behind their KV class
    static const std::vector<const char *> names = {
        "target KV (K0)",
        "target index keys and summaries",
        "target index keys (ME6)",
        "GDN state",
        "convolution histories",
        "draft KV (F16)",
        "draft index (SP2)",
        "draft index keys (ME6)",
    };
    return names;
}

namespace {
// a part's last word, whole (a "copy" is the draft indexer's GGUF copy, not a "k_proj copycat")
bool wname(const std::string & name, const char * w) {
    const size_t lw = std::strlen(w);
    return name.size() > lw && name[name.size() - lw - 1] == ' ' &&
           name.compare(name.size() - lw, lw, w) == 0;
}
}  // namespace

ctx_part_mode ctx_part_dump_mode(const std::string & cls, const std::string & part) {
    if (part.size() >= 4 && part.compare(part.size() - 4, 4, "copy") == 0) {
        return ctx_part_mode::skip; // the draft indexer's weight copies belong to the load, not a prompt
    }
    if (part == "select depth") {
        return ctx_part_mode::whole; // 4 bytes, always mapped in the fixed tail
    }
    if (wname(part, "summaries")) {
        // QSA summary tiles (32 blocks = 128 cells -> 16,384 bytes/tile): dump only the populated prefix
        // so pooled (-np > 1) slots never touch unmapped pages and short prompts stay compact in RAM.
        // Target summaries are always valid through rows.n; draft sparse summaries only through rows.index_n.
        return cls.find("draft") != std::string::npos ? ctx_part_mode::summaries_index
                                                      : ctx_part_mode::summaries_n;
    }
    if (wname(part, "K") || wname(part, "V") || wname(part, "keys") || wname(part, "scales")) {
        // a bare "K" is never a row part's name (they are "L<l> K"); requiring the delimiter keeps
        // the rule about names, not about letters
        if (cls.find("draft") != std::string::npos) {
            // draft KV holds rows.draft_n; draft index (SP2) keys only hold rows.index_n (0 under dense draft)
            return cls.find("index") != std::string::npos ? ctx_part_mode::rows_index
                                                          : ctx_part_mode::rows_draft;
        }
        // target KV and target index keys are always populated through rows.n
        return ctx_part_mode::rows_n;
    }
    return ctx_part_mode::whole; // GDN banks and records, convolution histories: capacity-sized
}

bool ctx_blob_plan(std::vector<ctx_blob_sec> & secs, int64_t & total,
                   const std::vector<const model::buffer_class *> & classes, int64_t cells,
                   const ctx_rows & rows, int64_t state_bytes, std::string & err) {
    secs.clear();
    total = 0;
    if (cells < 1 || rows.n < 1 || rows.n > cells || rows.draft_n < 0 || rows.draft_n > cells ||
        rows.index_n < 0 || rows.index_n > cells) {
        err = "state blob: rows n " + std::to_string(rows.n) + " / draft " + std::to_string(rows.draft_n) +
              " / index " + std::to_string(rows.index_n) + " outside the slot's 0 .. cells " + std::to_string(cells);
        return false;
    }
    if (state_bytes < 0) {
        err = "state blob: negative state bytes";
        return false;
    }
    if (classes.size() != ctx_class_names().size()) {
        err = "state blob: " + std::to_string(classes.size()) + " classes for " +
              std::to_string(ctx_class_names().size()) + " names";
        return false;
    }
    int64_t off = 0; // from the blob's start; the table reserves ctx_blob_table_bytes(n_secs),
    // so the plan runs in two passes: sections first (to count), then offsets with the table sized.
    const auto emit = [&](int32_t cls, int32_t part, int32_t card, int64_t cap, int64_t bytes) {
        if (bytes < 0) {
            bytes = 0;
        }
        secs.push_back(ctx_blob_sec{cls, part, card, cap, bytes, -1});
    };
    // the state sections first: a checkpoint's bytes, a card (single-card engines dump card 0 twice
    // only when the model says so - the dump layer passes what the engine holds per card)
    const int32_t cards = state_bytes > 0 ? 2 : 0;
    for (int32_t c = 0; c < cards; ++c) {
        emit(ctx_cls_state, 0, c, state_bytes, state_bytes);
    }
    const auto & names = ctx_class_names();
    for (size_t i = 0; i < classes.size(); ++i) {
        const model::buffer_class * bc = classes[i];
        if (bc == nullptr) {
            continue; // class absent on this engine
        }
        for (size_t p = 0; p < bc->parts.size(); ++p) {
            const ctx_part_mode mode = ctx_part_dump_mode(names[i], bc->parts[p].name);
            if (mode == ctx_part_mode::skip) {
                continue;
            }
            const int64_t cnt = mode == ctx_part_mode::rows_n      ? rows.n
                              : mode == ctx_part_mode::rows_draft ? rows.draft_n
                              : mode == ctx_part_mode::rows_index ? rows.index_n
                                                                  : -1;
            const bool is_sum = mode == ctx_part_mode::summaries_n || mode == ctx_part_mode::summaries_index;
            const int64_t sum_rows = mode == ctx_part_mode::summaries_n ? rows.n : rows.index_n;
            for (int32_t c = 0; c < 2; ++c) {
                const int64_t cap = bc->parts[p].bytes[c];
                if (cap <= 0) {
                    continue; // a one(c, ...) part of the other card
                }
                int64_t bytes = cap;
                if (cnt >= 0) {
                    if (cap % cells != 0) {
                        err = std::string("state blob: ") + names[i] + " / " + bc->parts[p].name + " card " + std::to_string(c) +
                              " (" + std::to_string(cap) + ") is not a whole number of rows over " +
                              std::to_string(cells) + " cells";
                        return false;
                    }
                    bytes = cap / cells * cnt;
                } else if (is_sum && cap >= 16384 && cap % 16384 == 0) {
                    const int64_t n_blk = sum_rows / 4; // fn::qsa::blocks_complete
                    const int64_t tiles = n_blk > 0 ? (n_blk + 31) / 32 : 0;
                    bytes = std::min<int64_t>(cap, tiles * int64_t(16384));
                }
                if (bytes > 0) {
                    emit(int32_t(i), int32_t(p), c, cap, bytes);
                }
            }
        }
    }
    // offsets, with the table reserved ahead of the payload
    off = int64_t(ctx_blob_align(ctx_blob_table_bytes(int32_t(secs.size()))));
    for (auto & s : secs) {
        off = int64_t(ctx_blob_align(off));
        s.offset = off;
        off += s.bytes;
    }
    total = off;
    return true;
}

void ctx_blob_write(uint8_t * dst, const ctx_blob_head & head, const std::vector<ctx_blob_sec> & secs) {
    ctx_blob_head h = head;
    h.n_secs = int32_t(secs.size());
    std::memcpy(dst, &h, sizeof h);
    if (!secs.empty()) {
        std::memcpy(dst + sizeof(ctx_blob_head), secs.data(), sizeof(ctx_blob_sec) * secs.size());
    }
}

bool ctx_blob_read(const uint8_t * blob, int64_t total, ctx_blob_head & head, std::vector<ctx_blob_sec> & secs,
                   std::string & err) {
    secs.clear();
    if (blob == nullptr || total < int64_t(sizeof head)) {
        head = ctx_blob_head{};
        head.magic = 0; // not a blob: callers that inspect head after a refusal see no magic
        err = "state blob: total under the header";
        return false;
    }
    std::memcpy(&head, blob, sizeof head);
    if (head.magic != ctx_blob_magic || head.version != ctx_blob_version) {
        err = "state blob: not a state blob (magic/version)";
        return false;
    }
    if (head.n_secs < 0 || total < ctx_blob_table_bytes(head.n_secs)) {
        err = "state blob: total under the header table";
        return false;
    }
    secs.resize(size_t(head.n_secs));
    if (head.n_secs > 0) {
        std::memcpy(secs.data(), blob + sizeof(ctx_blob_head), sizeof(ctx_blob_sec) * size_t(head.n_secs));
    }
    int64_t prev = ctx_blob_table_bytes(head.n_secs);
    for (const auto & s : secs) {
        if (s.bytes < 0 || s.offset < prev || (s.offset & (ctx_sec_align - 1)) != 0 ||
            s.offset > total || s.bytes > total - s.offset) {
            err = "state blob: section table is not monotone and inside the total";
            return false;
        }
        prev = s.offset + s.bytes;
    }
    for (size_t i = 1; i < secs.size(); ++i) {
        for (size_t j = 0; j < i; ++j) {
            if (secs[i].cls == secs[j].cls && secs[i].part == secs[j].part && secs[i].card == secs[j].card) {
                err = "state blob: duplicate (cls, part, card)";
                return false;
            }
        }
    }
    if (head.cells < 1 || head.n < 1 || head.n > head.cells) {
        err = "state blob: header n outside 1 .. cells";
        return false;
    }
    return true;
}

int64_t ctx_blob_extent(const ctx_blob_head & head, const std::vector<ctx_blob_sec> & secs) {
    int64_t end = int64_t(ctx_blob_align(ctx_blob_table_bytes(head.n_secs)));
    for (const auto & s : secs) {
        if (s.offset < 0 || s.bytes < 0 || s.offset > INT64_MAX - s.bytes) {
            return INT64_MAX;
        }
        end = std::max(end, s.offset + s.bytes);
    }
    return end;
}

bool ctx_blob_adopt_check(const ctx_blob_head & head, const std::vector<ctx_blob_sec> & secs,
                          const std::vector<const model::buffer_class *> & classes, int64_t cells, ctx_kv_fmt fmt,
                          int64_t state_bytes, const uint8_t expected_fp[ctx_fp_bytes], std::string & err) {
    if (!ctx_fp_nonzero(expected_fp)) {
        err = "state blob: engine identity fingerprint is unset";
        return false;
    }
    if (!ctx_fp_nonzero(head.engine_fp)) {
        err = "state blob: missing identity fingerprint";
        return false;
    }
    if (std::memcmp(head.engine_fp, expected_fp, ctx_fp_bytes) != 0) {
        err = "state blob: engine identity fingerprint mismatch (blob " + ctx_fp_hex(head.engine_fp, 8) +
              ", engine " + ctx_fp_hex(expected_fp, 8) + ")";
        return false;
    }
    if (ctx_kv_fmt(head.fmt) != fmt) {
        err = "state blob: format-bound (dump fmt " + std::to_string(head.fmt) + ", engine " +
              std::to_string(int32_t(fmt)) + ")";
        return false;
    }
    if (head.cells != cells) {
        err = "state blob: a slot's cells " + std::to_string(head.cells) + " into an engine of " +
              std::to_string(cells);
        return false;
    }
    if (head.state_bytes != state_bytes) {
        err = "state blob: a checkpoint's bytes " + std::to_string(head.state_bytes) + " into " +
              std::to_string(state_bytes);
        return false;
    }
    if (classes.size() != ctx_class_names().size()) {
        err = "state blob: class count";
        return false;
    }
    bool have_state_card[2] = {false, false};
    for (const auto & s : secs) {
        if (s.cls == ctx_cls_state) {
            if (s.bytes != s.cap || s.cap != state_bytes || (s.card != 0 && s.card != 1)) {
                err = "state blob: a state section is not the engine's checkpoint size";
                return false;
            }
            have_state_card[s.card] = true;
            continue;
        }
        if (s.cls < 0 || size_t(s.cls) >= classes.size() || classes[size_t(s.cls)] == nullptr ||
            s.part < 0 || size_t(s.part) >= classes[size_t(s.cls)]->parts.size() || (s.card != 0 && s.card != 1)) {
            err = "state blob: section (cls, part, card) is not reserved here";
            return false;
        }
        const int64_t cap = classes[size_t(s.cls)]->parts[size_t(s.part)].bytes[s.card];
        if (cap != s.cap || s.bytes > s.cap) {
            err = std::string("state blob: ") + ctx_class_names()[size_t(s.cls)] + " capacity moved (" +
                  std::to_string(s.cap) + " into " + std::to_string(cap) + ")";
            return false;
        }
    }
    if (state_bytes > 0 && (!have_state_card[0] || !have_state_card[1])) {
        err = "state blob: missing checkpoint state section for card 0 or card 1";
        return false;
    }
    // the draft travels or it does not: a draft-reserving engine refuses a blob carrying no draft
    // KV (its restored draft would sit over zeroed rows); a blob with one into an engine without
    // the class was refused above as unreserved
    const auto & nm = ctx_class_names();
    for (size_t i = 0; i < nm.size(); ++i) {
        if (std::strcmp(nm[i], "draft KV (F16)") != 0) {
            continue;
        }
        bool secs_have = false;
        for (const auto & s : secs) {
            secs_have = secs_have || s.cls == int32_t(i);
        }
        const bool engine_has = classes[i] != nullptr;
        if (engine_has != secs_have) {
            err = std::string("state blob: the draft ") +
                  (engine_has ? "is reserved here but the blob carries no draft KV"
                              : "travels in the blob but is not reserved here");
            return false;
        }
        break;
    }
    return true;
}

bool ctx_blob_self_test(std::string & report) {
    int32_t    failed = 0;
    const auto line   = [&](const char * name, bool ok, const std::string & detail = "") {
        report += std::string("state-blob-test: ") + name + ": " + (ok ? "PASS" : "FAIL") +
                  (detail.empty() ? "" : " (" + detail + ")") + "\n";
        report += "\0"; // flush line by line: a crash leaves its trail (seen once: no trail, no cause)
        fputs(report.c_str(), stdout);
        fflush(stdout);
        report.clear();
        failed += ok ? 0 : 1;
    };

    // the dump-mode table over the real (class, part) names of state.cpp:140-260
    {
        using M = ctx_part_mode;
        const bool ok = ctx_part_dump_mode("target KV (K0)", "L10 K") == M::rows_n &&
                        ctx_part_dump_mode("target KV (K0)", "L10 V") == M::rows_n &&
                        ctx_part_dump_mode("target KV (K0)", "K scales") == M::rows_n &&
                        ctx_part_dump_mode("draft KV (F16)", "L48 K") == M::rows_draft &&
                        ctx_part_dump_mode("target index keys and summaries", "L7 keys") == M::rows_n &&
                        ctx_part_dump_mode("target index keys (ME6)", "L7 keys") == M::rows_n &&
                        ctx_part_dump_mode("draft index keys (ME6)", "L48 keys") == M::rows_index &&
                        ctx_part_dump_mode("draft index (SP2)", "L48 keys") == M::rows_index &&
                        ctx_part_dump_mode("draft index (SP2)", "L48 summaries") == M::summaries_index &&
                        ctx_part_dump_mode("draft index (SP2)", "indexer q_proj copy") == M::skip &&
                        ctx_part_dump_mode("draft index (SP2)", "select depth") == M::whole &&
                        ctx_part_dump_mode("target index keys and summaries", "L7 summaries") == M::summaries_n &&
                        ctx_part_dump_mode("GDN state", "L1 records") == M::whole &&
                        ctx_part_dump_mode("target KV (K0)", "xK") == M::whole &&
                        ctx_part_dump_mode("target KV (K0)", "K") == M::whole;
        line("dump-mode table (rows by class, weights skip, tables whole)", ok);
    }

    // a small engine at 4 cells: K0 (a 1024-byte K part and a 40-byte summaries table on card 0),
    // an index class (512-byte keys, card 0), a draft KV (4 x 64 on both cards)
    const auto mk3 = [](ctx_rows r, int64_t stb, std::vector<const model::buffer_class *> & cls_out,
                        std::vector<ctx_blob_sec> & secs_out, int64_t & total) {
        static model::buffer_class kv{"target KV (K0)", "", {}}; // outlives the plan: the caller keeps pointers
        kv.parts.push_back(model::part{"L0 K", {4 * 256, 0}});
        kv.parts.push_back(model::part{"L0 summaries", {40, 0}});
        static model::buffer_class ix{"target index keys and summaries", "", {}};
        ix.parts.push_back(model::part{"L0 keys", {4 * 128, 0}});
        static model::buffer_class dk{"draft KV (F16)", "", {}};
        dk.parts.push_back(model::part{"L48 K", {4 * 64, 4 * 64}});
        static model::buffer_class di{"draft index (SP2)", "", {}};
        di.parts.push_back(model::part{"L48 keys", {4 * 128, 0}});
        cls_out = {&kv, &ix, nullptr, nullptr, nullptr, &dk, &di, nullptr};
        std::string e;
        return ctx_blob_plan(secs_out, total, cls_out, 4, r, stb, e);
    };
    std::vector<ctx_blob_sec> secs;
    int64_t                   total = 0, stb = 96;
    std::string               err;
    {
        std::vector<const model::buffer_class *> none(8, nullptr);
        const bool n0       = ctx_blob_plan(secs, total, none, 4, ctx_rows{1, 0, 0}, 0, err) && secs.empty();
        const bool st_only  = ctx_blob_plan(secs, total, none, 4, ctx_rows{1, 0, 0}, stb, err) && secs.size() == 2 &&
                              secs[0].cls == ctx_cls_state && secs[0].bytes == stb;
        line("state-only plan and empty plan", n0 && st_only, err);
    }
    {
        std::vector<const model::buffer_class *> cls;
        const bool pfx = mk3(ctx_rows{2, 3, 1}, stb, cls, secs, total);
        int64_t kbytes = -1, sumbytes = -1, keys = -1, draft = -1;
        for (const auto & s : secs) {
            if (s.cls == 0 && s.part == 0 && s.card == 0) {
                kbytes = s.bytes; // rows [0, n) of a 1024-byte K
            }
            if (s.cls == 0 && s.part == 1) {
                sumbytes = s.bytes; // the summaries table travels whole
            }
            if (s.cls == 1 && s.part == 0) {
                keys = s.bytes; // target index keys: rows [0, n)
            }
            if (s.cls == 5 && s.part == 0 && s.card == 1) {
                draft = s.bytes; // draft KV: rows [0, draft_n) on both cards
            }
        }
        int64_t dkeys = -1;
        for (const auto & s : secs) {
            if (s.cls == 6 && s.part == 0) {
                dkeys = s.bytes; // draft index keys: rows [0, index_n)
            }
        }
        bool shape = true;
        int64_t prev = ctx_blob_table_bytes(int32_t(secs.size()));
        for (const auto & s : secs) {
            shape = shape && s.offset >= prev && (s.offset & 63) == 0 && s.offset + s.bytes <= 1 << 30;
            prev = s.offset + s.bytes;
        }
        const bool ok = pfx && kbytes == 2 * 256 && sumbytes == 40 && keys == 2 * 128 && dkeys == 128 && draft == 3 * 64 &&
                        total > ctx_blob_table_bytes(int32_t(secs.size())) && shape && err.empty();
        line("per-class rows: n / draft_n / index_n, tables whole, offsets monotone", ok, err);

        // adopt round trip against the same engine
        std::vector<uint8_t> blob(size_t(total + 8192), 0);
        uint8_t fp_a[ctx_fp_bytes] = {};
        uint8_t fp_b[ctx_fp_bytes] = {};
        uint8_t fp_zero[ctx_fp_bytes] = {};
        for (size_t i = 0; i < ctx_fp_bytes; ++i) {
            fp_a[i] = uint8_t(0x11 + i);
            fp_b[i] = uint8_t(0x11 + i);
        }
        fp_b[ctx_fp_bytes - 1] ^= 0x01; // 1-bit flip in the last byte
        ctx_blob_head        h;
        h.cells = 4;
        h.n     = 2;
        h.draft_n = 3;
        h.index_n = 1;
        h.key   = 0xabcd;
        h.tok_xxh64 = 0x123456789abcdef0ull;
        h.fmt   = int32_t(ctx_kv_fmt::resident_q8);
        h.state_bytes = stb;
        h.cur   = 2;
        h.gdn_steps   = 1;
        std::memcpy(h.engine_fp, fp_a, ctx_fp_bytes);
        ctx_blob_write(blob.data(), h, secs);
        ctx_blob_head  h2;
        std::vector<ctx_blob_sec> s2;
        const bool rt = ctx_blob_read(blob.data(), total, h2, s2, err) && h2.n == 2 && h2.draft_n == 3 &&
                        h2.key == 0xabcd && h2.tok_xxh64 == 0x123456789abcdef0ull &&
                        std::memcmp(h2.engine_fp, fp_a, ctx_fp_bytes) == 0 && s2.size() == secs.size() &&
                        std::memcmp(s2.data(), secs.data(), sizeof(ctx_blob_sec) * s2.size()) == 0;
        const bool ac = ctx_blob_adopt_check(h2, s2, cls, 4, ctx_kv_fmt::resident_q8, stb, fp_a, err);
        const bool fp_flip_no = !ctx_blob_adopt_check(h2, s2, cls, 4, ctx_kv_fmt::resident_q8, stb, fp_b, err);
        const bool fp_zero_exp_no = !ctx_blob_adopt_check(h2, s2, cls, 4, ctx_kv_fmt::resident_q8, stb, fp_zero, err);
        ctx_blob_head h2_zfp = h2;
        std::memset(h2_zfp.engine_fp, 0, ctx_fp_bytes);
        const bool fp_zero_blob_no = !ctx_blob_adopt_check(h2_zfp, s2, cls, 4, ctx_kv_fmt::resident_q8, stb, fp_a, err);
        const bool fmt_no = !ctx_blob_adopt_check(h2, s2, cls, 4, ctx_kv_fmt::resident_bf16, stb, fp_a, err);
        const bool cap_no = !ctx_blob_adopt_check(h2, s2, cls, 6, ctx_kv_fmt::resident_q8, stb, fp_a, err);
        model::buffer_class kv6{"target KV (K0)", "", {}};
        kv6.parts.push_back(model::part{"L0 K", {6 * 256, 0}});
        kv6.parts.push_back(model::part{"L0 summaries", {40, 0}});
        std::vector<const model::buffer_class *> cls6 = cls;
        cls6[0] = &kv6;
        const bool cap2 = !ctx_blob_adopt_check(h2, s2, cls6, 4, ctx_kv_fmt::resident_q8, stb, fp_a, err);
        // the draft's presence must match both ways
        std::vector<const model::buffer_class *> nodraft = cls;
        nodraft[5] = nullptr;
        const bool draft_no = !ctx_blob_adopt_check(h2, s2, nodraft, 4, ctx_kv_fmt::resident_q8, stb, fp_a, err);
        std::vector<uint8_t> b2(size_t(4096), 0); // a cold blob (draft_n 0: no draft sections) into a draft engine
        ctx_blob_head h3;
        h3.cells = 4;
        h3.n     = 2;
        h3.fmt   = int32_t(ctx_kv_fmt::resident_q8);
        h3.state_bytes = stb;
        std::memcpy(h3.engine_fp, fp_a, ctx_fp_bytes);
        std::vector<ctx_blob_sec> s3;
        int64_t t3 = 0;
        const bool cold = ctx_blob_plan(s3, t3, cls, 4, ctx_rows{2, 0, 0}, stb, err);
        ctx_blob_write(b2.data(), h3, s3);
        const bool draft_missing = !ctx_blob_adopt_check(h3, s3, cls, 4, ctx_kv_fmt::resident_q8, stb, fp_a, err);
        // v1 blob header must be refused by v2 reader
        std::vector<uint8_t> bv1 = blob;
        ctx_blob_head hv1 = h;
        hv1.version = 1;
        ctx_blob_write(bv1.data(), hv1, secs);
        const bool v1_no = !ctx_blob_read(bv1.data(), total, h2, s2, err);
        line("round trip; adopt accepts; fp/v1/fmt/cells/cap/no-draft refuse",
             rt && ac && fp_flip_no && fp_zero_exp_no && fp_zero_blob_no && v1_no &&
             fmt_no && cap_no && cap2 && draft_no && cold && draft_missing, err);

        // refuse a row part whose bytes do not divide into cells, and the row bounds
        model::buffer_class odd{"target KV (K0)", "", {}};
        odd.parts.push_back(model::part{"L0 V", {110, 0}}); // 110 over 4 cells is not whole rows
        std::vector<const model::buffer_class *> ocls(8, nullptr);
        ocls[0] = &odd;
        const bool odd_no = !ctx_blob_plan(secs, total, ocls, 4, ctx_rows{3, 0, 0}, 0, err);
        const bool nb = !ctx_blob_plan(secs, total, cls, 4, ctx_rows{0, 0, 0}, stb, err) &&
                        !ctx_blob_plan(secs, total, cls, 4, ctx_rows{5, 0, 0}, stb, err) &&
                        !ctx_blob_plan(secs, total, cls, 4, ctx_rows{2, 5, 0}, stb, err) &&
                        !ctx_blob_plan(secs, total, cls, 4, ctx_rows{2, 0, -1}, stb, err);
        line("a part over no whole rows refuses; rows bounds bite", odd_no && nb, err);
    }

    // header guards: bad magic, bad table
    {
        std::vector<uint8_t> b(4096, 0);
        ctx_blob_head        h;
        h.cells       = 4;
        h.n           = 2;
        h.state_bytes = 8;
        ctx_blob_sec   s[2] = {{ctx_cls_state, 0, 0, 8, 8, 320}, {ctx_cls_state, 0, 1, 8, 8, 64}}; // second before first
        ctx_blob_write(b.data(), h, {s[0], s[1]});
        ctx_blob_head h2;
        std::vector<ctx_blob_sec> s2;
        const bool bad_order = !ctx_blob_read(b.data(), 1024, h2, s2, err); // offsets not monotone
        b[0] ^= 0xff;
        const bool bad_magic = !ctx_blob_read(b.data(), 1024, h2, s2, err);
        line("table and magic guards bite", bad_order && bad_magic);

        // a total under the header refuses before reading (a truncated cartridge file); null refuses
        ctx_blob_head h3;
        h3.magic = 7;
        const bool short_no = !ctx_blob_read(b.data(), int64_t(sizeof(ctx_blob_head)) - 1, h3, s2, err) &&
                              h3.magic == 0 && !ctx_blob_read(nullptr, 4096, h3, s2, err) &&
                              !ctx_blob_read(b.data(), 0, h3, s2, err);
        line("a total under the header or a null blob refuses before reading", short_no);

        // signed int64 overflow in section offset + bytes must be refused without UB
        std::vector<uint8_t> ob(1024, 0);
        ctx_blob_head oh;
        oh.cells = 4;
        oh.n = 2;
        oh.state_bytes = 8;
        const ctx_blob_sec osec{ctx_cls_state, 0, 0, 256, 256, INT64_MAX - 63};
        ctx_blob_write(ob.data(), oh, {osec});
        oh.n_secs = 1;
        const bool ov_read = !ctx_blob_read(ob.data(), 1024, h2, s2, err);
        const bool ov_ext  = ctx_blob_extent(oh, {osec}) == INT64_MAX;
        line("section offset + bytes int64 overflow refused", ov_read && ov_ext);
    }

    // extent: a planned blob's extent is its total; an empty table is the aligned table alone
    {
        err.clear();
        model::buffer_class kv{"target KV (K0)", "", {}};
        kv.parts.push_back(model::part{"L0 K", {4 * 96, 4 * 96}});
        kv.parts.push_back(model::part{"L0 V", {4 * 96, 0}});
        std::vector<const model::buffer_class *> ecls(8, nullptr);
        ecls[0] = &kv;
        std::vector<ctx_blob_sec> es;
        int64_t etot = 0;
        bool ok = ctx_blob_plan(es, etot, ecls, 4, ctx_rows{3, 0, 0}, 40, err);
        std::vector<uint8_t> eb(size_t(std::max<int64_t>(etot, 1)), 0);
        ctx_blob_head eh;
        eh.cells = 4;
        eh.n = 3;
        eh.state_bytes = 40;
        if (ok) {
            ctx_blob_write(eb.data(), eh, es);
        }
        ctx_blob_head rh;
        std::vector<ctx_blob_sec> rs;
        ok = ok && ctx_blob_read(eb.data(), etot, rh, rs, err) && ctx_blob_extent(rh, rs) == etot &&
             ctx_blob_extent(ctx_blob_head{}, {}) == int64_t(ctx_blob_align(ctx_blob_table_bytes(0)));
        line("extent equals the planned total", ok, err);
        err.clear();
    }

    // tiled summaries prefix (pooled -np > 1 QSA summaries: 16,384 bytes per 128-cell tile)
    {
        model::buffer_class ix{"target index keys and summaries", "", {}};
        ix.parts.push_back(model::part{"L3 summaries", {128 * 16384, 0}}); // 1 page = 16384 cells
        model::buffer_class di{"draft index (SP2)", "", {}};
        di.parts.push_back(model::part{"L" + std::to_string(fn::n_layer) + " summaries", {128 * 16384, 0}});
        std::vector<const model::buffer_class *> tcls = {nullptr, &ix, nullptr, nullptr, nullptr, nullptr, &di, nullptr};
        std::vector<ctx_blob_sec> ts;
        int64_t ttot = 0;
        // n = 300 -> 75 blocks -> 3 tiles = 3 * 16384; index_n = 0 (dense draft) -> 0 bytes (omitted)
        const bool ok1 = ctx_blob_plan(ts, ttot, tcls, 16384, ctx_rows{300, 300, 0}, 0, err) &&
                         ts.size() == 1 && ts[0].cls == 1 && ts[0].bytes == 3 * 16384;
        // n = 3 (< 4 cells) -> 0 blocks -> 0 bytes
        const bool ok2 = ctx_blob_plan(ts, ttot, tcls, 16384, ctx_rows{3, 3, 0}, 0, err) && ts.empty();
        // sparse draft: n = 300, index_n = 128 -> 32 blocks -> 1 tile = 16384
        const bool ok3 = ctx_blob_plan(ts, ttot, tcls, 16384, ctx_rows{300, 300, 128}, 0, err) &&
                         ts.size() == 2 && ts[0].bytes == 3 * 16384 && ts[1].cls == 6 && ts[1].bytes == 16384;
        line("tiled QSA summaries prefix (target rows_n, draft rows_index)", ok1 && ok2 && ok3, err);
    }

    report += std::string("state-blob-test: ") + (failed ? "FAIL " : "PASS ") + std::to_string(failed) +
              " failure(s)\n";
    return failed == 0;
}

}  // namespace fn::runtime

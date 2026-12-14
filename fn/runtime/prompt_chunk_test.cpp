// CPU regression test for runtime --fnfl-prompt-chunk validation, state/lane/vision sizing, and half/split clamping.

#include "fn/model/prompt.h"
#include "fn/model/shapes.h"
#include "fn/model/state.h"
#include "fn/runtime/prompt_plan.h"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace {

int32_t g_pass = 0;
int32_t g_fail = 0;

void check(bool cond, const char * msg) {
    if (cond) {
        ++g_pass;
    } else {
        ++g_fail;
        std::fprintf(stderr, "FAIL: %s\n", msg);
    }
}

const fn::model::buffer_class * find_class(const std::vector<fn::model::buffer_class> & cls, const char * name) {
    for (const auto & c : cls) {
        if (c.name == name) {
            return &c;
        }
    }
    return nullptr;
}

}  // namespace

int main() {
    namespace md = fn::model;
    namespace rt = fn::runtime;

    // 1. valid_prompt_chunk_rows bounds and alignment
    check(!md::valid_prompt_chunk_rows(-256), "reject negative chunk rows");
    check(!md::valid_prompt_chunk_rows(0), "reject 0 in valid_prompt_chunk_rows");
    check(!md::valid_prompt_chunk_rows(256), "reject 256 (< min_prompt_chunk_rows)");
    check(!md::valid_prompt_chunk_rows(640), "reject non-multiple of 256");
    check(!md::valid_prompt_chunk_rows(md::prefill_stage_rows + 256), "reject above prefill_stage_rows");
    check(md::valid_prompt_chunk_rows(512), "accept 512");
    check(md::valid_prompt_chunk_rows(1024), "accept 1024");
    check(md::valid_prompt_chunk_rows(2048), "accept 2048");
    if (md::prefill_stage_rows >= 4096) {
        check(md::valid_prompt_chunk_rows(4096), "accept 4096");
    }
    check(md::valid_prompt_chunk_rows(md::prefill_stage_rows), "accept prefill_stage_rows");

    // 2. resolve_prompt_chunk_rows explicit override vs defaults
    check(md::resolve_prompt_chunk_rows(2048, false, false) == 2048, "explicit 2048 on 2-card resident");
    check(md::resolve_prompt_chunk_rows(2048, false, true) == 2048, "explicit 2048 on 2-card cached");
    check(md::resolve_prompt_chunk_rows(2048, true, false) == 2048, "explicit 2048 on 1-card resident");
    check(md::resolve_prompt_chunk_rows(2048, true, true) == 2048, "explicit 2048 on 1-card cached");
    check(md::resolve_prompt_chunk_rows(0, false, false) == md::prefill_stage_rows, "default 2-card == prefill_stage_rows");
    check(md::resolve_prompt_chunk_rows(0, true, true) == md::prefill_stage_rows, "default 1-card cached == prefill_stage_rows");

    // 3. resolve_lane1_rows caps lane 1 to min(lane_rows, prefill_stage_rows, chunk_rows)
    const int32_t l1_cap = md::lane_rows < md::prefill_stage_rows ? md::lane_rows : md::prefill_stage_rows;
    check(md::resolve_lane1_rows(8192) == l1_cap, "lane1(8192) == min(lane_rows, prefill_stage_rows)");
    check(md::resolve_lane1_rows(4096) == l1_cap, "lane1(4096) == min(lane_rows, prefill_stage_rows)");
    check(md::resolve_lane1_rows(2048) == (2048 < l1_cap ? 2048 : l1_cap), "lane1(2048) == 2048");
    check(md::resolve_lane1_rows(512) == 512, "lane1(512) == 512");

    // 4. state_classes PF1 staging and PB1 arena shrink accurately with prompt_chunk_rows
    auto make_sp = [](int32_t rc, bool single) {
        md::state_params sp;
        sp.n_cells           = 196608;
        sp.n_slots           = 1;
        sp.ple_conv_kernel   = 4;
        sp.ple_ngram         = 1;
        sp.single            = single;
        sp.kv_q8             = true;
        sp.prompt_chunk_rows = rc;
        return sp;
    };

    for (const bool single : { false, true }) {
        const auto def_cls = md::state_classes(make_sp(md::prefill_stage_rows, single));
        const auto c2048   = md::state_classes(make_sp(2048, single));
        const auto * pf_def = find_class(def_cls, "prefill staging (PF1)");
        const auto * pb_def = find_class(def_cls, "prefill arena (PB1)");
        const auto * pf_2k  = find_class(c2048, "prefill staging (PF1)");
        const auto * pb_2k  = find_class(c2048, "prefill arena (PB1)");
        check(pf_def != nullptr && pb_def != nullptr && pf_2k != nullptr && pb_2k != nullptr,
              "PF1 and PB1 classes present");
        if (pf_2k != nullptr && pb_2k != nullptr) {
            check(pf_2k->parts[0].bytes[0] == int64_t(2048) * fn::n_embd * 4, "PF1 slot 0 sized to 2048 rows");
            check(pf_2k->parts[1].bytes[0] == int64_t(2048) * fn::n_embd * 4, "PF1 slot 1 sized to 2048 rows");
            check(pb_2k->parts[0].bytes[0] == md::prompt_arena_bytes(2048, 1024, single, 0, 196608),
                  "PB1 card 0 sized to (2048, 1024)");
            check(pb_2k->parts[0].bytes[1] == md::prompt_arena_bytes(2048, 1024, single, 1, 196608),
                  "PB1 card 1 sized to (2048, 1024)");
        }
        if (md::prefill_stage_rows >= 4096 && !single && pf_def != nullptr && pb_def != nullptr) {
            const auto c4096   = md::state_classes(make_sp(4096, false));
            const auto * pf_4k = find_class(c4096, "prefill staging (PF1)");
            const auto * pb_4k = find_class(c4096, "prefill arena (PB1)");
            check(pf_4k != nullptr && pb_4k != nullptr, "4096 PF1 and PB1 present");
            if (pf_4k != nullptr && pb_4k != nullptr) {
                const int64_t saved_per_card =
                    (pf_def->allocation(0) + pb_def->allocation(0)) - (pf_4k->allocation(0) + pb_4k->allocation(0));
                check(saved_per_card > (400ll << 20), "2-card 8192->4096 frees >400 MiB/card");
                check(pf_4k->parts[0].bytes[0] == int64_t(4096) * fn::n_embd * 4, "PF1 slot 0 sized to 4096 rows");
                check(pb_4k->parts[0].bytes[0] == md::prompt_arena_bytes(4096, 2048, false, 0, 196608),
                      "PB1 card 0 sized to (4096, 2048)");
                std::printf("prompt-chunk-test: 2-card 8192->4096 saves %.1f MiB/card (PF1+PB1)\n",
                            double(saved_per_card) / 1048576.0);
            }
        }
    }

    // 5. lane_classes shrinks when max_lane_rows < lane_rows
    {
        const auto l_def  = md::lane_classes(196608);
        const auto l_2048 = md::lane_classes(196608, 2048);
        const auto * a_def = find_class(l_def, "other-reader arena (MU1)");
        const auto * s_def = find_class(l_def, "other-reader staging (MU1)");
        const auto * a_2k  = find_class(l_2048, "other-reader arena (MU1)");
        const auto * s_2k  = find_class(l_2048, "other-reader staging (MU1)");
        check(a_def != nullptr && s_def != nullptr && a_2k != nullptr && s_2k != nullptr, "MU1 classes present");
        if (a_def && s_def && a_2k && s_2k) {
            check(a_2k->parts[0].bytes[0] == md::prompt_arena_bytes(2048, 1024, false, 0, 196608),
                  "MU1 arena(2048) matches prompt_arena_bytes(2048, 1024)");
            check(s_2k->parts[0].bytes[0] == int64_t(2048) * fn::n_embd * 4, "MU1 staging(2048) == 2048 rows");
            check(a_def->parts[0].bytes[0] == md::prompt_arena_bytes(l1_cap, l1_cap / 2, false, 0, 196608),
                  "MU1 default arena matches min(lane_rows, prefill_stage_rows)");
            if (l1_cap > 2048) {
                check(a_2k->allocation(0) < a_def->allocation(0), "MU1 arena shrinks for 2048");
            }
        }
    }

    // 6. vision_params defaults match prefill_stage_rows and resolve_lane1_rows; custom lane_rows match vision_classes
    {
        md::vision_params vp_def;
        check(vp_def.lane_rows[0] == md::prefill_stage_rows, "vision_params default lane_rows[0] == prefill_stage_rows");
        check(vp_def.lane_rows[1] == md::resolve_lane1_rows(md::prefill_stage_rows),
              "vision_params default lane_rows[1] == resolve_lane1_rows(prefill_stage_rows)");

        for (const int32_t rc : { 512, 2048, 4096 }) {
            if (!md::valid_prompt_chunk_rows(rc)) {
                continue;
            }
            md::vision_params vp;
            vp.lanes        = 2;
            vp.lane_rows[0] = rc;
            vp.lane_rows[1] = md::resolve_lane1_rows(rc);
            const auto vcls = md::vision_classes(vp);
            const auto * work = find_class(vcls, "vision work (VIS1)");
            const auto * stg  = find_class(vcls, "vision staging (VIS1)");
            check(work != nullptr && stg != nullptr, "VIS1 classes present");
            if (work && stg) {
                for (int32_t l = 0; l < 2; ++l) {
                    const int32_t lr = vp.lane_rows[l];
                    check(work->parts[md::vision_lane_part(md::vp_planes, l)].bytes[0] == md::vision_plane_bytes(lr),
                          "VIS1 rope planes match lane_rows");
                    check(work->parts[md::vision_lane_part(md::vp_supply, l)].bytes[0] == int64_t(lr) * fn::hc::n_own * 4,
                          "VIS1 supplied rows match lane_rows");
                    check(stg->parts[md::vs_planes + l].bytes[0] == 2 * md::vision_plane_bytes(lr),
                          "VIS1 staging plane slots match lane_rows");
                }
            }
        }
    }

    // 7. pf_split_for + plan_chunks + pf_max_half invariants for every runtime chunk size
    {
        const int32_t sizes[] = { 512, 768, 1024, 2048, 4096, 8192 };
        const int64_t froms[] = { 0, 1, 63, 1023, 2047, 4095, 8191, 8192 };
        const int64_t lens[]  = { 1, 64, 257, 512, 1024, 1025, 1536, 1537, 2048, 2049, 4096, 4097, 8192, 17000 };
        bool plan_ok = true;
        for (const int32_t rc : sizes) {
            if (!md::valid_prompt_chunk_rows(rc)) {
                continue;
            }
            const int32_t rh = rc / 2;
            for (const bool cached : { false, true }) {
                for (const bool legacy : { false, true }) {
                    const int32_t split = rt::pf_split_for(cached, legacy, rc);
                    plan_ok = plan_ok && split >= 1 && split <= rh;
                    plan_ok = plan_ok && rt::pf_max_half(rc, split) <= rh;
                    for (const int64_t f : froms) {
                        for (const int64_t n : lens) {
                            const auto plan = rt::plan_chunks(f, f + n, rc, split);
                            int64_t pos = f;
                            for (const auto & c : plan) {
                                plan_ok = plan_ok && c.start == pos && c.rows >= 1 && c.rows <= rc;
                                plan_ok = plan_ok && c.start / rt::pf_span == (c.start + c.rows - 1) / rt::pf_span;
                                plan_ok = plan_ok && c.half[0] >= 1 && c.half[0] <= rh;
                                plan_ok = plan_ok && c.half[1] >= 0 && c.half[1] <= rh;
                                plan_ok = plan_ok && c.half[0] + c.half[1] == c.rows;
                                if (c.rows <= split) {
                                    plan_ok = plan_ok && c.half[1] == 0;
                                } else {
                                    plan_ok = plan_ok && c.half[1] > 0 && c.half[0] % 64 == 0;
                                }
                                pos += c.rows;
                            }
                            plan_ok = plan_ok && pos == f + n;
                        }
                    }
                }
            }
        }
        check(plan_ok, "pf_split_for + plan_chunks + pf_max_half respect rh = rc/2 for all sizes and modes");
    }

    std::printf("prompt-chunk-test: %d passed, %d failed\n", g_pass, g_fail);
    return g_fail == 0 ? 0 : 1;
}

// fnfl-adaptive-test: the J12 adaptive-depth controller's CPU-only unit tests (STATUS §14; no GPU, no
// model, no llama libs: the policy core is header-only pure integer logic, fn/runtime/adaptive_depth.h).
// Stream profiles calibrated from the live soak quartiles by tools/adaptive-sim/gen_test.py - re-run that
// generator to rebase the calibration; do not hand-tune the table. Coverage: (1) off == baseline exactly;
// (2) hold d3 on the real bands (census economics); (3) one probe to d4 then settle d3 on the max band;
// (4) drop d on the pathological stream; (5) cooldown respected, single-row changes only (no flapping);
// (6) cascade gate coupling hold/loosen/tighten, anchored on the config (no oscillation); (7) arming from
// the engine config through fnfl_arm_adaptive - the runtime bind's own contract (the w226 take-1 defect:
// the switches existed but nothing ever armed the controllers, so the ON arms ran inert with all-zero
// request-line histograms).

#include "fn/runtime/adaptive_depth.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string_view>

using fn::runtime::adaptive_cascade;
using fn::runtime::adaptive_depth;

static int n_pass = 0, n_fail = 0;
static void expect(bool ok, const char * what) {
    if (ok) { ++n_pass; } else { ++n_fail; printf("fnfl-adaptive-test: %s: FAIL\n", what); }
}

// deterministic xorshift64 (no rand() variance between runs)
struct rng {
    uint64_t s;
    explicit rng(uint64_t seed) : s(seed ? seed : 1) {}
    uint32_t next() {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        return uint32_t(s >> 32);
    }
    bool under(int32_t permille) { return int32_t(next() % 1000) < permille; }
};

struct profile {
    const char * name;
    int32_t q[4];     // per-mille chain continuation at position j given the chain reached j (census §6 tail)
    double wall_ms;   // band wall from the soak rows
};
static const profile k_profiles[] = {
    {"soak_low", {758, 815, 667, 640}, 14.15},  // soak acc quartile 1 (1.788)
    {"soak_prod", {896, 815, 667, 640}, 14.64},  // soak acc mean (2.113)
    {"soak_high", {996, 815, 667, 640}, 14.25},  // soak acc quartile 3 (2.349)
    {"soak_max", {1000, 1000, 1000, 450}, 14.20},  // soak acc max (2.969): runway fully used, census-pessimistic row 4
    {"stress_flat", {80, 815, 667, 640}, 14.15},  // synthetic stress below any soaked band (E[a|d=3] ~ 0.19)
};

// a closed-loop MTP chain step at depth d: accepted = the run of continuing positions, capped at d
static int32_t chain_accept(const profile & p, int32_t d, rng & r) {
    int32_t a = 0;
    for (int32_t j = 1; j <= d; ++j) {
        if (!r.under(p.q[j - 1])) {
            break;
        }
        ++a;
    }
    return a;
}

int main() {
    const int32_t config_d = 3;         // the prod launch depth (w201/w203: d3)
    const int32_t config_min_order = 3; // the prod substitute gate (R2, cutover 2026-12-03)

    // ---- 1. off is the behaviour without the switch exactly ----
    for (int cfg = 1; cfg <= 4; ++cfg) {
        adaptive_depth off;  // default-constructed: on = false
        for (int i = 0; i < 64; ++i) {
            expect(off.observe(cfg, cfg, 2, 14.15) == 0, "depth off: observe changes nothing");
            expect(off.depth_or(cfg) == cfg, "depth off: the config depth passes through");
        }
        expect(off.depth == 0 && off.changes == 0 && off.ema_acc == -1, "depth off: state untouched");
    }
    for (int cfg = 2; cfg <= 4; ++cfg) {
        adaptive_cascade off;
        for (int i = 0; i < 64; ++i) {
            expect(off.observe(cfg, i % 2 == 0, i % 4 != 0) == 0, "gate off: observe changes nothing");
            expect(off.order_or(cfg) == cfg, "gate off: the config order passes through");
        }
        expect(off.order == 0 && off.changes == 0 && off.ema_hit == -1, "gate off: state untouched");
    }

    // ---- 2/3. the real bands: hold d3 (census §6 economics: row3 reach ~0.50 beats its ~0.25 wall cost) ----
    for (const profile & p : k_profiles) {
        const std::string_view name(p.name);
        if (name != "soak_low" && name != "soak_prod" && name != "soak_high") {
            continue;
        }
        adaptive_depth c;
        c.on = true; c.window = 64; c.cooldown = 64; c.margin = 50;
        rng r(12345);
        for (int i = 0; i < 400; ++i) {
            const int32_t d_eff = c.depth_or(config_d);
            c.observe(config_d, d_eff, chain_accept(p, d_eff, r), p.wall_ms);
        }
        expect(c.changes == 0, "real band: zero policy changes (no flapping)");
        expect(c.depth_or(config_d) == 3, "real band: holds the launch depth d3");
        expect(c.d_used[3] == 400 && c.d_used[1] + c.d_used[2] + c.d_used[4] == 0, "real band: only d3 ran");
    }

    // ---- 4. soak max band: probe d4 once, remember, settle d3 (AIMD, no flapping) ----
    {
        adaptive_depth c;
        c.on = true; c.window = 64; c.cooldown = 64; c.margin = 50;
        rng r(99);
        for (int i = 0; i < 400; ++i) {
            const int32_t d_eff = c.depth_or(config_d);
            c.observe(config_d, d_eff, chain_accept(k_profiles[3], d_eff, r), k_profiles[3].wall_ms);
        }
        expect(c.changes == 2, "max band: exactly one probe up and one drop back (changes == 2)");
        expect(c.depth_or(config_d) == 3, "max band: settled back on d3 (row4 memory: its reach is under its cost)");
        expect(c.d_used[4] > 0 && c.d_used[4] <= 128, "max band: the d4 probe is short (bounded by cooldown)");
    }

    // ---- 5. pathological stream: drop d (economics: the rows stopped earning) ----
    {
        adaptive_depth c;
        c.on = true; c.window = 64; c.cooldown = 64; c.margin = 50;
        rng r(555);
        for (int i = 0; i < 400; ++i) {
            const int32_t d_eff = c.depth_or(config_d);
            c.observe(config_d, d_eff, chain_accept(k_profiles[4], d_eff, r), k_profiles[4].wall_ms);
        }
        expect(c.depth_or(config_d) < config_d, "pathological stream: policy drops the depth");
        expect(c.changes >= 1 && c.changes <= 3, "pathological stream: bounded changes (settles, no flapping)");
        expect(c.d_used[4] == 0, "pathological stream: never widens");
    }

    // ---- 5b. cooldown + single-row rule on every band ----
    for (const profile & p : k_profiles) {
        adaptive_depth c;
        c.on = true; c.window = 64; c.cooldown = 64; c.margin = 50;
        rng r(4242);
        int32_t last_step = -1000, last_d = c.depth_or(config_d);
        bool gap_ok = true, one_row_ok = true;
        for (int i = 0; i < 400; ++i) {
            const int32_t d_eff = c.depth_or(config_d);
            const int32_t changed = c.observe(config_d, d_eff, chain_accept(p, d_eff, r), p.wall_ms);
            if (changed) {
                const int32_t now = c.depth_or(config_d);
                if (i - last_step < c.cooldown) gap_ok = false;  // observe() runs once a spec step
                if (std::abs(now - last_d) != 1) one_row_ok = false;
                last_step = i;
                last_d = now;
            }
        }
        expect(gap_ok, "cooldown: no two changes closer than the cooldown");
        expect(one_row_ok, "step-change only: never jumps more than one row");
    }

    // ---- 6. cascade gate coupling (prod R2 measures: fired 0.395..0.560, hit 0.921) ----
    {
        auto run_gate = [](double fired_p, double committed_p, uint64_t seed) {
            adaptive_cascade c;
            c.on = true; c.window = 64; c.cooldown = 64;
            rng r(seed);
            for (int i = 0; i < 400; ++i) {
                const bool fired = r.under(int32_t(fired_p * 1000));
                const bool committed = fired && r.under(int32_t(committed_p * 1000));
                c.observe(3 /* config_min_order */, fired, committed);
            }
            return c;
        };
        const adaptive_cascade strong = run_gate(0.55, 0.92, 11);   // the prod R2 shape
        expect(strong.order_or(config_min_order) == 2, "gate: strong hit+fire loosens the min-order 3->2");
        expect(strong.changes == 1, "gate: config-anchored, no oscillation (one change)");
        const adaptive_cascade weak = run_gate(0.55, 0.60, 12);     // soak xdeep-ish quality
        expect(weak.order_or(config_min_order) == 4, "gate: weak hit tightens the min-order 3->4");
        expect(weak.changes == 1, "gate: tightens once, then holds (one change)");
        const adaptive_cascade middling = run_gate(0.55, 0.75, 13);
        expect(middling.order_or(config_min_order) == 3, "gate: middling quality holds the config gate");
        expect(middling.changes == 0, "gate: middling quality: zero changes");
    }

    // ---- 7. arming from the engine config (the take-1 wiring defect, w226_adaptive_pair) ----
    // the runtime arms every slot's two controllers with fnfl_arm_adaptive at its two bind points (the
    // engine's slot-init loop beside the cascade bind, and the per-step rebind beside the cascade rebind,
    // fn/runtime/runtime.cpp). These tests call that same function (the real code path: the bind sites
    // are runtime members and unit-inaccessible, so the arming itself lives in this header). bind_config
    // mirrors engine_config's adaptive fields and defaults (fn/runtime/runtime.h) verbatim; it is config
    // data, not wiring logic.
    struct bind_config { // engine_config's adaptive section (the arg.cpp defaults)
        bool     adaptive_d       = false;
        int32_t  adaptive_window   = 64; // 8..512
        int32_t  adaptive_cooldown = 64; // 4..512
        int32_t  adaptive_margin   = 50; // 0..400 per-mille
        bool     cascade_adaptive  = false;
    };

    // off config: arming is inert exactly like the pre-J12 switch and like the unarmed take-1 shape
    {
        const bind_config k; // all off: the prod launch shape (--fnfl-adaptive-d 0, --fnfl-cascade-adaptive 0)
        adaptive_depth d;
        adaptive_cascade c;
        fnfl_arm_adaptive(d, c, k.adaptive_d, k.adaptive_window, k.adaptive_cooldown, k.adaptive_margin,
                          k.cascade_adaptive);
        expect(!d.on && !c.on, "arm off: both controllers armed off from config");
        expect(d.window == 64 && d.cooldown == 64 && d.margin == 50, "arm off: the policy fields are still the config's");
        expect(c.window == 64 && c.cooldown == 64, "arm off: the gate coupling shares the config's window/cooldown");
        for (int32_t cfg = 1; cfg <= 4; ++cfg) {
            for (int32_t i = 0; i < 32; ++i) {
                expect(d.observe(cfg, cfg, 2, 14.15) == 0, "arm off: depth observe keeps its early return");
                expect(d.depth_or(cfg) == cfg, "arm off: the config depth passes through verbatim");
            }
            expect(d.depth_or(cfg) == cfg && d.seen == 0 && d.changes == 0 && d.d_used[cfg] == 0,
                   "arm off: the inert all-zero shape equals the unarmed take-1 one");
        }
        for (int32_t cfg = 2; cfg <= 4; ++cfg) {
            for (int32_t i = 0; i < 32; ++i) {
                expect(c.observe(cfg, i % 2 == 0, i % 4 != 0) == 0, "arm off: gate observe keeps its early return");
                expect(c.order_or(cfg) == cfg, "arm off: the config gate order passes through verbatim");
            }
        }
        expect(c.fires == 0 && c.changes == 0 && c.order == 0, "arm off: gate state untouched too");
    }

    // on config with non-default knobs: everything the switches carry must reach the controllers, and the
    // observations must flow (the take-1 guard: with the defect this whole block observed nothing)
    {
        bind_config k;
        k.adaptive_d = true; k.adaptive_window = 96; k.adaptive_cooldown = 32; k.adaptive_margin = 120;
        k.cascade_adaptive = true;
        adaptive_depth d;
        adaptive_cascade c;
        fnfl_arm_adaptive(d, c, k.adaptive_d, k.adaptive_window, k.adaptive_cooldown, k.adaptive_margin,
                          k.cascade_adaptive);
        expect(d.on && c.on, "arm on: both controllers armed on from config");
        expect(d.window == 96 && d.cooldown == 32 && d.margin == 120,
               "arm on: window/cooldown/margin are the config's, not the struct defaults");
        expect(c.window == 96 && c.cooldown == 32, "arm on: the gate coupling shares the config's knobs");
        rng r(777);
        const int32_t steps = 240; // > window 96: the warmup clears on a real band that holds d3 unchanged
        for (int32_t i = 0; i < steps; ++i) {
            const int32_t d_eff = d.depth_or(config_d);
            expect(d_eff >= 1 && d_eff <= 4, "arm on: the effective depth is always legal [1..4]");
            d.observe(config_d, d_eff, chain_accept(k_profiles[1], d_eff, r), k_profiles[1].wall_ms);
        }
        expect(d.seen == steps, "arm on: the observations actually reach observe() (take-1 defect guard)");
        expect(d.d_used[3] == steps && d.d_used[1] + d.d_used[2] + d.d_used[4] == 0,
               "arm on: the request-line histogram is non-zero - the soak prod band holds d3");
        expect(d.changes == 0 && d.depth_or(config_d) == 3,
               "arm on: the census economics still hold the launch depth at the wide margin");
        // the armed gate coupling rides the cascade too: the prod R2 stream loosens the config gate 3->2
        // (700 steps: ~385 fired clears the gate warmup's 3 * window 96 = 288 fired samples)
        rng g(11);
        for (int32_t i = 0; i < 700; ++i) {
            const bool fired = g.under(550);
            const bool committed = fired && g.under(920);
            c.observe(config_min_order, fired, committed);
        }
        expect(c.fires >= 3 * c.window, "arm on: the gate warmup was fed by real fired samples");
        expect(c.order_or(config_min_order) == 2, "arm on: the armed gate coupling loosens the min-order 3->2");
        expect(c.changes == 1, "arm on: loosens once, then holds (config-anchored, no oscillation)");
        // the per-step rebind's contract: changed config values follow, the lagging memory survives (only
        // the per-request counters are ever zeroed, at the telemetry line in runtime.cpp)
        k.adaptive_window = 64; k.adaptive_margin = 60;
        fnfl_arm_adaptive(d, c, k.adaptive_d, k.adaptive_window, k.adaptive_cooldown, k.adaptive_margin,
                          k.cascade_adaptive);
        expect(d.window == 64 && d.margin == 60, "rebind: the policy fields follow the changed config");
        expect(d.seen == steps && d.ema_acc > 0 && d.reach[3] > 0 && d.depth_or(config_d) == 3,
               "rebind: the lagging memory survives the rebind, the depth stays d3");
        expect(d.observe(config_d, 3, 3, 14.15) == 0 && d.seen == steps + 1,
               "rebind: the controller still observes after the rebind");
        // flipping the switches off mid-flight re-arms inertness: the depth goes back to the config verbatim
        k.adaptive_d = false; k.cascade_adaptive = false;
        fnfl_arm_adaptive(d, c, k.adaptive_d, k.adaptive_window, k.adaptive_cooldown, k.adaptive_margin,
                          k.cascade_adaptive);
        expect(!d.on && !c.on, "rebind off: flipped switches re-arm the controllers off");
        const int32_t seen_before = d.seen;
        expect(d.observe(config_d, 3, 3, 14.15) == 0 && d.seen == seen_before,
               "rebind off: observe early-returns again and touches no state");
        expect(d.depth_or(config_d) == config_d && c.order_or(config_min_order) == config_min_order,
               "rebind off: depth and gate pass the config values verbatim again");
    }

    // ---- 8. Qwen4-35B-A3B calibrated row costs (k_delta_ms_qwen4: {0, 0, 1140, 1280, 1300}) ----
    {
        // 8a. Qwen4 greedy code (wall 8.2 ms, reach[2] ~ 0.58): holds d=2 (no false drop to d=1)
        adaptive_depth d;
        adaptive_cascade unused_c;
        fnfl_arm_adaptive(d, unused_c, true, 64, 64, 50, false, adaptive_depth::k_delta_ms_qwen4);
        const profile q4_code{"q4_code", {850, 680, 480, 320}, 8.2};
        rng r(101);
        for (int i = 0; i < 400; ++i) {
            const int32_t de = d.depth_or(2);
            d.observe(2, de, chain_accept(q4_code, de, r), q4_code.wall_ms);
        }
        expect(d.depth_or(2) == 2 && d.changes == 0, "qwen4 code: holds d2 with zero flapping");
    }
    {
        // 8b. Qwen4 ultra-predictable math/boilerplate (full d2 runway, strong row 3): widens d2 -> d3
        adaptive_depth d;
        adaptive_cascade unused_c;
        fnfl_arm_adaptive(d, unused_c, true, 32, 64, 50, false, adaptive_depth::k_delta_ms_qwen4);
        const profile q4_math{"q4_math", {1000, 1000, 820, 350}, 9.45};
        rng r(202);
        for (int i = 0; i < 300; ++i) {
            const int32_t de = d.depth_or(2);
            const double w = de == 2 ? 8.17 : 9.45;
            d.observe(2, de, chain_accept(q4_math, de, r), w);
        }
        expect(d.depth_or(2) == 3 && d.changes == 1, "qwen4 high-accept: widens d2 -> d3 and settles");
    }
    {
        // 8c. Qwen4 high-temp creative prose (reach[2] ~ 0.21 < cost(2) ~ 0.31): drops d2 -> d1
        adaptive_depth d;
        adaptive_cascade unused_c;
        fnfl_arm_adaptive(d, unused_c, true, 32, 32, 50, false, adaptive_depth::k_delta_ms_qwen4);
        const profile q4_prose{"q4_prose", {520, 400, 280, 180}, 8.2};
        rng r(303);
        for (int i = 0; i < 300; ++i) {
            const int32_t de = d.depth_or(2);
            d.observe(2, de, chain_accept(q4_prose, de, r), q4_prose.wall_ms);
        }
        expect(d.depth_or(2) == 1 && d.changes == 1, "qwen4 low-accept prose: drops d2 -> d1 and settles");
    }

    // ---- 9. Expert-cache proportional row cost (k_cached_row_frac_pm = 650) ----
    {
        // 9a. Slow expert-cache low-accept stream (80 ms/step, reach[2] ~ 0.30): fixed V100 delta_ms alone
        // would underprice row 2 (~3% of wall), while proportional cost drops d2 -> d1 cleanly
        adaptive_depth d_fixed, d_cached;
        adaptive_cascade unused_c;
        fnfl_arm_adaptive(d_fixed, unused_c, true, 32, 32, 50, false, adaptive_depth::k_delta_ms_qwen4, 4, 0);
        fnfl_arm_adaptive(d_cached, unused_c, true, 32, 32, 50, false, adaptive_depth::k_delta_ms_qwen4, 4,
                          adaptive_depth::k_cached_row_frac_pm);
        const profile cached_low{"cached_low", {600, 500, 350, 200}, 80.0};
        rng r1(404), r2(404);
        for (int i = 0; i < 300; ++i) {
            const int32_t de1 = d_fixed.depth_or(2);
            d_fixed.observe(2, de1, chain_accept(cached_low, de1, r1), cached_low.wall_ms);
            const int32_t de2 = d_cached.depth_or(2);
            d_cached.observe(2, de2, chain_accept(cached_low, de2, r2), cached_low.wall_ms);
        }
        expect(d_fixed.depth_or(2) == 2, "cached low-accept control: fixed V100 cost stays at d2 on 80ms steps");
        expect(d_cached.depth_or(2) == 1 && d_cached.changes == 1,
               "cached low-accept: proportional cost drops d2 -> d1 and settles");
    }
    {
        // 9b. Slow expert-cache strong-accept stream (80 ms/step, reach[2] ~ 0.72): holds d2 with zero flapping
        adaptive_depth d;
        adaptive_cascade unused_c;
        fnfl_arm_adaptive(d, unused_c, true, 64, 64, 50, false, adaptive_depth::k_delta_ms_qwen4, 4,
                          adaptive_depth::k_cached_row_frac_pm);
        const profile cached_good{"cached_good", {860, 840, 500, 300}, 80.0};
        rng r(505);
        for (int i = 0; i < 400; ++i) {
            const int32_t de = d.depth_or(2);
            d.observe(2, de, chain_accept(cached_good, de, r), cached_good.wall_ms);
        }
        expect(d.depth_or(2) == 2 && d.changes == 0, "cached good-accept: holds d2 with zero flapping");
    }
    {
        // 9c. Slow expert-cache ultra-predictable stream (full d2 runway, strong row 3): widens d2 -> d3
        adaptive_depth d;
        adaptive_cascade unused_c;
        fnfl_arm_adaptive(d, unused_c, true, 32, 64, 50, false, adaptive_depth::k_delta_ms_qwen4, 4,
                          adaptive_depth::k_cached_row_frac_pm);
        const profile cached_hi{"cached_hi", {1000, 1000, 850, 350}, 80.0};
        rng r(606);
        for (int i = 0; i < 300; ++i) {
            const int32_t de = d.depth_or(2);
            d.observe(2, de, chain_accept(cached_hi, de, r), de == 2 ? 75.0 : 90.0);
        }
        expect(d.depth_or(2) == 3 && d.changes == 1, "cached ultra-predictable: widens d2 -> d3 and settles");
    }

    // ---- 10. Stream C: rows up to 12, the old caps unchanged ----
    {
        expect(adaptive_depth::k_max_d == 12, "k_max_d: 12 rows");
        adaptive_depth d;
        adaptive_cascade unused_c;
        fnfl_arm_adaptive(d, unused_c, true, 64, 64, 50, false, adaptive_depth::k_delta_ms_dflash2, 7);
        expect(d.max_d == 7 && d.delta_ms[7] == 1050 && d.delta_ms[12] == 1050, "arm max_d 7: the DFlash2 table, cap 7");
        rng r(31);
        const profile hi{"hi", {1000, 1000, 1000, 1000}, 15.0};
        bool capped = true;
        for (int i = 0; i < 600; ++i) {
            const int32_t de = d.depth_or(5);
            capped = capped && de <= 7;
            d.observe(5, 12, chain_accept(hi, std::min(de, 4), r), 15.0); // d 12 asked: clamped to the cap
        }
        expect(capped && d.d_used[8] == 0 && d.d_used[12] == 0 && d.d_used[7] == 600, "max_d 7: d clamped to 7, rows 8..12 unused");
        adaptive_depth e;
        fnfl_arm_adaptive(e, unused_c, true, 64, 64, 50, false, nullptr, 99);
        expect(e.max_d == 12, "arm: max_d clamps to the new 12-row cap");
    }

    // ---- 11. Stream C: context-aware depth (observe_ctx) widens as the KV scan dominates the verify wall ----
    {
        // a KV-bound verify: W(d, L) = 5.9 + 1.2 d + 0.20 (L / 1024) ms (2K: ~0.4 ms of KV scan; 128K: ~25.6 ms),
        // a chain continuing 85% at row 1 and 75% after: the throughput optimum (1 + sum reach) / W is d = 3 at 2K and
        // d = 7..8 (flat) at 128K
        const double F = 5.9, R = 1.2, B = 0.20;
        const auto wall = [&](int32_t d, int64_t ctx, rng & jr) {
            const double jit = 1.0 + (double(int32_t(jr.next() % 41)) - 20.0) / 1000.0; // +-2%
            return (F + R * d + B * double(ctx) / 1024.0) * jit;
        };
        const auto chain = [](int32_t d, rng & rr) {
            int32_t a = 0;
            for (int32_t j = 1; j <= d; ++j) {
                if (!rr.under(j == 1 ? 850 : 750)) {
                    break;
                }
                ++a;
            }
            return a;
        };
        const auto tput = [&](int32_t d, int64_t ctx) {
            double reach = 1, t = 1;
            for (int32_t j = 1; j <= d; ++j) {
                reach *= j == 1 ? 0.85 : 0.75;
                t += reach;
            }
            return t / (F + R * d + B * double(ctx) / 1024.0);
        };
        const auto best_tput = [&](int64_t ctx) {
            double b = 0;
            for (int32_t d = 1; d <= 12; ++d) {
                b = std::max(b, tput(d, ctx));
            }
            return b;
        };
        adaptive_depth c;
        adaptive_cascade unused_c;
        fnfl_arm_adaptive(c, unused_c, true, 64, 64, 50, false, adaptive_depth::k_delta_ms_qwen4, 12);
        adaptive_depth plain; // the static path on the same stream (its runway gate never opens at 75%)
        fnfl_arm_adaptive(plain, unused_c, true, 64, 64, 50, false, adaptive_depth::k_delta_ms_qwen4, 12);
        rng r(2026), jr(7), r2(2026), jr2(7);
        const int32_t launch_d = 3;
        int32_t d_short = 0, d_long = 0, d_plain_long = 0;
        int64_t changes_short = 0;
        // phase 1: 2K context
        for (int i = 0; i < 1500; ++i) {
            const int64_t ctx = 2048;
            const int32_t de = c.depth_or(launch_d);
            c.observe_ctx(launch_d, de, chain(de, r), wall(de, ctx, jr), ctx);
            const int32_t dp = plain.depth_or(launch_d);
            plain.observe(launch_d, dp, chain(dp, r2), wall(dp, ctx, jr2));
        }
        d_short = c.depth_or(launch_d);
        changes_short = c.changes;
        // phase 2: the conversation grows to 128K, then decodes there
        for (int i = 0; i < 5000; ++i) {
            const int64_t ctx = i < 3000 ? 2048 + int64_t(i) * (131072 - 2048) / 3000 : 131072;
            const int32_t de = c.depth_or(launch_d);
            c.observe_ctx(launch_d, de, chain(de, r), wall(de, ctx, jr), ctx);
            const int32_t dp = plain.depth_or(launch_d);
            plain.observe(launch_d, dp, chain(dp, r2), wall(dp, ctx, jr2));
        }
        d_long = c.depth_or(launch_d);
        d_plain_long = plain.depth_or(launch_d);
        const double eff_short = tput(d_short, 2048) / best_tput(2048);
        const double eff_long = tput(d_long, 131072) / best_tput(131072);
        const double eff_plain = tput(d_plain_long, 131072) / best_tput(131072);
        printf("fnfl-adaptive-test: ctx-aware depth: 2K -> d%d (%.1f%% of the best d's throughput, %lld changes); "
               "128K -> d%d (%.1f%%); the static path at 128K stays d%d (%.1f%%); fit: a %.2f ms, r %.2f ms a row, "
               "b %.3f ms a 1K tokens (true 5.90 / 1.20 / 0.200); delta_online(%d) %.2f ms, wall_now %.2f ms\n",
               d_short, 100.0 * eff_short, (long long)changes_short, d_long, 100.0 * eff_long, d_plain_long,
               100.0 * eff_plain, c.fit_a, c.fit_r, c.fit_b, d_long, double(c.delta_online(d_long)) / 1000.0,
               double(c.wall_now()) / 1000.0);
        expect(d_short >= 2 && d_short <= 4, "ctx 2K: a short depth (the optimum is d3)");
        expect(d_long >= 6, "ctx 128K: the depth widens to >= 6 as the KV scan dominates");
        expect(d_long > d_short, "ctx 2K -> 128K: wider at long context");
        expect(eff_short >= 0.97 && eff_long >= 0.97, "ctx-aware: within 3% of the best depth's throughput, both ends");
        expect(d_plain_long <= launch_d, "the static path (observe) never widens on this stream");
        expect(c.fit_b > 0.15 && c.fit_b < 0.25, "the fit recovers the KV slope (0.20 ms a 1K tokens)");
        bool one_row = true;
        int32_t last = c.depth_or(launch_d);
        // phase 3: a new short conversation on the same slot: back to 2K narrows again (memory reset as runtime does)
        c.reset_memory();
        expect(c.ctx_now == 0 && c.fit_n == 0 && c.fit_a == 0.0 && c.fit_r == 0.0 && c.fit_b == 0.0 &&
                   c.ema_wall_d[d_long] == -1 && c.ema_ctx_d[d_long] == -1,
               "reset_memory: clears context-aware fit and per-depth wall/ctx EMAs");
        for (int i = 0; i < 1500; ++i) {
            const int64_t ctx = 2048;
            const int32_t de = c.depth_or(launch_d);
            const int32_t ch = c.observe_ctx(launch_d, de, chain(de, r), wall(de, ctx, jr), ctx);
            if (ch) {
                one_row = one_row && std::abs(c.depth_or(launch_d) - last) == 1;
            }
            last = c.depth_or(launch_d);
        }
        expect(c.depth_or(launch_d) <= 4, "ctx back to 2K: the depth narrows again");
        expect(one_row, "ctx-aware: single-row changes only");
        // off: observe_ctx is inert exactly like observe
        adaptive_depth off;
        expect(off.observe_ctx(3, 3, 2, 30.0, 131072) == 0 && off.seen == 0 && off.ema_wall_d[3] == -1 &&
               off.depth_or(3) == 3, "ctx off: inert");
    }

    printf("fnfl-adaptive-test: %d pass, %d fail\n", n_pass, n_fail);
    return n_fail == 0 ? 0 : 1;
}

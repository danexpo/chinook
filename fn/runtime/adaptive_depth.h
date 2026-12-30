#pragma once

// J12 (adaptive depth, STATUS <internal-notes> §14): the lagging-indicator controller for the
// speculative depth (the --fnfl-spec-d knob) plus the phase-B lite coupling to the substitution gate
// order (--fnfl-cascade-min-order). Whole host-side, pure integer arithmetic (per-mille fixed point, no
// floats in the rule): no device allocation, trivially inspectable compares. The shape is the operator's
// TCP-window framing (§14): a depth row widens only when its expected marginal earning clearly beats its
// wall cost, narrows when it clearly does not, cooldown between changes (AIMD), bounds [1..4].
//
// Economics (no magic thresholds; STATUS §6 census + §10, rows priced by w201):
//   mean row price C = 1.794 ms;  marginal d2->d3 = +1.13 ms;  d3->d4 = +2.46 ms (STATUS §6)
//   A speculative step earns T = 1 + a tokens on a measured wall W (ms). Row j pays delta ms and earns
//   the chance the chain reaches its position, reach[j] = the slot's EMA of (accepted >= j) (the
//   per-position success histogram on the TIME axis; the census §6 marginals row2 ~0.75, row3 ~0.50,
//   row4 ~0.32 are its steady-state readings). (T + r)/(W + delta) > T/W  <=>  r > T*delta/W: the row
//   pays iff its reach beats the wall it spends at the slot's own current token rate:
//     cost(j) = k_delta_ms[j] * (1000 + ema_acc) / ema_wall_ms   [per-mille tokens a step]
//   Down d->d-1 when reach[d] + margin < cost(d) (the last paid row stopped earning its cost).
//   Up d->d+1 needs three integer compares: reach[d] >= 950 (the chain ran the whole runway - the only
//   observable signal that an extension could pay: positions beyond d are not measured unless paid for),
//   reach[d] > cost(d+1) + margin, and reach[d+1] > cost(d+1) + margin when that row was ever observed
//   (the persisted memory turns a failed wider probe into a settled decision: probe once, remember).
//   Sanity at the prod shape (acc 2.113, wall 14.15 ms): row3 break-even ~0.25 (census reach 0.50: hold
//   d3, matching w201's d3 optimum), row4 ~0.55-0.68 (census reach 0.32 and reach3 0.50 < 0.95: never
//   raise, matching w203's dead 4th row), row2 ~0.40 vs reach ~0.75.
//
// Off is the behaviour without the switch exactly (--fnfl-adaptive-d 0, --fnfl-cascade-adaptive 0):
// observe() returns 0 without touching state, depth_or / order_or return the config values.
//
// Stream C (context-aware depth, opt-in through observe_ctx; observe() is unchanged): rows up to 12 (k_max_d; the
// tables repeat their last measured row past it, and max_d 4 / 7 behave exactly as before). At long context the
// verify pass is KV-bound: its wall W(d, L) ~ a + r d + b L grows with the context L while a row's marginal cost r
// stays flat, so the break-even reach of a row, delta * T / W, falls as L grows and wider depths start to pay (the
// KV scan is amortised over more drafted tokens). observe_ctx prices rows from the slot's own walls instead of the
// static table:
//   - a least-squares fit of W = a + r d + b L over the recent steps (exponentially weighted, a weak ridge prior on
//     r toward the table's mean row and on b toward 0, so a constant depth or context stays identifiable);
//   - per depth j, EMAs of the wall and of the context it ran at (ema_wall_d, ema_ctx_d); the online marginal row
//     cost is the KV-amortised difference of adjacent depths, the context term removed with the fitted b:
//       delta_online(j) = max(floor_delta, (ema_wall_d[j] - ema_wall_d[j-1]) - b (ema_ctx_d[j] - ema_ctx_d[j-1]))
//     (the fitted r, or the table, for a row not measured on both sides);
//   - the wall the row is weighed against is the current depth's, projected to the current context:
//       W_now = ema_wall_d[d] + b (L - ema_ctx_d[d]);
//   - the up-rule's reach for an unmeasured row d+1 is the chain's geometric continuation reach[d]^2 / reach[d-1]
//     (the runway gate is the static path's; here the measured continuation ratio stands in for it); a row that
//     was probed and failed keeps its measured reach as memory, which drifts toward that continuation over ~8 time
//     constants, so the row is re-tried when its (lower, at a longer context) cost makes it pay.
// The rule's compares stay integer per-mille; only the fit is floating point.

#include <algorithm>
#include <cstdint>
#include <utility>

namespace fn::runtime {

// one slot's speculative-depth policy: observes closed speculative steps only (lagging indicators)
struct adaptive_depth {
    // milli-ms row prices (depth j-1 -> j), w201 (STATUS §6/§10): k_delta_ms[j] is the wall cost of
    // paying for row j. Row 2's exact marginal was never measured; C = 1794 mean row price is the
    // documented stand-in. Row 1 is the baseline draft round every speculative step pays: 0.
    static constexpr int32_t k_max_d = 12;
    static constexpr int64_t k_delta_ms[13]      = {0, 0, 1794, 1130, 2460, 2460, 2460, 2460,
                                                    2460, 2460, 2460, 2460, 2460};
    // Measured 40-layer Qwen4-35B-A3B UD-Q8_K_XL marginal row costs on 2x V100 PCIe peer_opt:
    // d=1: 7.03 ms, d=2: 8.17 ms (+1.14 ms), d=3: 9.45 ms (+1.28 ms), d=4: 10.75 ms (+1.30 ms).
    // rows 8..12 (all tables) repeat the last measured row: never measured past d = 7
    static constexpr int64_t k_delta_ms_qwen4[13] = {0, 0, 1140, 1280, 1300, 1300, 1300, 1300,
                                                     1300, 1300, 1300, 1300, 1300};
    // Measured Qwen4-35B-A3B UD-Q8_K_XL DFlash2 marginal row costs on 2x V100 PCIe (parallel B=8 draft):
    // d=1: 9.39 ms, d=2: 10.27 ms (+0.89), d=3: 11.03 ms (+0.76), d=4: 12.21 ms (+1.18),
    // d=5: 13.40 ms (+1.19), d=6: 14.62 ms (+1.22), d=7: 15.67 ms (+1.05).
    static constexpr int64_t k_delta_ms_dflash2[13] = {0, 0, 890, 760, 1180, 1190, 1220, 1050,
                                                       1050, 1050, 1050, 1050, 1050};
    // Measured Qwen4-35B-A3B NVFP4 DFlash2 marginal verify row costs on 2x V100 PCIe:
    // d=1: 6.143 ms, d=2: +0.776, d=3: +0.542, d=4: +0.897, d=5: +0.923, d=6: +0.952, d=7: +0.703.
    static constexpr int64_t k_delta_ms_dflash2_nvfp4[13] = {0, 0, 776, 542, 897, 923, 952, 703,
                                                             703, 703, 703, 703, 703};
    // Expert-cache proportional row cost (per-mille of step wall that scales with verify batch size B = j + 1):
    // when expert cache misses dominate step wall time, each extra verify row adds ~(row_frac_pm / (1000 * (j + 1)))
    // of step wall rather than a fixed resident HBM latency. 0 disables (resident GPUs stay bit-identical).
    static constexpr int64_t k_cached_row_frac_pm = 650;
    int64_t delta_ms[13] = {0, 0, 1794, 1130, 2460, 2460, 2460, 2460, 2460, 2460, 2460, 2460, 2460};
    int64_t row_frac_pm = 0;
    int32_t max_d = 4; // MTP <= 4; DFlash2 <= 7; the context-aware path <= 12
    static constexpr int64_t k_full_runway = 950; // per-mille: the chain ran the whole paid runway

    // the config from engine_config (--fnfl-adaptive-*)
    bool     on       = false;
    int32_t  window   = 64;   // the EMA time constant, spec steps (--fnfl-adaptive-window, 8..512)
    int32_t  cooldown = 64;   // spec steps between allowed changes (--fnfl-adaptive-cooldown, 4..512)
    int32_t  margin   = 100;  // the EV hysteresis band, per-mille (--fnfl-adaptive-margin, 0..400)

    int32_t  depth      = 0;  // the depth for the next step (0: no observation yet: the config's)
    int64_t  ema_acc    = -1; // per-mille accepted drafts a spec step (-1: no sample: the first seeds it)
    int64_t  ema_wall_ms = -1; // the spec step's wall, per-mille ms (the same seed rule)
    int64_t  reach[13]  = {0, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1}; // per-mille EMA of (accepted >= j), j 1..12 (-1: never measured)
    int32_t  cool_left  = 0;  // observed spec steps until the next allowed change
    int32_t  seen       = 0;  // observations so far (the warmup: no change before one time constant - the
                              // first sample seeds the EMA, so an early change would chase one step's luck)
    int64_t  changes    = 0;  // policy changes this controller made
    int64_t  d_used[13] = {}; // spec steps seen per depth in use, 1..12 (the request line's histogram)

    // ---- the context-aware path (observe_ctx only; observe() never reads or writes these) ----
    int64_t  floor_delta = 100; // milli-ms: the least a row is priced at (a measured difference under it is noise)
    int64_t  ema_wall_d[13] = {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1}; // per depth: wall, milli-ms
    int64_t  ema_ctx_d[13]  = {-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1}; // per depth: context, tokens
    int64_t  ctx_now  = 0;    // the context of the latest observation, tokens
    // the weighted normal equations of W[ms] = a + r d + b (L / 1024): sxx (3 x 3, symmetric), sxy, the weight sum
    double   fit_xx[3][3] = {{0, 0, 0}, {0, 0, 0}, {0, 0, 0}};
    double   fit_xy[3] = {0, 0, 0};
    double   fit_n = 0;
    double   fit_a = 0, fit_r = 0, fit_b = 0; // the fit: ms, ms a row, ms a 1024 tokens of context

    // clear lagging EMAs/depth on a brand-new conversation (keeps config knobs + delta_ms intact)
    void reset_memory() {
        depth       = 0;
        ema_acc     = -1;
        ema_wall_ms = -1;
        for (int32_t j = 1; j <= k_max_d; ++j) {
            reach[j]      = -1;
            ema_wall_d[j] = -1;
            ema_ctx_d[j]  = -1;
        }
        cool_left = 0;
        seen      = 0;
        ctx_now   = 0;
        for (int i = 0; i < 3; ++i) {
            fit_xy[i] = 0.0;
            for (int j = 0; j < 3; ++j) {
                fit_xx[i][j] = 0.0;
            }
        }
        fit_n = 0.0;
        fit_a = 0.0;
        fit_r = 0.0;
        fit_b = 0.0;
    }

    // the depth the next spec step runs with; off or unstarted: the config's, exactly
    int32_t depth_or(int32_t config_d) const {
        return on && depth > 0 ? std::min(std::max(depth, 1), max_d) : config_d;
    }

    // the wall cost of row j in per-mille tokens a step, priced from the slot's own measured economics
    int64_t row_cost(int32_t j) const {
        const int64_t wall  = ema_wall_ms > 999 ? ema_wall_ms : 1000;
        const int64_t total = 1000 + (ema_acc > 0 ? ema_acc : 0);
        const int64_t fixed = delta_ms[j] * total / wall;
        if (row_frac_pm <= 0 || j <= 1) {
            return fixed;
        }
        const int64_t prop = row_frac_pm * total / (1000 * int64_t(j + 1));
        return std::max(fixed, prop);
    }

    // observe one closed speculative step: the d rows it proposed, the a it accepted, its wall ms.
    // Positions beyond d are not measured (a row not paid for is not sampled): their EMA keeps its
    // value, the memory the up-rule consults. Returns 1 when the policy changed (telemetry counts it);
    // one step-change per observation.
    // Integer EMA step that always moves by at least 1 toward target when cur != target,
    // avoiding the (window - 1) truncation deadband (e.g. reach stalling at 937 < 950 for window = 64).
    static int64_t ema_step(int64_t cur, int64_t target, int32_t win) {
        if (cur < 0) {
            return target;
        }
        const int64_t diff = target - cur;
        if (diff == 0) {
            return cur;
        }
        const int32_t w     = std::max(win, 1);
        int64_t       delta = diff / w;
        if (delta == 0) {
            delta = diff > 0 ? 1 : -1;
        }
        return cur + delta;
    }

    int32_t observe(int32_t config_d, int32_t d, int32_t a, double wall_ms) {
        if (!on) {
            return 0;
        }
        (void)config_d; // kept in the signature: the value the engine ran the first step with (telemetry shape)
        const int32_t cap = std::min(std::max(max_d, 1), k_max_d);
        const int32_t dj = std::min(std::max(d, 1), cap);
        ++d_used[dj];
        ++seen;
        const int64_t x_acc = int64_t(std::min(std::max(a, 0), cap)) * 1000;
        ema_acc     = ema_step(ema_acc, x_acc, window);
        const int64_t x_wall = wall_ms < 1.0 ? 1000 : int64_t(wall_ms * 1000.0);
        ema_wall_ms = ema_step(ema_wall_ms, x_wall, window);
        for (int32_t j = 1; j <= dj; ++j) {
            const int64_t r = a >= j ? 1000 : 0;
            reach[j] = ema_step(reach[j], r, window);
        }
        if (depth <= 0) {
            depth = dj; // the first observation adopts the depth the engine just ran (the config's)
            return 0;
        }
        if (cool_left > 0) {
            --cool_left;
            return 0;
        }
        if (seen < window) {
            return 0; // warmup: one full time constant of observations before any change (slow start)
        }
        int32_t nd = depth;
        // down first (protect the wall): the last paid row no longer earns its cost
        if (nd > 1 && reach[nd] + margin < row_cost(nd)) {
            --nd;
        } else if (nd < cap && reach[nd] >= k_full_runway &&  // the whole runway ran every recent step
                   reach[nd] > row_cost(nd + 1) + margin &&  // and the next row could earn its cost
                   (reach[nd + 1] < 0 || reach[nd + 1] > row_cost(nd + 1) + margin)) {  // probe once, remember
            ++nd;
        }
        if (nd == depth) {
            return 0;
        }
        depth   = nd;
        ++changes;
        cool_left = cooldown;
        return 1;
    }

    // ---- the context-aware path ----

    // the fit's time constant, steps (eight of the policy's: the economics move slower than the acceptance)
    int32_t fit_window() const { return 8 * std::max(window, 1); }

    // re-solve W = a + r d + b L from the weighted normal equations plus the ridge prior (r toward the table's mean
    // row over 2..cap, b toward 0): Gaussian elimination with partial pivoting on the 3 x 3 system
    void fit_solve(int32_t cap) {
        int64_t r0 = 0;
        int32_t n0 = 0;
        for (int32_t j = 2; j <= cap; ++j) {
            r0 += delta_ms[j];
            ++n0;
        }
        const double prior_r = n0 > 0 ? double(r0) / double(n0) / 1000.0 : 1.0;
        const double mu_r = 1.0, mu_b = 1e-2, mu_a = 1e-6;
        double m[3][4];
        for (int32_t i = 0; i < 3; ++i) {
            for (int32_t j = 0; j < 3; ++j) {
                m[i][j] = fit_xx[i][j];
            }
            m[i][3] = fit_xy[i];
        }
        m[0][0] += mu_a;
        m[1][1] += mu_r;
        m[1][3] += mu_r * prior_r;
        m[2][2] += mu_b;
        for (int32_t c = 0; c < 3; ++c) {
            int32_t p = c;
            for (int32_t i = c + 1; i < 3; ++i) {
                if ((m[i][c] < 0 ? -m[i][c] : m[i][c]) > (m[p][c] < 0 ? -m[p][c] : m[p][c])) {
                    p = i;
                }
            }
            if ((m[p][c] < 0 ? -m[p][c] : m[p][c]) < 1e-12) {
                return; // singular: keep the last fit
            }
            for (int32_t j = 0; j < 4; ++j) {
                std::swap(m[c][j], m[p][j]);
            }
            for (int32_t i = 0; i < 3; ++i) {
                if (i != c) {
                    const double f = m[i][c] / m[c][c];
                    for (int32_t j = c; j < 4; ++j) {
                        m[i][j] -= f * m[c][j];
                    }
                }
            }
        }
        fit_a = m[0][3] / m[0][0];
        fit_r = m[1][3] / m[1][1];
        fit_b = m[2][3] / m[2][2];
    }

    // the fitted context slope in milli-ms a token (0 until the fit has a time constant of samples; never negative)
    int64_t kv_slope_milli_per_ktok() const {
        return fit_n >= double(window) && fit_b > 0 ? int64_t(fit_b * 1000.0) : 0;
    }

    // the online, KV-amortised marginal cost of row j (milli-ms)
    int64_t delta_online(int32_t j) const {
        if (j <= 1) {
            return 0;
        }
        const int64_t slope = kv_slope_milli_per_ktok();
        if (ema_wall_d[j] >= 0 && ema_wall_d[j - 1] >= 0) {
            const int64_t dw = ema_wall_d[j] - ema_wall_d[j - 1];
            const int64_t dc = (ema_ctx_d[j] - ema_ctx_d[j - 1]) * slope / 1024;
            return std::max(floor_delta, dw - dc);
        }
        if (fit_n >= double(window)) {
            return std::max(floor_delta, int64_t(fit_r * 1000.0));
        }
        return std::max(floor_delta, delta_ms[std::min(j, k_max_d)]);
    }

    // the current depth's wall projected to the current context (milli-ms, at least 1 ms)
    int64_t wall_now() const {
        const int32_t d = std::min(std::max(depth, 1), k_max_d);
        int64_t w = ema_wall_ms;
        if (ema_wall_d[d] >= 0) {
            w = ema_wall_d[d] + (ctx_now - ema_ctx_d[d]) * kv_slope_milli_per_ktok() / 1024;
        }
        return w > 999 ? w : 1000;
    }

    // row j's cost in per-mille tokens a step at the current context (row_cost with the online prices)
    int64_t row_cost_ctx(int32_t j) const {
        return delta_online(j) * (1000 + (ema_acc > 0 ? ema_acc : 0)) / wall_now();
    }

    // the chain's geometric continuation of the two rows before j: reach[j-1]^2 / reach[j-2]
    int64_t reach_geo(int32_t j) const {
        const int64_t r1 = reach[j - 1];
        const int64_t base = j <= 2 ? 1000 : reach[j - 2]; // reach[0]: every step reaches its first position
        return r1 > 0 && base > 0 ? std::min<int64_t>(r1 * r1 / base, r1) : 0;
    }

    // the reach of row j: measured (or remembered), else the geometric continuation
    int64_t reach_est(int32_t j) const { return reach[j] >= 0 ? reach[j] : reach_geo(j); }

    // observe one closed speculative step with the context it verified at (ctx_len tokens): observe()'s EMAs and
    // gates, the wall fit and the per-depth walls, then the rule priced at the current context. Returns 1 when the
    // policy changed. Opt-in: a caller uses this or observe() for a slot, not both
    int32_t observe_ctx(int32_t config_d, int32_t d, int32_t a, double wall_ms, int64_t ctx_len) {
        if (!on) {
            return 0;
        }
        (void)config_d;
        const int32_t cap = std::min(std::max(max_d, 1), k_max_d);
        const int32_t dj = std::min(std::max(d, 1), cap);
        ++d_used[dj];
        ++seen;
        const int64_t x_acc = int64_t(std::min(std::max(a, 0), cap)) * 1000;
        ema_acc     = ema_step(ema_acc, x_acc, window);
        const int64_t x_wall = wall_ms < 1.0 ? 1000 : int64_t(wall_ms * 1000.0);
        ema_wall_ms = ema_step(ema_wall_ms, x_wall, window);
        for (int32_t j = 1; j <= dj; ++j) {
            const int64_t r = a >= j ? 1000 : 0;
            reach[j] = ema_step(reach[j], r, window);
        }
        // a remembered row not paid for drifts toward the chain's geometric continuation over ~8 time constants (a
        // step of 1 / window every 8th observation): a failed probe is a settled decision for a while, not forever -
        // at a longer context its cost falls, and a dip of the EMA must not pin the depth below the optimum
        if (seen % 8 == 0) {
            for (int32_t j = dj + 1; j <= cap; ++j) {
                if (reach[j] >= 0) {
                    reach[j] = ema_step(reach[j], reach_geo(j), window);
                }
            }
        }
        ctx_now = std::max<int64_t>(ctx_len, 0);
        // the per-depth walls track the context faster than the policy EMAs (a quarter time constant): a depth's
        // wall and context must move together for their difference to be the row's cost
        const int32_t w4 = std::max(window / 4, 1);
        ema_wall_d[dj] = ema_step(ema_wall_d[dj], x_wall, w4);
        ema_ctx_d[dj]  = ema_step(ema_ctx_d[dj], ctx_now, w4);
        const double keep = 1.0 - 1.0 / double(fit_window());
        const double x[3] = {1.0, double(dj), double(ctx_now) / 1024.0};
        const double y = double(x_wall) / 1000.0;
        for (int32_t i = 0; i < 3; ++i) {
            for (int32_t j = 0; j < 3; ++j) {
                fit_xx[i][j] = fit_xx[i][j] * keep + x[i] * x[j];
            }
            fit_xy[i] = fit_xy[i] * keep + x[i] * y;
        }
        fit_n = fit_n * keep + 1.0;
        fit_solve(cap);
        if (depth <= 0) {
            depth = dj;
            return 0;
        }
        if (cool_left > 0) {
            --cool_left;
            return 0;
        }
        if (seen < window) {
            return 0;
        }
        int32_t nd = depth;
        if (nd > 1 && reach[nd] + margin < row_cost_ctx(nd)) {
            --nd;
        } else if (nd < cap && reach_est(nd + 1) > row_cost_ctx(nd + 1) + margin) {
            ++nd;
        }
        if (nd == depth) {
            return 0;
        }
        depth   = nd;
        ++changes;
        cool_left = cooldown;
        return 1;
    }
};

// one slot's substitution gate coupling (phase-B lite, --fnfl-cascade-adaptive): the EMA of the hit
// quality (committed hits / substituted steps, the counters step_leave already keeps) and of the fired
// rate (substituted steps / spec steps). Coarse bands by the anti-overfit law: a strong hit AND a
// strong fired rate loosen the gate min-order one notch toward 2; a weak hit tightens it one notch
// toward 4; else hold the config. Integer compares, cooldown shared with the change rule.
struct adaptive_cascade {
    static constexpr int64_t k_strong_hit  = 850; // per-mille committed (prod R2 measure: 0.921)
    static constexpr int64_t k_strong_fire = 400; // fired fraction a step (prod measures: 0.395 .. 0.560)
    static constexpr int64_t k_weak_hit    = 650;

    bool     on       = false;
    int32_t  window   = 64;   // the same window/cooldown knobs as the depth controller
    int32_t  cooldown = 64;

    int64_t  ema_hit  = -1;   // committed / fired (sampled on fired steps only)
    int64_t  ema_fire = -1;   // fired / spec step
    int32_t  order    = 0;    // the effective min-order (0: the config's)
    int32_t  cool_left = 0;
    int32_t  fires     = 0;   // fired steps observed (the hit-quality EMA is sampled only on them, so the
                              // warmup counts fires, not steps: 3 time constants of hit samples before a change)
    int64_t  changes  = 0;    // gate changes this controller made (counted as policy changes)

    int32_t order_or(int32_t config_min_order) const {
        if (!on || order <= 0) {
            return config_min_order;
        }
        return std::min(std::max(order, 2), 4);
    }

    // observe one closed spec step: did a substitution fire, did the candidate commit (its definition is
    // step_leave's casc_sub_hit rule). Returns 1 when the effective gate order changed.
    int32_t observe(int32_t config_min_order, bool fired, bool committed) {
        if (!on) {
            return 0;
        }
        const int64_t xf = fired ? 1000 : 0;
        ema_fire = adaptive_depth::ema_step(ema_fire, xf, window);
        if (fired) {
            ++fires;
            const int64_t xh = committed ? 1000 : 0;
            ema_hit = adaptive_depth::ema_step(ema_hit, xh, window);
        }
        if (order <= 0) {
            order = config_min_order; // the first observation adopts the config's gate
            return 0;
        }
        if (cool_left > 0) {
            --cool_left;
            return 0;
        }
        if (fires < 3 * window) {
            return 0; // warmup: three time constants of hit samples before any gate change (the hit EMA
                      // is sampled on fired steps only; sparse firing needs more of them)
        }
        int32_t want = config_min_order;
        if (ema_hit >= 0 && ema_hit < k_weak_hit) {
            want = std::min(config_min_order + 1, 4);            // weak: tighten
        } else if (ema_hit >= k_strong_hit && ema_fire >= k_strong_fire) {
            want = std::max(config_min_order - 1, 2);            // strong: loosen
        }
        if (want == order) {
            return 0;
        }
        order     = want;
        ++changes;
        cool_left = cooldown;
        return 1;
    }
};

// J12 arming (take-1 defect fix, w226_adaptive_pair): the controllers read their policy from the engine
// config (engine_config::adaptive_*), but the structs' own defaults are not the config: without this bind
// --fnfl-adaptive-d 1 left every slot's controller unarmed - observe() early-returns, d_used stays zero and
// depth_or() answers with the config depth verbatim (the w226 ON arms' all-zero request-line histograms:
// what moved d there was llama's own warm-phase ramp, counted server-side, not the controller). Arming is
// the whole wiring: copy the config's five adaptive values into the slot's two controllers (the gate
// coupling rides the same window/cooldown knobs, as its header note says). Off-invariance is preserved by
// construction: config off arms on = false, which is exactly today's inert shape - observe() still returns
// 0 without touching state and depth_or / order_or still return the config values. The dynamic state (the
// EMAs, reach, cooldown) is deliberately left alone: a rebind on a config change keeps the controllers'
// lagging memory, matching the per-request rule at the telemetry line in runtime.cpp.
inline void fnfl_arm_adaptive(adaptive_depth & d, adaptive_cascade & c, bool adaptive_d, int32_t window,
                              int32_t cooldown, int32_t margin, bool cascade_adaptive,
                              const int64_t * row_delta_ms = nullptr,
                              int32_t max_d_in = 4,
                              int64_t row_frac_pm_in = 0) {
    d.on          = adaptive_d;
    d.window      = window;
    d.cooldown    = cooldown;
    d.margin      = margin;
    d.max_d       = std::min(std::max(max_d_in, 1), adaptive_depth::k_max_d);
    d.row_frac_pm = row_frac_pm_in > 0 ? row_frac_pm_in : 0;
    if (row_delta_ms != nullptr) {
        for (int32_t j = 0; j <= adaptive_depth::k_max_d; ++j) {
            d.delta_ms[j] = row_delta_ms[j];
        }
    }
    c.on       = cascade_adaptive;
    c.window   = window;
    c.cooldown = cooldown;
}

} // namespace fn::runtime

// Standalone check of fn/kernels/mma_sm61.cuh's lane mapping (not a CMake target; no GPU needed):
//   nvcc -std=c++17 -I. fn/kernels/mma_sm61_test.cu -o /tmp/mma_sm61_test && /tmp/mma_sm61_test
//   (g++ -std=c++17 -I. -x c++ works too)
// A 32-lane warp is simulated on the host: each lane's fragments are built from the PTX ISA m8n8k4 tables
// (9.7.14.5.1), written out here independently of the header, the header's emulation runs once per lane with a
// fetch that reads the source lane's registers (what __shfl_sync returns), and every D element of all four
// quadpairs is compared with a reference product: bitwise against the same K-order FMA chain on random FP16 data,
// and against an exact double sum on integer data (any rounding gives that answer, as Volta's HMMA does).

#include "fn/kernels/mma_sm61.cuh"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>

namespace {

uint16_t f2h(float f) {  // round to nearest even, normal range only (the test's values)
    uint32_t u;
    std::memcpy(&u, &f, 4);
    const uint32_t s = (u >> 16) & 0x8000u;
    if ((u & 0x7fffffffu) == 0) {
        return static_cast<uint16_t>(s);
    }
    int32_t  e = static_cast<int32_t>((u >> 23) & 0xff) - 127 + 15;
    uint32_t m = u & 0x7fffffu;
    if (e <= 0) {
        return static_cast<uint16_t>(s);  // below the normal range: zero (test data only)
    }
    if (e >= 31) {
        std::fprintf(stderr, "f2h: out of range\n");
        std::abort();
    }
    uint32_t r = (static_cast<uint32_t>(e) << 10) | (m >> 13);
    const uint32_t rem = m & 0x1fffu;
    if (rem > 0x1000u || (rem == 0x1000u && (r & 1u))) {
        ++r;
    }
    return static_cast<uint16_t>(s | r);
}

struct warp_regs {
    uint32_t r[32][4];  // a0, a1, b0, b1 per lane
};

struct host_fetch {
    const warp_regs * w;
#ifdef __CUDACC__
    __host__ __device__
#endif
    uint32_t operator()(int reg, int src) const { return w->r[src][reg]; }
};

uint32_t pack(uint16_t lo, uint16_t hi) {
    return static_cast<uint32_t>(lo) | (static_cast<uint32_t>(hi) << 16);
}

// one trial: 4 quadpairs' A[8][4], B[4][8], C[8][8]; row_b selects .row.row
int trial(std::mt19937 & rng, bool row_b, bool integer) {
    uint16_t A[4][8][4], B[4][4][8];
    float    C[4][8][8];
    std::uniform_real_distribution<float> uf(-4.f, 4.f);
    std::uniform_int_distribution<int>    ui(-64, 64);
    for (int q = 0; q < 4; ++q) {
        for (int r = 0; r < 8; ++r) {
            for (int k = 0; k < 4; ++k) {
                A[q][r][k] = f2h(integer ? static_cast<float>(ui(rng)) : uf(rng));
                B[q][k][r] = f2h(integer ? static_cast<float>(ui(rng)) : uf(rng));
            }
            for (int c = 0; c < 8; ++c) {
                C[q][r][c] = integer ? static_cast<float>(ui(rng) * 16) : uf(rng) * 8.f;
            }
        }
    }
    // fragments, per PTX ISA m8n8k4 (.f16 A/B, .f32 C/D); quadpair q = (lane >> 2) & 3, h = lane >= 16
    warp_regs w;
    float     d[32][8];
    for (int lane = 0; lane < 32; ++lane) {
        const int q = (lane >> 2) & 3, h = lane >= 16 ? 1 : 0, l4 = lane % 4;
        const int ar = l4 + 4 * h;  // A .row: row %laneid % 4 (+4), cols i
        w.r[lane][0] = pack(A[q][ar][0], A[q][ar][1]);
        w.r[lane][1] = pack(A[q][ar][2], A[q][ar][3]);
        if (!row_b) {  // B .col: col %laneid % 4 (+4), rows i
            const int bc = l4 + 4 * h;
            w.r[lane][2] = pack(B[q][0][bc], B[q][1][bc]);
            w.r[lane][3] = pack(B[q][2][bc], B[q][3][bc]);
        } else {  // B .row: row %laneid % 4, cols i (+4)
            w.r[lane][2] = pack(B[q][l4][4 * h + 0], B[q][l4][4 * h + 1]);
            w.r[lane][3] = pack(B[q][l4][4 * h + 2], B[q][l4][4 * h + 3]);
        }
        for (int i = 0; i < 8; ++i) {  // C .f32: row X = (lane & 1) + (i & 2) (+4), col (i & 4) + (lane & 2) + (i & 1)
            const int row = (lane & 1) + (i & 2) + 4 * h, col = (i & 4) + (lane & 2) + (i & 1);
            d[lane][i] = C[q][row][col];
        }
    }
    const host_fetch fetch{ &w };
    for (int lane = 0; lane < 32; ++lane) {
        if (row_b) {
            fn::sm61::mma884_rr(d[lane], lane, fetch);
        } else {
            fn::sm61::mma884_rc(d[lane], lane, fetch);
        }
    }
    int bad = 0;
    for (int lane = 0; lane < 32; ++lane) {
        const int q = (lane >> 2) & 3, h = lane >= 16 ? 1 : 0;
        for (int i = 0; i < 8; ++i) {
            const int row = (lane & 1) + (i & 2) + 4 * h, col = (i & 4) + (lane & 2) + (i & 1);
            float  ref  = C[q][row][col];
            double refd = C[q][row][col];
            for (int k = 0; k < 4; ++k) {
                const float a = fn::sm61::h2f(A[q][row][k]), b = fn::sm61::h2f(B[q][k][col]);
                ref = std::fmaf(a, b, ref);
                refd += static_cast<double>(a) * b;
            }
            uint32_t g, e;
            std::memcpy(&g, &d[lane][i], 4);
            std::memcpy(&e, &ref, 4);
            const bool ok = integer ? (static_cast<double>(d[lane][i]) == refd) : (g == e);
            if (!ok && bad++ < 4) {
                std::printf("  %s %s lane %d i %d: got %.9g want %.9g (exact %.17g)\n", row_b ? "rr" : "rc",
                            integer ? "int" : "f16", lane, i, d[lane][i], ref, refd);
            }
        }
    }
    return bad;
}

}  // namespace

int main() {
    // the half widening against a direct reading of all 65536 codes (normal, subnormal, zero, inf, nan)
    int hbad = 0;
    for (uint32_t c = 0; c < 65536; ++c) {
        const uint32_t e = (c >> 10) & 0x1f, m = c & 0x3ff;
        const double   sgn = (c & 0x8000) ? -1.0 : 1.0;
        double         want;
        if (e == 0x1f) {
            want = m ? NAN : sgn * INFINITY;
        } else if (e == 0) {
            want = sgn * std::ldexp(static_cast<double>(m), -24);
        } else {
            want = sgn * std::ldexp(1.0 + m / 1024.0, static_cast<int>(e) - 15);
        }
        const float got = fn::sm61::h2f(c);
        if (!(std::isnan(want) ? std::isnan(got) : (static_cast<double>(got) == want && std::signbit(got) == std::signbit(want)))) {
            ++hbad;
        }
    }
    std::printf("h2f: %d of 65536 codes wrong\n", hbad);

    std::mt19937 rng(12345);
    int          fails = hbad;
    for (int rb = 0; rb < 2; ++rb) {
        for (int in = 0; in < 2; ++in) {
            int bad = 0;
            for (int t = 0; t < 2000; ++t) {
                bad += trial(rng, rb != 0, in != 0);
            }
            std::printf("%s %-7s: 2000 trials x 256 elements, %d mismatches\n", rb ? "row.row" : "row.col",
                        in ? "integer" : "fp16", bad);
            fails += bad;
        }
    }
    std::printf(fails ? "FAIL\n" : "PASS\n");
    return fails ? 1 : 0;
}

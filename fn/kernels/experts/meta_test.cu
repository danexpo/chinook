// build_meta_of check: patched vs CPU reference (and upstream, k=8), B = 1 .. max, heavy duplicates across bands
#include "fn/kernels/experts/experts_meta.cuh"
#include <cstdio>
#include <cstring>
#include <vector>
#include <random>
#include <algorithm>
using namespace fn::experts;
constexpr int K = fn::n_expert_used;
template <int B> __global__ void k_meta(const int32_t * ids, uint8_t * out, int32_t iters) {
    __shared__ __align__(16) uint8_t sm[sizeof(meta_of<B>)];
    for (int it = 0; it < iters; ++it) {
        meta_of<B> & m = *reinterpret_cast<meta_of<B> *>(sm);
        // poison so unwritten fields show up
        for (int i = threadIdx.x; i < int(sizeof(meta_of<B>)) / 4; i += 32) reinterpret_cast<int32_t *>(sm)[i] = 0x7fff1234;
        __syncwarp();
        build_meta_of<B>([&](int32_t i) { return ids[it * K * B + i]; }, m);
        __syncwarp();
        for (int i = threadIdx.x; i < int(sizeof(meta_of<B>)) / 4; i += 32)
            reinterpret_cast<int32_t *>(out + size_t(it) * sizeof(meta_of<B>))[i] = reinterpret_cast<int32_t *>(sm)[i];
        __syncwarp();
    }
}
template <int B> int run(FILE * dump, int iters, unsigned seed) {
    constexpr int n = K * B;
    using MT = meta_of<B>;
    std::mt19937 rng(seed);
    std::vector<int32_t> ids(size_t(iters) * n);
    for (int it = 0; it < iters; ++it) {
        const int mode = it % 4; // pool sizes: tiny (dups everywhere), small, full, with a bad ID
        const int pool = std::min(fn::n_expert, mode == 0 ? K + 2 : mode == 1 ? 2 * K + 5 : fn::n_expert);
        std::vector<int> all(fn::n_expert); for (int i = 0; i < fn::n_expert; ++i) all[i] = i;
        std::shuffle(all.begin(), all.end(), rng);
        std::vector<int> P(all.begin(), all.begin() + pool);
        for (int b = 0; b < B; ++b) {
            std::shuffle(P.begin(), P.end(), rng);
            for (int k = 0; k < K; ++k) ids[size_t(it) * n + b * K + k] = P[k];
        }
        if (mode == 3 && it % 8 == 3) ids[size_t(it) * n + (rng() % n)] = 999; // out of range
    }
    int32_t * d_ids; uint8_t * d_out;
    cudaMalloc(&d_ids, ids.size() * 4); cudaMalloc(&d_out, size_t(iters) * sizeof(MT));
    cudaMemcpy(d_ids, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice);
    k_meta<B><<<1, 32>>>(d_ids, d_out, iters);
    if (cudaDeviceSynchronize() != cudaSuccess) { printf("CUDA error %s\n", cudaGetErrorString(cudaGetLastError())); return 1; }
    std::vector<MT> out(iters);
    cudaMemcpy(out.data(), d_out, size_t(iters) * sizeof(MT), cudaMemcpyDeviceToHost);
    if (dump) fwrite(out.data(), sizeof(MT), iters, dump);
    int bad_iters = 0, max_nu = 0, cross_band_dups = 0;
    for (int it = 0; it < iters; ++it) {
        const int32_t * v = &ids[size_t(it) * n];
        std::vector<int> e, u_of(n), mask, firstpos;
        bool bad = false;
        for (int p = 0; p < n; ++p) {
            bad |= v[p] < 0 || v[p] >= fn::n_expert;
            int u = -1;
            for (int q = 0; q < int(e.size()); ++q) if (e[q] == v[p]) { u = q; break; }
            if (u < 0) { u = int(e.size()); e.push_back(v[p]); mask.push_back(0); firstpos.push_back(p); }
            else if (firstpos[u] / 32 != p / 32) ++cross_band_dups;
            u_of[p] = u; mask[u] |= 1 << (p / K);
        }
        const MT & m = out[it];
        bool ok = m.n_u == int(e.size()) && (m.bad != 0) == bad;
        int base = 0, slots = 0;
        for (int u = 0; ok && u < int(e.size()); ++u) {
            ok = ok && m.e[u] == e[u] && int(m.mask[u]) == mask[u] && m.slot_base[u] == base;
            base += __builtin_popcount(mask[u]); slots += __builtin_popcount(mask[u]);
        }
        ok = ok && m.n_slots == slots;
        for (int p = 0; ok && p < n; ++p) ok = ok && m.u_of[p] == u_of[p];
        for (int u = int(e.size()); ok && u < MT::slots; ++u) ok = ok && m.mask[u] == 0;
        max_nu = std::max(max_nu, int(e.size()));
        if (!ok) { if (bad_iters < 3) printf("  B=%d iter %d MISMATCH (n_u %d vs %zu)\n", B, it, m.n_u, e.size()); ++bad_iters; }
    }
    printf("k=%d B=%d entries=%d: %d/%d iterations match the reference (max distinct %d, cross-band duplicate entries %d)\n",
           K, B, n, iters - bad_iters, iters, max_nu, cross_band_dups);
    cudaFree(d_ids); cudaFree(d_out);
    return bad_iters != 0;
}
int main(int argc, char ** argv) {
    FILE * dump = argc > 1 ? fopen(argv[1], "wb") : nullptr;
    int fails = 0;
    fails += run<1>(dump, 4000, 11); fails += run<2>(dump, 4000, 12); fails += run<3>(dump, 4000, 13);
    fails += run<4>(dump, 4000, 14); fails += run<5>(dump, 4000, 15);
    if constexpr (max_rows >= 8) {
        fails += run<6>(dump, 4000, 16); fails += run<7>(dump, 4000, 17); fails += run<8>(dump, 4000, 18);
    }
    if (dump) fclose(dump);
    printf(fails ? "FAIL\n" : "ALL PASS\n");
    return fails;
}

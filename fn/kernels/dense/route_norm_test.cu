// Standalone check of the router epilogue (route_epilogue) for --fnfl-route-norm-k / FNFL_QWEN4_TOPK.
// nvcc -std=c++17 -arch=sm_70 -I<repo> -DFNFL_MODEL_QWEN4=1 -DFNFL_QWEN4_TOPK=K fn/kernels/dense/route_norm_test.cu
#include "fn/kernels/dense/dense_dev.cuh"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>
namespace fn::dense {
__global__ void k_route(const float * logits, const float * gate, int32_t * ids, float * wts, float * sg, int32_t rows,
                        int32_t norm_k) {
    extern __shared__ __align__(16) uint8_t sm[];
    const int32_t b0 = blockIdx.x * 4;
    route_epilogue<route_experts>(logits + b0 * route_experts, gate + b0, ids + b0 * route_used, wts + b0 * route_used,
                                  sg + b0, sm, 4, norm_k);
}
}
using namespace fn::dense;
int main(int argc, char ** argv) {
    const int32_t norm_k = argc > 1 ? atoi(argv[1]) : 0;
    const char * out = argc > 2 ? argv[2] : nullptr;
    const int32_t N = 8192, E = route_experts, K = route_used;
    std::mt19937 rng(1234);
    std::normal_distribution<float> nd(0.f, 2.5f);
    std::vector<float> lg(size_t(N) * E), gt(N);
    for (auto & x : lg) x = nd(rng);
    for (int32_t b = 0; b < 64; ++b) for (int32_t e = 0; e < 40; ++e) lg[size_t(b) * E + e * 3] = 4.0f; // ties
    for (auto & x : gt) x = nd(rng);
    float *dl, *dg, *dw, *ds; int32_t * di;
    cudaMalloc(&dl, lg.size() * 4); cudaMalloc(&dg, N * 4); cudaMalloc(&dw, size_t(N) * K * 4);
    cudaMalloc(&ds, N * 4); cudaMalloc(&di, size_t(N) * K * 4);
    cudaMemcpy(dl, lg.data(), lg.size() * 4, cudaMemcpyHostToDevice);
    cudaMemcpy(dg, gt.data(), N * 4, cudaMemcpyHostToDevice);
    const int smem = 4 * route_row_bytes;
    cudaFuncSetAttribute(k_route, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    k_route<<<N / 4, 128, smem>>>(dl, dg, di, dw, ds, N, norm_k);
    if (cudaDeviceSynchronize() != cudaSuccess) { printf("CUDA error %s\n", cudaGetErrorString(cudaGetLastError())); return 2; }
    std::vector<float> w(size_t(N) * K); std::vector<int32_t> id(size_t(N) * K);
    cudaMemcpy(w.data(), dw, w.size() * 4, cudaMemcpyDeviceToHost);
    cudaMemcpy(id.data(), di, id.size() * 4, cudaMemcpyDeviceToHost);
    if (out) { FILE * f = fopen(out, "wb"); fwrite(id.data(), 4, id.size(), f); fwrite(w.data(), 4, w.size(), f); fclose(f); }
    const int32_t nk = (norm_k > 0 && norm_k < K) ? norm_k : K;
    double worst = 0, worst_sum = 0, mean_alpha = 0, mean_routed_sum = 0; int32_t bad_ids = 0, non_finite = 0;
    for (int32_t b = 0; b < N; ++b) {
        const float * l = &lg[size_t(b) * E];
        double mx = *std::max_element(l, l + E), s = 0; std::vector<double> p(E);
        for (int e = 0; e < E; ++e) { p[e] = std::exp(l[e] - mx); s += p[e]; }
        for (auto & x : p) x /= s;
        std::vector<int32_t> o(E); std::iota(o.begin(), o.end(), 0);
        std::stable_sort(o.begin(), o.end(), [&](int x, int y) { return p[x] > p[y]; });
        double mk = 0, mr = 0; for (int j = 0; j < nk; ++j) mk += p[o[j]]; for (int j = 0; j < K; ++j) mr += p[o[j]];
        std::vector<int32_t> want(o.begin(), o.begin() + K), got(&id[size_t(b) * K], &id[size_t(b) * K] + K);
        std::sort(want.begin(), want.end()); std::sort(got.begin(), got.end());
        if (want != got) { ++bad_ids; continue; }
        double s8 = 0, s_all = 0;
        for (int j = 0; j < K; ++j) {
            const float wj = w[size_t(b) * K + j];
            if (!std::isfinite(wj)) { ++non_finite; continue; }
            const double ref = p[id[size_t(b) * K + j]] / std::max(mk, 6.103515625e-5);
            worst = std::max(worst, std::fabs(wj - ref) / ref);
            if (j < nk) s8 += wj;
            s_all += wj;
        }
        worst_sum = std::max(worst_sum, std::fabs(s8 - 1.0));
        mean_alpha += mr / mk;
        mean_routed_sum += s_all;
    }
    printf("route_used=%d norm_k=%d (effective %d): rows %d, id-set mismatches %d, non-finite %d, worst weight rel err %.3e, "
           "|sum(top-%d w)-1| worst %.3e, mean alpha=mass_r/mass_k %.4f, mean routed sum %.4f\n",
           K, norm_k, nk, N, bad_ids, non_finite, worst, nk, worst_sum, mean_alpha / N, mean_routed_sum / N);
    cudaFree(dl); cudaFree(dg); cudaFree(dw); cudaFree(ds); cudaFree(di);
    return (bad_ids == 0 && non_finite == 0 && worst < 1e-5 && worst_sum < 1e-5) ? 0 : 1;
}

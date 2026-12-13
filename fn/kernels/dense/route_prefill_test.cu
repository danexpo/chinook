// prefill router (pd_route, dense_prompt.cu) vs decode router epilogue (route_epilogue, dense_dev.cuh): same Eq. 4 routing
// Build against libfnfl-kernels-dense (e.g. nvcc -std=c++17 -arch=sm_70 -I<repo> -DFNFL_MODEL_QWEN4=1 -DFNFL_QWEN4_TOPK=K
//   fn/kernels/dense/route_prefill_test.cu <build>/fn/libfnfl-kernels-dense.a -lcublas)
#include "fn/kernels/dense/dense_dev.cuh"
#include "fn/kernels/dense/dense_prompt.h"
#include <vector>
#include <random>
#include <cmath>
#include <cstdio>
namespace fn::dense {
__global__ void k_route2(const float * logits, const float * gate, int32_t * ids, float * wts, float * sg, int32_t norm_k) {
    extern __shared__ __align__(16) uint8_t sm[];
    const int32_t b0 = blockIdx.x * 4;
    route_epilogue<route_experts>(logits + b0 * route_experts, gate + b0, ids + b0 * route_used, wts + b0 * route_used,
                                  sg + b0, sm, 4, norm_k);
}
}
using namespace fn::dense;
int main() {
    const int N = 8192, E = route_experts, K = route_used;
    std::mt19937 rng(77); std::normal_distribution<float> nd(0.f, 2.5f);
    std::vector<float> lg(size_t(N) * E), gt(N);
    for (auto & x : lg) x = nd(rng);
    for (auto & x : gt) x = nd(rng);
    float *dl, *dg, *w1, *w2, *s1, *s2; int32_t *i1, *i2;
    cudaMalloc(&dl, lg.size() * 4); cudaMalloc(&dg, N * 4);
    cudaMalloc(&w1, size_t(N) * K * 4); cudaMalloc(&w2, size_t(N) * K * 4); cudaMalloc(&s1, N * 4); cudaMalloc(&s2, N * 4);
    cudaMalloc(&i1, size_t(N) * K * 4); cudaMalloc(&i2, size_t(N) * K * 4);
    cudaMemcpy(dl, lg.data(), lg.size() * 4, cudaMemcpyHostToDevice); cudaMemcpy(dg, gt.data(), N * 4, cudaMemcpyHostToDevice);
    cudaStream_t st; cudaStreamCreate(&st);
    const int smem = 4 * route_row_bytes;
    cudaFuncSetAttribute(k_route2, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    int fails = 0;
    const int test_nk = K > 1 ? K / 2 : 0;
    for (int nk : {0, test_nk}) {
        set_route_norm_k(nk);
        if (!pd_route(N, dl, dg, i1, w1, s1, st, 1)) { printf("pd_route rejected\n"); return 2; }
        k_route2<<<N / 4, 128, smem, st>>>(dl, dg, i2, w2, s2, route_norm_k());
        if (cudaStreamSynchronize(st) != cudaSuccess) { printf("CUDA error %s\n", cudaGetErrorString(cudaGetLastError())); return 2; }
        std::vector<float> a(size_t(N) * K), b(size_t(N) * K); std::vector<int32_t> ia(size_t(N) * K), ib(size_t(N) * K);
        cudaMemcpy(a.data(), w1, a.size() * 4, cudaMemcpyDeviceToHost); cudaMemcpy(b.data(), w2, b.size() * 4, cudaMemcpyDeviceToHost);
        cudaMemcpy(ia.data(), i1, ia.size() * 4, cudaMemcpyDeviceToHost); cudaMemcpy(ib.data(), i2, ib.size() * 4, cudaMemcpyDeviceToHost);
        int id_mis = 0, non_finite = 0; double worst = 0, sumk = 0;
        for (size_t j = 0; j < a.size(); ++j) {
            if (ia[j] != ib[j]) { ++id_mis; continue; }
            if (!std::isfinite(a[j]) || !std::isfinite(b[j])) { ++non_finite; continue; }
            worst = std::max(worst, std::fabs(double(a[j]) - b[j]) / b[j]);
        }
        for (int r = 0; r < N; ++r) { double s = 0; for (int k = 0; k < K; ++k) s += a[size_t(r) * K + k]; sumk += s; }
        printf("route_used=%d norm_k=%d (effective %d): prefill vs decode router, %d rows: id mismatches %d, non-finite %d, worst weight rel diff %.3e, mean routed sum (prefill) %.4f\n",
               K, nk, route_norm_k(), N, id_mis, non_finite, worst, sumk / N);
        fails += (id_mis != 0 || non_finite != 0 || worst > 1e-5);
    }
    cudaStreamDestroy(st);
    cudaFree(dl); cudaFree(dg); cudaFree(w1); cudaFree(w2); cudaFree(s1); cudaFree(s2); cudaFree(i1); cudaFree(i2);
    printf(fails ? "FAIL\n" : "ALL PASS\n");
    return fails;
}

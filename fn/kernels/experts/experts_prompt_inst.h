#pragma once

// Per-format prompt expert kernel dispatchers (split across TUs so instantiations compile in parallel).
#include "fn/kernels/experts/experts_prompt.h"

#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>

namespace fn::experts::detail {

bool ep_smem_per_device(std::atomic<uint32_t> & done, const void * kernel, int32_t smem);

bool ep_gate_up_attr_iq2_xxs();
bool ep_launch_gate_up_iq2_xxs(const ep_gate_up_args & a, cudaStream_t st);
bool ep_gate_up_attr_iq2_xs();
bool ep_launch_gate_up_iq2_xs(const ep_gate_up_args & a, cudaStream_t st);
bool ep_gate_up_attr_iq2_s();
bool ep_launch_gate_up_iq2_s(const ep_gate_up_args & a, cudaStream_t st);
bool ep_gate_up_attr_iq3_xxs();
bool ep_launch_gate_up_iq3_xxs(const ep_gate_up_args & a, cudaStream_t st);
bool ep_gate_up_attr_iq3_s();
bool ep_launch_gate_up_iq3_s(const ep_gate_up_args & a, cudaStream_t st);
bool ep_gate_up_attr_q4_k();
bool ep_launch_gate_up_q4_k(const ep_gate_up_args & a, cudaStream_t st);
bool ep_gate_up_attr_q5_k();
bool ep_launch_gate_up_q5_k(const ep_gate_up_args & a, cudaStream_t st);
bool ep_gate_up_attr_q8_0();
bool ep_launch_gate_up_q8_0(const ep_gate_up_args & a, cudaStream_t st);
bool ep_gate_up_attr_iq4_xs();
bool ep_launch_gate_up_iq4_xs(const ep_gate_up_args & a, cudaStream_t st);
bool ep_gate_up_attr_q6_k();
bool ep_launch_gate_up_q6_k(const ep_gate_up_args & a, cudaStream_t st);
bool ep_gate_up_attr_nvfp4();
bool ep_launch_gate_up_nvfp4(const ep_gate_up_args & a, cudaStream_t st);

bool ep_down_attr_q2_0();
bool ep_launch_down_q2_0(const ep_down_args & a, cudaStream_t st);
bool ep_down_attr_iq4_nl();
bool ep_launch_down_iq4_nl(const ep_down_args & a, cudaStream_t st);
bool ep_down_attr_q5_1();
bool ep_launch_down_q5_1(const ep_down_args & a, cudaStream_t st);
bool ep_down_attr_q5_k();
bool ep_launch_down_q5_k(const ep_down_args & a, cudaStream_t st);
bool ep_down_attr_q6_k();
bool ep_launch_down_q6_k(const ep_down_args & a, cudaStream_t st);
bool ep_down_attr_q8_0();
bool ep_launch_down_q8_0(const ep_down_args & a, cudaStream_t st);
bool ep_down_attr_iq3_s();
bool ep_launch_down_iq3_s(const ep_down_args & a, cudaStream_t st);
bool ep_down_attr_q4_k();
bool ep_launch_down_q4_k(const ep_down_args & a, cudaStream_t st);
bool ep_down_attr_iq4_xs();
bool ep_launch_down_iq4_xs(const ep_down_args & a, cudaStream_t st);
bool ep_down_attr_nvfp4();
bool ep_launch_down_nvfp4(const ep_down_args & a, cudaStream_t st);

} // namespace fn::experts::detail

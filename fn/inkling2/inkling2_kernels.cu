// HIP (RDNA2 Wave32, gfx1030), CUDA (Volta sm_70+) and Pascal (sm_61, FNFL_PASCAL) kernels of the Inkling 2 engine
// (fn/inkling2/). The math is llama.cpp's src/models/inkling2.cpp / inkling2-loop.cpp (see inkling2_types.h):
// RMSNorm x / sqrt(mean(x^2) + eps) * w, the L2 clip x * t / max(|x|, t), SITU, sigmoid routing, the relative-bias
// attention with a zero sink after the per-query sink shift, the causal short convolutions and the depth mix.
//
// Every kernel's static shared memory stays under 48 KiB (Pascal); no sm_70-only intrinsic is used.

#include "fn/inkling2/inkling2_kernels.cuh"
#include "fn/kernels/common/blas_prefill.cuh"
#include "fn/kernels/common/iq4nl.cuh"
#include "fn/kernels/common/p2p_batch.cuh"
#include "fn/kernels/experts/grids.h"
#include "fn/kernels/sm61_compat.cuh"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <cublas_v2.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <type_traits>

namespace fn::inkling2::kern {
namespace {

cudaStream_t to_stream(void * s) {
    return static_cast<cudaStream_t>(s);
}

// ---- The IQ1_S grid (ggml-common.h iq1s_grid, NGRID_IQ1S 2048): 8 values in {-1, 0, 1} an entry, value v + 1 in
// 2 bits (value k at bits 2k), expanded to ggml's int8 bytes at build_grids (checked against the table's sum) ----
const uint16_t k_iq1s_codes[2048] = {
    0x0000, 0x0002, 0x0005, 0x0008, 0x000a, 0x0011, 0x0015, 0x0020, 0x0022, 0x0028, 0x002a, 0x0045, 0x0051, 0x0054, 0x0056, 0x0065,
    0x0080, 0x0082, 0x0088, 0x008a, 0x0095, 0x00a0, 0x00a2, 0x00a8, 0x00aa, 0x0104, 0x0105, 0x0111, 0x0114, 0x0116, 0x0119, 0x011a,
    0x0125, 0x0141, 0x0146, 0x0149, 0x0152, 0x0155, 0x015a, 0x0161, 0x0164, 0x0166, 0x0168, 0x0185, 0x0191, 0x0194, 0x0196, 0x01a5,
    0x0200, 0x0202, 0x0208, 0x020a, 0x0215, 0x0220, 0x0222, 0x0228, 0x022a, 0x0245, 0x0251, 0x0259, 0x0264, 0x0269, 0x0280, 0x0282,
    0x0288, 0x028a, 0x0291, 0x0295, 0x0299, 0x02a0, 0x02a2, 0x02a8, 0x02aa, 0x0411, 0x0414, 0x0416, 0x0425, 0x0441, 0x0449, 0x0455,
    0x045a, 0x0464, 0x0465, 0x0491, 0x0499, 0x04a5, 0x0501, 0x0504, 0x0505, 0x0506, 0x0515, 0x0518, 0x051a, 0x0529, 0x0540, 0x0545,
    0x054a, 0x0550, 0x0551, 0x0554, 0x0555, 0x0556, 0x0559, 0x0560, 0x0562, 0x0565, 0x0568, 0x056a, 0x0581, 0x0591, 0x0595, 0x0598,
    0x059a, 0x05a1, 0x05a4, 0x05a5, 0x05a6, 0x05a9, 0x0614, 0x0619, 0x0641, 0x0644, 0x0650, 0x0652, 0x0655, 0x0658, 0x0660, 0x0661,
    0x0666, 0x0669, 0x0685, 0x0691, 0x0694, 0x0699, 0x0800, 0x0802, 0x0808, 0x080a, 0x0815, 0x0820, 0x0822, 0x0828, 0x082a, 0x0845,
    0x0851, 0x0856, 0x0865, 0x0880, 0x0882, 0x0888, 0x088a, 0x0895, 0x08a0, 0x08a2, 0x08a8, 0x08aa, 0x0905, 0x0911, 0x0914, 0x0919,
    0x0924, 0x0925, 0x0941, 0x0950, 0x0951, 0x0955, 0x0961, 0x0964, 0x0969, 0x0991, 0x0994, 0x0996, 0x0999, 0x09a5, 0x0a00, 0x0a02,
    0x0a08, 0x0a0a, 0x0a15, 0x0a20, 0x0a22, 0x0a28, 0x0a2a, 0x0a45, 0x0a51, 0x0a59, 0x0a61, 0x0a65, 0x0a80, 0x0a82, 0x0a85, 0x0a88,
    0x0a8a, 0x0a95, 0x0aa0, 0x0aa2, 0x0aa8, 0x0aaa, 0x1010, 0x1011, 0x1014, 0x1019, 0x1024, 0x1025, 0x1041, 0x1044, 0x1050, 0x1055,
    0x1058, 0x1061, 0x1064, 0x1065, 0x1069, 0x1091, 0x1094, 0x1096, 0x10a1, 0x10a5, 0x1101, 0x1104, 0x1106, 0x1109, 0x1110, 0x1112,
    0x1115, 0x1118, 0x1121, 0x1124, 0x1129, 0x1145, 0x114a, 0x1150, 0x1151, 0x1152, 0x1154, 0x1155, 0x1156, 0x1159, 0x1160, 0x1165,
    0x1184, 0x1192, 0x1195, 0x11a1, 0x11a4, 0x1211, 0x1214, 0x1216, 0x1225, 0x1240, 0x1246, 0x1249, 0x1252, 0x1255, 0x1258, 0x125a,
    0x1264, 0x1266, 0x1285, 0x1291, 0x1294, 0x1296, 0x12a5, 0x1401, 0x1406, 0x1409, 0x1414, 0x1415, 0x1418, 0x1419, 0x1421, 0x1426,
    0x1441, 0x1445, 0x1446, 0x1448, 0x144a, 0x1451, 0x1454, 0x1455, 0x1456, 0x1459, 0x1462, 0x1465, 0x1468, 0x1484, 0x1489, 0x1490,
    0x1494, 0x1495, 0x1498, 0x1499, 0x149a, 0x14a1, 0x14a4, 0x14a5, 0x14a9, 0x1502, 0x1505, 0x150a, 0x1511, 0x1514, 0x1515, 0x1516,
    0x1519, 0x1520, 0x1522, 0x1525, 0x1528, 0x152a, 0x1541, 0x1544, 0x1545, 0x1546, 0x1551, 0x1552, 0x1554, 0x1555, 0x1556, 0x1559,
    0x155a, 0x1561, 0x1564, 0x1565, 0x1566, 0x1569, 0x1580, 0x1582, 0x1584, 0x1585, 0x1588, 0x158a, 0x1590, 0x1591, 0x1594, 0x1595,
    0x1596, 0x1599, 0x159a, 0x15a0, 0x15a2, 0x15a5, 0x1601, 0x1604, 0x1605, 0x1606, 0x1615, 0x1616, 0x1618, 0x161a, 0x1621, 0x1626,
    0x1640, 0x1642, 0x1644, 0x1645, 0x1648, 0x164a, 0x1651, 0x1655, 0x1656, 0x1658, 0x1659, 0x1661, 0x1664, 0x1665, 0x1668, 0x1669,
    0x166a, 0x1686, 0x168a, 0x1692, 0x1695, 0x16a4, 0x16a9, 0x1811, 0x1816, 0x1825, 0x1841, 0x1844, 0x1846, 0x1849, 0x1850, 0x1855,
    0x1858, 0x185a, 0x1860, 0x1861, 0x1864, 0x1866, 0x1869, 0x1885, 0x1891, 0x1894, 0x18a5, 0x1910, 0x1912, 0x1915, 0x191a, 0x1921,
    0x1925, 0x1942, 0x1944, 0x1945, 0x1948, 0x1951, 0x1954, 0x1955, 0x1956, 0x1959, 0x195a, 0x1960, 0x1965, 0x196a, 0x1989, 0x1991,
    0x1992, 0x1995, 0x1998, 0x19a1, 0x19a6, 0x19a9, 0x1a09, 0x1a16, 0x1a24, 0x1a26, 0x1a44, 0x1a46, 0x1a49, 0x1a50, 0x1a52, 0x1a55,
    0x1a58, 0x1a61, 0x1a66, 0x1a69, 0x1a85, 0x1a91, 0x1a96, 0x1a9a, 0x2000, 0x2002, 0x2008, 0x200a, 0x2015, 0x2020, 0x2022, 0x2025,
    0x2028, 0x202a, 0x2045, 0x2051, 0x2059, 0x2061, 0x2065, 0x2080, 0x2082, 0x2088, 0x208a, 0x2095, 0x20a0, 0x20a2, 0x20a5, 0x20a8,
    0x20aa, 0x2105, 0x2111, 0x2114, 0x2119, 0x2125, 0x2142, 0x2144, 0x2149, 0x2155, 0x2158, 0x215a, 0x2161, 0x2164, 0x2165, 0x2166,
    0x2185, 0x2190, 0x2196, 0x2199, 0x21a5, 0x2201, 0x2208, 0x220a, 0x2211, 0x2215, 0x2220, 0x2222, 0x2228, 0x222a, 0x2245, 0x2251,
    0x2256, 0x2259, 0x2265, 0x2281, 0x2288, 0x228a, 0x2291, 0x2295, 0x22a0, 0x22a2, 0x22a8, 0x22aa, 0x2405, 0x2414, 0x2416, 0x2419,
    0x2425, 0x2444, 0x2445, 0x2446, 0x2449, 0x2452, 0x2455, 0x2458, 0x245a, 0x2466, 0x2485, 0x2491, 0x2494, 0x2499, 0x24a1, 0x24a5,
    0x2509, 0x2515, 0x2521, 0x2529, 0x2540, 0x2545, 0x2548, 0x2551, 0x2554, 0x2555, 0x2559, 0x2562, 0x2565, 0x2568, 0x2589, 0x2590,
    0x2594, 0x2595, 0x2598, 0x259a, 0x25a1, 0x25a4, 0x25a6, 0x25a9, 0x2605, 0x2610, 0x2612, 0x2619, 0x2625, 0x2641, 0x2649, 0x2655,
    0x2660, 0x2661, 0x2669, 0x2684, 0x2686, 0x2690, 0x269a, 0x2800, 0x2802, 0x2808, 0x280a, 0x2815, 0x2820, 0x2822, 0x2828, 0x282a,
    0x2845, 0x2851, 0x2854, 0x2865, 0x2880, 0x2882, 0x2888, 0x288a, 0x28a0, 0x28a2, 0x28a8, 0x28aa, 0x2909, 0x2911, 0x2914, 0x2919,
    0x2925, 0x2946, 0x2949, 0x2952, 0x2955, 0x2961, 0x2964, 0x2966, 0x2969, 0x2985, 0x2990, 0x2996, 0x2999, 0x29a4, 0x29a5, 0x2a00,
    0x2a02, 0x2a08, 0x2a0a, 0x2a20, 0x2a22, 0x2a28, 0x2a2a, 0x2a45, 0x2a51, 0x2a56, 0x2a59, 0x2a65, 0x2a80, 0x2a82, 0x2a88, 0x2a8a,
    0x2a95, 0x2aa0, 0x2aa2, 0x2aa8, 0x2aaa, 0x4005, 0x4011, 0x4016, 0x4025, 0x4049, 0x4052, 0x4055, 0x4058, 0x405a, 0x4061, 0x4064,
    0x4066, 0x4094, 0x4099, 0x40a1, 0x40a6, 0x4100, 0x4101, 0x4104, 0x4106, 0x4109, 0x4112, 0x4115, 0x4116, 0x4118, 0x411a, 0x4121,
    0x4126, 0x4129, 0x4145, 0x4148, 0x414a, 0x4151, 0x4154, 0x4155, 0x4156, 0x4159, 0x415a, 0x4165, 0x4168, 0x416a, 0x4181, 0x4184,
    0x4186, 0x4190, 0x4192, 0x4195, 0x41a0, 0x41a1, 0x41a2, 0x4205, 0x4211, 0x4214, 0x4216, 0x4225, 0x4241, 0x4252, 0x4255, 0x425a,
    0x4264, 0x4269, 0x4289, 0x4294, 0x42a5, 0x4401, 0x4415, 0x4419, 0x4429, 0x4445, 0x4448, 0x444a, 0x4451, 0x4454, 0x4455, 0x4456,
    0x4461, 0x4462, 0x4465, 0x4468, 0x446a, 0x4481, 0x4486, 0x4489, 0x4490, 0x4492, 0x4495, 0x44a0, 0x44a1, 0x44a9, 0x4501, 0x4502,
    0x4505, 0x450a, 0x4511, 0x4514, 0x4515, 0x4516, 0x4519, 0x4520, 0x4525, 0x452a, 0x4541, 0x4544, 0x4545, 0x4546, 0x4549, 0x4550,
    0x4551, 0x4554, 0x4555, 0x4556, 0x4558, 0x4559, 0x4561, 0x4564, 0x4565, 0x4566, 0x4569, 0x4582, 0x4584, 0x4585, 0x4588, 0x4591,
    0x4594, 0x4595, 0x4596, 0x4599, 0x459a, 0x45a5, 0x45a8, 0x45aa, 0x4601, 0x4605, 0x4609, 0x4614, 0x4615, 0x4618, 0x461a, 0x4621,
    0x4624, 0x4629, 0x4640, 0x4642, 0x4645, 0x4648, 0x4650, 0x4651, 0x4652, 0x4655, 0x4656, 0x4659, 0x4662, 0x4665, 0x4668, 0x4681,
    0x4685, 0x468a, 0x4694, 0x4695, 0x46a1, 0x46a4, 0x46a6, 0x4805, 0x4811, 0x4815, 0x481a, 0x4825, 0x4842, 0x4849, 0x4850, 0x4855,
    0x4858, 0x4861, 0x4864, 0x4866, 0x4869, 0x4885, 0x4891, 0x4894, 0x4896, 0x4899, 0x48a5, 0x4901, 0x4905, 0x4906, 0x490a, 0x4910,
    0x4914, 0x4915, 0x4918, 0x4921, 0x4924, 0x4926, 0x4940, 0x4945, 0x494a, 0x4951, 0x4952, 0x4954, 0x4955, 0x4956, 0x4959, 0x4960,
    0x4962, 0x4965, 0x4966, 0x496a, 0x4986, 0x4989, 0x4992, 0x4995, 0x4996, 0x4998, 0x49a1, 0x49a4, 0x49a6, 0x49a9, 0x4a16, 0x4a44,
    0x4a46, 0x4a49, 0x4a55, 0x4a58, 0x4a5a, 0x4a64, 0x4a69, 0x4a94, 0x4aa5, 0x5001, 0x5004, 0x5005, 0x5006, 0x5009, 0x5012, 0x5015,
    0x501a, 0x5021, 0x5024, 0x5029, 0x5040, 0x5045, 0x5048, 0x5051, 0x5054, 0x5055, 0x5056, 0x5059, 0x5065, 0x5068, 0x5086, 0x5089,
    0x5095, 0x5098, 0x50a0, 0x50a1, 0x50a6, 0x50a9, 0x5105, 0x5108, 0x5109, 0x510a, 0x5111, 0x5114, 0x5115, 0x5116, 0x5118, 0x5119,
    0x5120, 0x5125, 0x5126, 0x5128, 0x512a, 0x5141, 0x5144, 0x5145, 0x5146, 0x5149, 0x5150, 0x5151, 0x5152, 0x5154, 0x5155, 0x5156,
    0x5158, 0x5159, 0x515a, 0x5161, 0x5164, 0x5165, 0x5166, 0x5169, 0x5182, 0x5185, 0x5191, 0x5194, 0x5195, 0x5196, 0x5199, 0x51a0,
    0x51a5, 0x51aa, 0x5201, 0x5206, 0x5212, 0x5215, 0x521a, 0x5221, 0x5224, 0x5242, 0x5245, 0x524a, 0x5251, 0x5254, 0x5255, 0x5256,
    0x5259, 0x5262, 0x5265, 0x5285, 0x5290, 0x5292, 0x5295, 0x5299, 0x529a, 0x52a4, 0x5404, 0x5405, 0x5411, 0x5414, 0x5415, 0x5416,
    0x5418, 0x5419, 0x5421, 0x5425, 0x5428, 0x542a, 0x5441, 0x5444, 0x5445, 0x5446, 0x5449, 0x544a, 0x5450, 0x5451, 0x5454, 0x5455,
    0x5456, 0x5458, 0x5459, 0x545a, 0x5461, 0x5462, 0x5464, 0x5465, 0x5466, 0x5469, 0x5480, 0x5488, 0x548a, 0x5491, 0x5494, 0x5495,
    0x5496, 0x5499, 0x54a1, 0x54a4, 0x54a5, 0x54aa, 0x5501, 0x5502, 0x5504, 0x5505, 0x5506, 0x5509, 0x5510, 0x5511, 0x5512, 0x5514,
    0x5515, 0x5516, 0x5519, 0x551a, 0x5521, 0x5524, 0x5525, 0x5526, 0x5529, 0x5540, 0x5541, 0x5542, 0x5544, 0x5545, 0x5546, 0x5548,
    0x5549, 0x5550, 0x5551, 0x5552, 0x5554, 0x5555, 0x5556, 0x5558, 0x5559, 0x555a, 0x5560, 0x5561, 0x5564, 0x5565, 0x5566, 0x5568,
    0x5569, 0x556a, 0x5581, 0x5584, 0x5585, 0x5589, 0x558a, 0x5590, 0x5591, 0x5594, 0x5595, 0x5596, 0x5598, 0x5599, 0x55a1, 0x55a4,
    0x55a5, 0x55a6, 0x55a9, 0x5600, 0x5601, 0x5602, 0x5604, 0x5606, 0x5608, 0x5609, 0x5611, 0x5614, 0x5615, 0x5618, 0x5619, 0x5620,
    0x5621, 0x5622, 0x5624, 0x5625, 0x5626, 0x5628, 0x5629, 0x5641, 0x5645, 0x5646, 0x5648, 0x5649, 0x564a, 0x5650, 0x5651, 0x5652,
    0x5654, 0x5655, 0x5656, 0x5658, 0x5659, 0x565a, 0x5661, 0x5664, 0x5665, 0x5669, 0x5682, 0x5685, 0x5686, 0x5688, 0x5689, 0x568a,
    0x5691, 0x5695, 0x569a, 0x56a2, 0x56a5, 0x56a6, 0x56a8, 0x56a9, 0x5804, 0x5805, 0x5806, 0x5809, 0x5810, 0x5815, 0x5818, 0x5821,
    0x582a, 0x5845, 0x5848, 0x584a, 0x5851, 0x5854, 0x5855, 0x5856, 0x5858, 0x5859, 0x5860, 0x5862, 0x5864, 0x5865, 0x5882, 0x5889,
    0x5890, 0x5892, 0x5895, 0x5898, 0x58a1, 0x58a9, 0x5901, 0x5902, 0x5905, 0x590a, 0x5911, 0x5914, 0x5915, 0x5916, 0x5919, 0x5925,
    0x5941, 0x5944, 0x5945, 0x5946, 0x5949, 0x5950, 0x5951, 0x5952, 0x5954, 0x5955, 0x5956, 0x5958, 0x5959, 0x595a, 0x5961, 0x5964,
    0x5965, 0x5966, 0x5969, 0x5981, 0x5985, 0x5989, 0x5991, 0x5994, 0x5995, 0x5996, 0x5998, 0x5999, 0x59a5, 0x5a04, 0x5a08, 0x5a15,
    0x5a1a, 0x5a20, 0x5a25, 0x5a26, 0x5a29, 0x5a45, 0x5a48, 0x5a49, 0x5a51, 0x5a55, 0x5a56, 0x5a58, 0x5a59, 0x5a62, 0x5a65, 0x5a68,
    0x5a6a, 0x5a81, 0x5a8a, 0x5a92, 0x5a95, 0x5a96, 0x5a98, 0x5a9a, 0x5aa1, 0x6005, 0x6014, 0x6016, 0x6019, 0x6025, 0x6044, 0x6050,
    0x6055, 0x6056, 0x6058, 0x605a, 0x6061, 0x6064, 0x6066, 0x6069, 0x6081, 0x6096, 0x60a5, 0x6101, 0x6104, 0x6106, 0x6109, 0x6112,
    0x6115, 0x6121, 0x6122, 0x6126, 0x6129, 0x6145, 0x6149, 0x6151, 0x6155, 0x6156, 0x6159, 0x6165, 0x6166, 0x616a, 0x6184, 0x618a,
    0x6192, 0x6195, 0x61a1, 0x61a6, 0x61a9, 0x6211, 0x6216, 0x6219, 0x6240, 0x6241, 0x6246, 0x6255, 0x6256, 0x6258, 0x6260, 0x6285,
    0x6291, 0x6296, 0x62a5, 0x6411, 0x6412, 0x6415, 0x6416, 0x641a, 0x6421, 0x6426, 0x6429, 0x6440, 0x6442, 0x6445, 0x6448, 0x644a,
    0x6451, 0x6454, 0x6455, 0x6456, 0x6459, 0x645a, 0x6460, 0x6462, 0x6465, 0x6484, 0x6485, 0x6489, 0x6490, 0x6492, 0x6494, 0x6495,
    0x6496, 0x6498, 0x649a, 0x64a1, 0x64a4, 0x64a9, 0x6505, 0x6508, 0x650a, 0x6511, 0x6515, 0x6516, 0x6519, 0x6544, 0x6545, 0x6546,
    0x6549, 0x6550, 0x6551, 0x6554, 0x6555, 0x6556, 0x6559, 0x6561, 0x6564, 0x6565, 0x6566, 0x6569, 0x6586, 0x6589, 0x658a, 0x6591,
    0x6595, 0x6596, 0x6599, 0x659a, 0x65a2, 0x65a5, 0x65a6, 0x65a8, 0x6602, 0x6609, 0x6615, 0x6620, 0x6626, 0x6628, 0x6629, 0x6640,
    0x6645, 0x6648, 0x664a, 0x6651, 0x6654, 0x6655, 0x6656, 0x6658, 0x665a, 0x6660, 0x6665, 0x6668, 0x6680, 0x6682, 0x6685, 0x668a,
    0x6694, 0x6696, 0x6698, 0x6699, 0x66a0, 0x66a4, 0x66a6, 0x66aa, 0x6816, 0x6819, 0x6825, 0x6841, 0x6852, 0x6855, 0x685a, 0x6861,
    0x6869, 0x6885, 0x6891, 0x6898, 0x68a6, 0x6901, 0x6904, 0x6910, 0x6915, 0x6921, 0x6924, 0x6926, 0x6929, 0x6940, 0x6941, 0x6945,
    0x6946, 0x6948, 0x6951, 0x6954, 0x6955, 0x6956, 0x6959, 0x6960, 0x6965, 0x696a, 0x6982, 0x6984, 0x698a, 0x6995, 0x69a1, 0x69a4,
    0x69a5, 0x69a9, 0x6a11, 0x6a16, 0x6a18, 0x6a41, 0x6a44, 0x6a49, 0x6a50, 0x6a55, 0x6a58, 0x6a5a, 0x6a64, 0x6a65, 0x6a69, 0x6a86,
    0x6a94, 0x6a98, 0x6a9a, 0x6aa6, 0x8000, 0x8002, 0x8008, 0x800a, 0x8020, 0x8022, 0x8028, 0x802a, 0x8045, 0x8050, 0x8051, 0x8054,
    0x8056, 0x8059, 0x8065, 0x8080, 0x8082, 0x8088, 0x808a, 0x8095, 0x80a0, 0x80a2, 0x80a8, 0x80aa, 0x8105, 0x8111, 0x8114, 0x8116,
    0x8119, 0x8125, 0x8141, 0x8144, 0x8149, 0x8150, 0x8152, 0x8155, 0x8156, 0x8158, 0x8159, 0x8164, 0x8166, 0x8169, 0x8185, 0x8189,
    0x8194, 0x8196, 0x8199, 0x81a5, 0x8200, 0x8202, 0x8208, 0x820a, 0x8215, 0x8220, 0x8222, 0x8228, 0x822a, 0x8251, 0x8254, 0x8259,
    0x8265, 0x8280, 0x8282, 0x8288, 0x828a, 0x8295, 0x82a0, 0x82a2, 0x82a8, 0x82aa, 0x8414, 0x8419, 0x8441, 0x8444, 0x8451, 0x8455,
    0x845a, 0x8461, 0x8464, 0x8469, 0x8494, 0x8499, 0x8501, 0x8509, 0x8512, 0x8515, 0x851a, 0x8526, 0x8529, 0x8540, 0x8541, 0x8545,
    0x8548, 0x8551, 0x8554, 0x8555, 0x8556, 0x8559, 0x855a, 0x8565, 0x8566, 0x8568, 0x856a, 0x8581, 0x8584, 0x8586, 0x8589, 0x8590,
    0x8592, 0x8595, 0x8598, 0x85a6, 0x8611, 0x8616, 0x8619, 0x8625, 0x8641, 0x8644, 0x8649, 0x864a, 0x8650, 0x8655, 0x8659, 0x865a,
    0x8661, 0x8666, 0x866a, 0x8685, 0x8691, 0x869a, 0x86a4, 0x8800, 0x8802, 0x8808, 0x880a, 0x8815, 0x8820, 0x8822, 0x8828, 0x882a,
    0x8841, 0x8845, 0x8851, 0x8854, 0x8859, 0x8865, 0x8869, 0x8880, 0x8882, 0x8888, 0x888a, 0x8895, 0x88a0, 0x88a2, 0x88a8, 0x88aa,
    0x8905, 0x8906, 0x8911, 0x8914, 0x8916, 0x8925, 0x8941, 0x8944, 0x8946, 0x8949, 0x8950, 0x8952, 0x8955, 0x895a, 0x8961, 0x8964,
    0x8985, 0x8996, 0x8999, 0x89a5, 0x8a00, 0x8a02, 0x8a08, 0x8a0a, 0x8a15, 0x8a20, 0x8a22, 0x8a28, 0x8a2a, 0x8a45, 0x8a51, 0x8a54,
    0x8a56, 0x8a80, 0x8a82, 0x8a88, 0x8a8a, 0x8a95, 0x8aa0, 0x8aa2, 0x8aa8, 0x8aaa, 0x9005, 0x9011, 0x9016, 0x9018, 0x9019, 0x9025,
    0x9041, 0x9046, 0x9049, 0x9055, 0x9058, 0x905a, 0x9069, 0x906a, 0x9085, 0x9091, 0x9094, 0x9096, 0x9099, 0x90a5, 0x9101, 0x9104,
    0x9106, 0x9109, 0x9110, 0x9115, 0x9118, 0x911a, 0x9121, 0x9124, 0x9126, 0x9129, 0x9140, 0x9145, 0x9150, 0x9151, 0x9154, 0x9155,
    0x9156, 0x9159, 0x9162, 0x9165, 0x9184, 0x9186, 0x9192, 0x9195, 0x9198, 0x91a1, 0x91a4, 0x91a6, 0x91a9, 0x9205, 0x9211, 0x9214,
    0x9219, 0x9225, 0x9244, 0x9246, 0x9249, 0x9250, 0x9252, 0x9255, 0x9258, 0x9266, 0x9269, 0x9285, 0x9294, 0x9296, 0x92a9, 0x9401,
    0x9404, 0x9406, 0x9410, 0x9415, 0x9418, 0x9426, 0x9440, 0x944a, 0x9451, 0x9454, 0x9455, 0x9456, 0x9458, 0x9459, 0x9460, 0x9461,
    0x9462, 0x9465, 0x9484, 0x9486, 0x9492, 0x9494, 0x9495, 0x9498, 0x94a1, 0x94a9, 0x9500, 0x9505, 0x9508, 0x950a, 0x9510, 0x9511,
    0x9514, 0x9515, 0x9516, 0x9519, 0x9521, 0x9525, 0x9529, 0x952a, 0x9541, 0x9544, 0x9545, 0x9546, 0x9549, 0x9550, 0x9551, 0x9552,
    0x9554, 0x9555, 0x9556, 0x9558, 0x9559, 0x955a, 0x9561, 0x9564, 0x9565, 0x9566, 0x9569, 0x9581, 0x9585, 0x9588, 0x9591, 0x9592,
    0x9594, 0x9595, 0x9596, 0x9599, 0x959a, 0x95a0, 0x95a2, 0x95a5, 0x95a8, 0x95aa, 0x9601, 0x9604, 0x9610, 0x9615, 0x9619, 0x9620,
    0x9626, 0x9629, 0x9645, 0x9648, 0x9649, 0x9651, 0x9652, 0x9655, 0x9656, 0x9659, 0x9665, 0x9668, 0x9682, 0x9684, 0x9689, 0x968a,
    0x9692, 0x9694, 0x9695, 0x96a4, 0x96a6, 0x96a9, 0x9805, 0x9816, 0x9819, 0x9825, 0x9841, 0x9846, 0x9850, 0x9852, 0x9855, 0x9856,
    0x985a, 0x9864, 0x9865, 0x9885, 0x9891, 0x9896, 0x9899, 0x98a5, 0x9904, 0x9906, 0x9909, 0x9910, 0x9912, 0x9915, 0x9918, 0x991a,
    0x9920, 0x9921, 0x9924, 0x9926, 0x9940, 0x9942, 0x9945, 0x9948, 0x994a, 0x9951, 0x9954, 0x9955, 0x9956, 0x9959, 0x9962, 0x9965,
    0x9966, 0x996a, 0x9981, 0x9984, 0x9990, 0x9992, 0x9995, 0x999a, 0x99a1, 0x99a6, 0x9a05, 0x9a15, 0x9a25, 0x9a44, 0x9a46, 0x9a49,
    0x9a50, 0x9a55, 0x9a58, 0x9a61, 0x9a85, 0x9a91, 0x9a94, 0x9a95, 0x9a96, 0xa000, 0xa002, 0xa008, 0xa00a, 0xa015, 0xa020, 0xa022,
    0xa028, 0xa02a, 0xa045, 0xa051, 0xa054, 0xa056, 0xa059, 0xa080, 0xa082, 0xa088, 0xa08a, 0xa095, 0xa0a0, 0xa0a2, 0xa0a8, 0xa0aa,
    0xa105, 0xa109, 0xa111, 0xa114, 0xa116, 0xa119, 0xa11a, 0xa146, 0xa149, 0xa151, 0xa155, 0xa158, 0xa15a, 0xa161, 0xa164, 0xa185,
    0xa190, 0xa192, 0xa196, 0xa199, 0xa202, 0xa208, 0xa20a, 0xa210, 0xa219, 0xa222, 0xa228, 0xa22a, 0xa245, 0xa251, 0xa256, 0xa259,
    0xa265, 0xa280, 0xa282, 0xa288, 0xa28a, 0xa295, 0xa2a0, 0xa2a2, 0xa2a8, 0xa2aa, 0xa419, 0xa425, 0xa441, 0xa444, 0xa450, 0xa454,
    0xa455, 0xa458, 0xa45a, 0xa461, 0xa465, 0xa466, 0xa468, 0xa469, 0xa485, 0xa506, 0xa509, 0xa510, 0xa512, 0xa515, 0xa518, 0xa526,
    0xa529, 0xa542, 0xa545, 0xa551, 0xa554, 0xa555, 0xa556, 0xa559, 0xa565, 0xa56a, 0xa581, 0xa584, 0xa585, 0xa586, 0xa589, 0xa592,
    0xa595, 0xa598, 0xa605, 0xa611, 0xa616, 0xa61a, 0xa621, 0xa625, 0xa644, 0xa646, 0xa64a, 0xa652, 0xa655, 0xa656, 0xa658, 0xa660,
    0xa662, 0xa686, 0xa690, 0xa695, 0xa696, 0xa699, 0xa6a1, 0xa6a4, 0xa6a6, 0xa800, 0xa802, 0xa808, 0xa80a, 0xa820, 0xa822, 0xa828,
    0xa82a, 0xa851, 0xa854, 0xa856, 0xa859, 0xa880, 0xa882, 0xa888, 0xa88a, 0xa895, 0xa8a0, 0xa8a2, 0xa8a8, 0xa8aa, 0xa905, 0xa914,
    0xa919, 0xa921, 0xa925, 0xa941, 0xa950, 0xa955, 0xa95a, 0xa961, 0xa966, 0xa969, 0xa990, 0xa996, 0xaa00, 0xaa02, 0xaa08, 0xaa0a,
    0xaa20, 0xaa22, 0xaa28, 0xaa2a, 0xaa51, 0xaa54, 0xaa56, 0xaa80, 0xaa82, 0xaa88, 0xaa8a, 0xaa95, 0xaaa0, 0xaaa2, 0xaaa8, 0xaaaa,
};
constexpr uint64_t k_iq1s_sum = 0x69564f615572510cull; // sum of ggml's uint64 entries, mod 2^64

// ---- Device helpers ----

__device__ __forceinline__ float half_to_f32(uint16_t h) {
    return __half2float(__ushort_as_half(h));
}

__device__ __forceinline__ uint16_t f32_to_half(float f) {
    return __half_as_ushort(__float2half_rn(f));
}

__device__ __forceinline__ float bf16_to_f32(uint16_t b) {
    return __uint_as_float(static_cast<uint32_t>(b) << 16);
}

// Branchless bit-exact ggml_ue4m3_to_fp32 across all 256 byte values (normals, subnormals e == 0, 0x00 and 0x7F -> 0),
// matching inkling2_types.h::ue4m3_to_f32 bit-for-bit (inspired by sunjeewa/amperegen's branchless FP8 scale decode).
__device__ __forceinline__ float ue4m3_to_f32_fast(uint32_t x) {
    const uint32_t b      = x & 0xffu;
    const uint32_t mag    = b & 0x7fu;
    const float    f_norm = __uint_as_float((mag << 20) + (119u << 23));
    const float    f_sub  = __uint_as_float(0x3c000000u | (mag << 20)) - (1.0f / 128.0f);
    const float    v      = (mag >= 8u) ? f_norm : f_sub;
    return (b == 0x7fu) ? 0.0f : v;
}

// Unpack 4 E2M1 nibbles (in the low 4 bits of each byte of v) into 4 exact floats equal to e2m1_value(nib) * 2^-15.
// Every E2M1 nibble (sign, mag in 0..7) maps bit-for-bit to FP16((sign << 15) | (mag << 9)) = e2m1_value * 2^-15
// (inspired by sunjeewa/amperegen's bitwise E2M1 -> FP16 unpack). Compiles to shift/mask + F2F/v_cvt_f32_f16 with zero
// branches on Volta (sm_70+), Pascal (sm_61), and RDNA2 HIP (gfx1030).
__device__ __forceinline__ void e2m1_unpack4_raw(uint32_t v, float & w0, float & w1, float & w2, float & w3) {
    const uint32_t raw02 = ((v << 12) & 0x80008000u) | ((v << 9) & 0x0e000e00u);
    const uint32_t raw13 = ((v << 4)  & 0x80008000u) | ((v << 1) & 0x0e000e00u);
    w0                   = half_to_f32(static_cast<uint16_t>(raw02));
    w1                   = half_to_f32(static_cast<uint16_t>(raw13));
    w2                   = half_to_f32(static_cast<uint16_t>(raw02 >> 16));
    w3                   = half_to_f32(static_cast<uint16_t>(raw13 >> 16));
}

__device__ __forceinline__ uint32_t ld16(const uint8_t * p) {
    return *reinterpret_cast<const uint16_t *>(p);
}

// 4 bytes at a 2-byte aligned address
__device__ __forceinline__ uint32_t ld32a2(const uint8_t * p) {
    const uint16_t * q = reinterpret_cast<const uint16_t *>(p);
    return static_cast<uint32_t>(q[0]) | (static_cast<uint32_t>(q[1]) << 16);
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, off);
    }
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, off));
    }
    return v;
}

// block-wide sums of N values, every thread gets them; s holds >= 32 * N floats; blockDim.x a multiple of 32
template <int N> __device__ __forceinline__ void block_sum_n(float (&v)[N], float * s) {
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
    const int32_t warp = static_cast<int32_t>(threadIdx.x >> 5);
    const int32_t nw   = static_cast<int32_t>(blockDim.x >> 5);
#pragma unroll
    for (int k = 0; k < N; ++k) {
        v[k] = warp_sum(v[k]);
    }
    __syncthreads(); // s may still be read by an earlier call
    if (lane == 0) {
#pragma unroll
        for (int k = 0; k < N; ++k) {
            s[warp * N + k] = v[k];
        }
    }
    __syncthreads();
#pragma unroll
    for (int k = 0; k < N; ++k) {
        float t = lane < nw ? s[lane * N + k] : 0.0f;
        v[k]    = warp_sum(t);
    }
}

__device__ __forceinline__ float block_sum(float v, float * s) {
    float a[1] = {v};
    block_sum_n<1>(a, s);
    return a[0];
}

__device__ __forceinline__ float sigmoidf(float x) {
    return 1.0f / (1.0f + expf(-x));
}

// ggml's ksigns_iq2xs[i]: i with bit 7 the parity of i
__device__ __forceinline__ uint32_t ksigns(uint32_t i) {
    return i | ((static_cast<uint32_t>(__popc(i)) & 1u) << 7);
}

// ---- Coherent P2P access (RDNA2/3/4 bypasses local caches; CUDA volatile) ----

__device__ __forceinline__ uint32_t p2p_load_u32(const uint32_t * p) {
#ifdef FNFL_HIP
    return fnfl_hip_load_u32_coherent(p);
#else
    uint32_t v;
    asm volatile("ld.volatile.global.u32 %0, [%1];" : "=r"(v) : "l"(p) : "memory");
    return v;
#endif
}

__device__ __forceinline__ void p2p_store_u32(uint32_t * p, uint32_t v) {
#ifdef FNFL_HIP
    fnfl_hip_store_u32_coherent(p, v);
#else
    asm volatile("st.volatile.global.u32 [%0], %1;" ::"l"(p), "r"(v) : "memory");
#endif
}

__device__ __forceinline__ float4 p2p_load_f4(const float4 * p) {
    uint4 v;
#ifdef FNFL_HIP
    v = fnfl_hip_load_u128_coherent(p);
#else
    asm volatile("ld.volatile.global.v4.u32 {%0, %1, %2, %3}, [%4];"
                 : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w)
                 : "l"(p)
                 : "memory");
#endif
    return make_float4(__uint_as_float(v.x), __uint_as_float(v.y), __uint_as_float(v.z), __uint_as_float(v.w));
}

__device__ __forceinline__ void p2p_store_f4(float4 * p, float4 val) {
#ifdef FNFL_HIP
    fnfl_hip_store_f4_coherent(p, val);
#else
    asm volatile("st.volatile.global.v4.f32 [%0], {%1, %2, %3, %4};" ::"l"(p), "f"(val.x), "f"(val.y), "f"(val.z),
                 "f"(val.w)
                 : "memory");
#endif
}

__device__ __forceinline__ void get_scale_min_k4(int32_t j, const uint8_t * q, uint32_t & d, uint32_t & m) {
    if (j < 4) {
        d = q[j] & 63u;
        m = q[j + 4] & 63u;
    } else {
        d = (q[j + 4] & 0xFu) | ((q[j - 4] >> 6) << 4);
        m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4);
    }
}

// ---- Sub-block decoders: the 32 weights [32 sb, 32 sb + 32) of a row, as F32 (ggml's dequantize_row_* values) ----

template <qfmt F>
__device__ __forceinline__ void dec32(const uint8_t * __restrict__ rw, int32_t sb, const uint8_t * __restrict__ grids,
                                      float (&w)[32]) {
    if constexpr (F == qfmt::f32) {
        const float4 * p = reinterpret_cast<const float4 *>(rw) + sb * 8;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const float4 v = p[i];
            w[4 * i]       = v.x;
            w[4 * i + 1]   = v.y;
            w[4 * i + 2]   = v.z;
            w[4 * i + 3]   = v.w;
        }
    } else if constexpr (F == qfmt::f16 || F == qfmt::bf16) {
        const uint4 * p = reinterpret_cast<const uint4 *>(rw) + sb * 4;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint4    v     = p[i];
            const uint32_t u[4]  = {v.x, v.y, v.z, v.w};
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const uint16_t lo = static_cast<uint16_t>(u[k] & 0xffffu);
                const uint16_t hi = static_cast<uint16_t>(u[k] >> 16);
                if constexpr (F == qfmt::f16) {
                    w[8 * i + 2 * k]     = half_to_f32(lo);
                    w[8 * i + 2 * k + 1] = half_to_f32(hi);
                } else {
                    w[8 * i + 2 * k]     = bf16_to_f32(lo);
                    w[8 * i + 2 * k + 1] = bf16_to_f32(hi);
                }
            }
        }
    } else if constexpr (F == qfmt::q8_0) {
        const uint8_t * b = rw + sb * 34;
        const float     d = half_to_f32(static_cast<uint16_t>(ld16(b)));
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const uint32_t u = ld16(b + 2 + 2 * i);
            w[2 * i]         = d * static_cast<float>(static_cast<int8_t>(u & 0xffu));
            w[2 * i + 1]     = d * static_cast<float>(static_cast<int8_t>(u >> 8));
        }
    } else if constexpr (F == qfmt::q4_0 || F == qfmt::iq4_nl) {
        const uint8_t * b = rw + sb * 18;
        const float     d = half_to_f32(static_cast<uint16_t>(ld16(b)));
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t u = ld16(b + 2 + 2 * i);
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                const uint32_t byte = (u >> (8 * k)) & 0xffu;
                if constexpr (F == qfmt::q4_0) {
                    w[2 * i + k]      = d * static_cast<float>(static_cast<int32_t>(byte & 0xFu) - 8);
                    w[16 + 2 * i + k] = d * static_cast<float>(static_cast<int32_t>(byte >> 4) - 8);
                } else {
                    w[2 * i + k]      = d * static_cast<float>(fn::iq4nl::val(byte & 0xFu));
                    w[16 + 2 * i + k] = d * static_cast<float>(fn::iq4nl::val(byte >> 4));
                }
            }
        }
    } else if constexpr (F == qfmt::q5_0) {
        // 22-byte blocks: 2-byte aligned only, so qh is read as two 16-bit halves
        const uint8_t * b  = rw + sb * k_q5_0_block;
        const float     d  = half_to_f32(static_cast<uint16_t>(ld16(b)));
        const uint32_t  qh = ld16(b + 2) | (ld16(b + 4) << 16);
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t u = ld16(b + 6 + 2 * i);
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                const int32_t  j    = 2 * i + k;
                const uint32_t byte = (u >> (8 * k)) & 0xffu;
                const int32_t  lo   = static_cast<int32_t>((byte & 0xFu) | (((qh >> j) & 1u) << 4)) - 16;
                const int32_t  hi   = static_cast<int32_t>((byte >> 4) | (((qh >> (j + 16)) & 1u) << 4)) - 16;
                w[j]                = d * static_cast<float>(lo);
                w[16 + j]           = d * static_cast<float>(hi);
            }
        }
    } else if constexpr (F == qfmt::q2_0) {
        const uint8_t * b = rw + (sb >> 1) * 18;
        const float     d = half_to_f32(static_cast<uint16_t>(ld16(b)));
        const uint8_t * q = b + 2 + 8 * (sb & 1);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t u = ld16(q + 2 * i); // weights 8i .. 8i + 7
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                w[8 * i + k] = d * static_cast<float>(static_cast<int32_t>((u >> (2 * k)) & 3u) - 1);
            }
        }
    } else if constexpr (F == qfmt::q4_k || F == qfmt::q5_k) {
        constexpr bool  q5 = F == qfmt::q5_k;
        const uint8_t * b  = rw + (sb >> 3) * (q5 ? 176 : 144);
        const int32_t   j  = sb & 7;
        const float     d    = half_to_f32(static_cast<uint16_t>(ld16(b)));
        const float     dmin = half_to_f32(static_cast<uint16_t>(ld16(b + 2)));
        uint32_t        sc, m;
        get_scale_min_k4(j, b + 4, sc, m);
        const float     d1 = d * static_cast<float>(sc);
        const float     m1 = dmin * static_cast<float>(m);
        const uint8_t * qs = b + (q5 ? 48 : 16) + 32 * (j >> 1);
        const int32_t   sh = (j & 1) ? 4 : 0;
#pragma unroll
        for (int i = 0; i < 16; ++i) {
            const uint32_t u = ld16(qs + 2 * i);
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                const int32_t l = 2 * i + k;
                uint32_t      q = ((u >> (8 * k)) >> sh) & 0xFu;
                if constexpr (q5) {
                    q |= ((static_cast<uint32_t>(b[16 + l]) >> j) & 1u) << 4;
                }
                w[l] = d1 * static_cast<float>(q) - m1;
            }
        }
    } else if constexpr (F == qfmt::q6_k) {
        const uint8_t * b  = rw + (sb >> 3) * 210;
        const int32_t   j  = sb & 7;
        const int32_t   n  = j >> 2, k = j & 3;
        const float     d  = half_to_f32(static_cast<uint16_t>(ld16(b + 208)));
        const uint8_t * ql = b + 64 * n + 32 * (k & 1);
        const uint8_t * qh = b + 128 + 32 * n;
        const int8_t *  sc = reinterpret_cast<const int8_t *>(b + 192) + 8 * n + 2 * k;
        const float     d0 = d * static_cast<float>(sc[0]);
        const float     d1 = d * static_cast<float>(sc[1]);
        const int32_t   sl = (k >= 2) ? 4 : 0;
#pragma unroll
        for (int l = 0; l < 32; ++l) {
            const int32_t q = static_cast<int32_t>(((ql[l] >> sl) & 0xFu) | (((qh[l] >> (2 * k)) & 3u) << 4)) - 32;
            w[l]            = (l < 16 ? d0 : d1) * static_cast<float>(q);
        }
    } else if constexpr (F == qfmt::iq4_xs) {
        const uint8_t * b    = rw + (sb >> 3) * 136;
        const int32_t   j    = sb & 7;
        const float     d    = half_to_f32(static_cast<uint16_t>(ld16(b)));
        const uint32_t  sh   = ld16(b + 2);
        const uint32_t  ls   = ((b[4 + (j >> 1)] >> (4 * (j & 1))) & 0xFu) | (((sh >> (2 * j)) & 3u) << 4);
        const float     dl   = d * static_cast<float>(static_cast<int32_t>(ls) - 32);
        const uint8_t * qs   = b + 8 + 16 * j;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            const uint32_t u = ld16(qs + 2 * i);
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                const uint32_t byte = (u >> (8 * k)) & 0xffu;
                w[2 * i + k]        = dl * static_cast<float>(fn::iq4nl::val(byte & 0xFu));
                w[16 + 2 * i + k]   = dl * static_cast<float>(fn::iq4nl::val(byte >> 4));
            }
        }
    } else if constexpr (F == qfmt::iq3_s) {
        const uint32_t * grid = reinterpret_cast<const uint32_t *>(grids + k_grid_iq3s);
        const uint8_t *  b    = rw + (sb >> 3) * 110;
        const int32_t    j    = sb & 7;
        const float      d    = half_to_f32(static_cast<uint16_t>(ld16(b)));
        const float      db   = d * static_cast<float>(1 + 2 * ((b[106 + (j >> 1)] >> (4 * (j & 1))) & 0xF));
        const uint8_t *  qs   = b + 2 + 8 * j;
        const uint32_t   qh   = b[66 + j];
        const uint8_t *  sg   = b + 74 + 4 * j;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t i1 = qs[2 * l] | ((qh << (8 - 2 * l)) & 256u);
            const uint32_t i2 = qs[2 * l + 1] | ((qh << (7 - 2 * l)) & 256u);
            const uint32_t g1 = grid[i1], g2 = grid[i2];
            const uint32_t s  = sg[l];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float v1   = static_cast<float>((g1 >> (8 * k)) & 0xffu);
                const float v2   = static_cast<float>((g2 >> (8 * k)) & 0xffu);
                w[8 * l + k]     = db * ((s >> k) & 1u ? -v1 : v1);
                w[8 * l + 4 + k] = db * ((s >> (4 + k)) & 1u ? -v2 : v2);
            }
        }
    } else if constexpr (F == qfmt::iq3_xxs) {
        const uint32_t * grid = reinterpret_cast<const uint32_t *>(grids + k_grid_iq3xxs);
        const uint8_t *  b    = rw + (sb >> 3) * 98;
        const int32_t    j    = sb & 7;
        const float      d    = half_to_f32(static_cast<uint16_t>(ld16(b)));
        const uint32_t   aux  = ld32a2(b + 66 + 4 * j);
        const float      db   = d * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
        const uint8_t *  qs   = b + 2 + 8 * j;
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint32_t s  = ksigns((aux >> (7 * l)) & 127u);
            const uint32_t g1 = grid[qs[2 * l]], g2 = grid[qs[2 * l + 1]];
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                const float v1   = static_cast<float>((g1 >> (8 * k)) & 0xffu);
                const float v2   = static_cast<float>((g2 >> (8 * k)) & 0xffu);
                w[8 * l + k]     = db * ((s >> k) & 1u ? -v1 : v1);
                w[8 * l + 4 + k] = db * ((s >> (4 + k)) & 1u ? -v2 : v2);
            }
        }
    } else if constexpr (F == qfmt::iq2_xxs || F == qfmt::iq2_xs || F == qfmt::iq2_s) {
        constexpr int32_t bb = F == qfmt::iq2_xxs ? 66 : F == qfmt::iq2_xs ? 74 : 82;
        const uint8_t *   b  = rw + (sb >> 3) * bb;
        const int32_t     j  = sb & 7;
        const float       d  = half_to_f32(static_cast<uint16_t>(ld16(b)));
        uint64_t          g[4];
        uint32_t          s[4];
        float             db[2];
        if constexpr (F == qfmt::iq2_xxs) {
            const uint64_t * grid = reinterpret_cast<const uint64_t *>(grids + k_grid_iq2xxs);
            const uint32_t   a0   = ld32a2(b + 2 + 8 * j);
            const uint32_t   a1   = ld32a2(b + 6 + 8 * j);
            db[0] = db[1] = d * (0.5f + static_cast<float>(a1 >> 28)) * 0.25f;
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                g[l] = grid[(a0 >> (8 * l)) & 0xffu];
                s[l] = ksigns((a1 >> (7 * l)) & 127u);
            }
        } else if constexpr (F == qfmt::iq2_xs) {
            const uint64_t * grid = reinterpret_cast<const uint64_t *>(grids + k_grid_iq2xs);
            const uint32_t   sc   = b[66 + j];
            db[0] = d * (0.5f + static_cast<float>(sc & 0xFu)) * 0.25f;
            db[1] = d * (0.5f + static_cast<float>(sc >> 4)) * 0.25f;
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint32_t q = ld16(b + 2 + 2 * (4 * j + l));
                g[l]             = grid[q & 511u];
                s[l]             = ksigns(q >> 9);
            }
        } else {
            const uint64_t * grid = reinterpret_cast<const uint64_t *>(grids + k_grid_iq2s);
            const uint32_t   sc   = b[74 + j];
            const uint32_t   qh   = b[66 + j];
            db[0] = d * (0.5f + static_cast<float>(sc & 0xFu)) * 0.25f;
            db[1] = d * (0.5f + static_cast<float>(sc >> 4)) * 0.25f;
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                const uint32_t idx = b[2 + 4 * j + l] | ((qh << (8 - 2 * l)) & 0x300u);
                g[l]               = grid[idx];
                s[l]               = b[2 + 32 + 4 * j + l];
            }
        }
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const float dl = db[l >> 1];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float v = static_cast<float>(static_cast<uint32_t>(g[l] >> (8 * k)) & 0xffu);
                w[8 * l + k]  = dl * ((s[l] >> k) & 1u ? -v : v);
            }
        }
    } else if constexpr (F == qfmt::iq1_s || F == qfmt::iq1_m) {
        const uint64_t * grid = reinterpret_cast<const uint64_t *>(grids + k_grid_iq1s);
        const int32_t    j    = sb & 7;
        uint32_t         idx[4];
        float            dl[4], delta[4];
        if constexpr (F == qfmt::iq1_s) {
            const uint8_t * b  = rw + (sb >> 3) * 50;
            const float     d  = half_to_f32(static_cast<uint16_t>(ld16(b)));
            const uint32_t  qh = ld16(b + 34 + 2 * j);
            const float     dd = d * static_cast<float>(2 * ((qh >> 12) & 7u) + 1);
            const float     de = (qh & 0x8000u) ? -0.125f : 0.125f;
#pragma unroll
            for (int l = 0; l < 4; ++l) {
                idx[l]   = b[2 + 4 * j + l] | (((qh >> (3 * l)) & 7u) << 8);
                dl[l]    = dd;
                delta[l] = de;
            }
        } else {
            const uint8_t * b    = rw + (sb >> 3) * 56;
            const uint32_t  s0   = ld16(b + 48), s1 = ld16(b + 50), s2 = ld16(b + 52), s3 = ld16(b + 54);
            const uint32_t  du   = (s0 >> 12) | ((s1 >> 8) & 0x00f0u) | ((s2 >> 4) & 0x0f00u) | (s3 & 0xf000u);
            const float     d    = half_to_f32(static_cast<uint16_t>(du));
            const uint32_t  sc   = ld16(b + 48 + 2 * (j >> 1));
            const float     dl1  = d * static_cast<float>(2 * ((sc >> (6 * (j & 1))) & 7u) + 1);
            const float     dl2  = d * static_cast<float>(2 * ((sc >> (6 * (j & 1) + 3)) & 7u) + 1);
            const uint8_t * qs   = b + 4 * j;
            const uint32_t  h0   = b[32 + 2 * j], h1 = b[33 + 2 * j];
            idx[0]   = qs[0] | ((h0 << 8) & 0x700u);
            idx[1]   = qs[1] | ((h0 << 4) & 0x700u);
            idx[2]   = qs[2] | ((h1 << 8) & 0x700u);
            idx[3]   = qs[3] | ((h1 << 4) & 0x700u);
            delta[0] = (h0 & 0x08u) ? -0.125f : 0.125f;
            delta[1] = (h0 & 0x80u) ? -0.125f : 0.125f;
            delta[2] = (h1 & 0x08u) ? -0.125f : 0.125f;
            delta[3] = (h1 & 0x80u) ? -0.125f : 0.125f;
            dl[0] = dl[1] = dl1;
            dl[2] = dl[3] = dl2;
        }
#pragma unroll
        for (int l = 0; l < 4; ++l) {
            const uint64_t g = grid[idx[l]];
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                const float v = static_cast<float>(static_cast<int8_t>((g >> (8 * k)) & 0xffu));
                w[8 * l + k]  = dl[l] * (v + delta[l]);
            }
        }
    } else if constexpr (F == qfmt::nvfp4) {
        // half sb & 1 of block sb >> 1: sub-blocks 2h (weights 0..15) and 2h + 1 (16..31), codes qs[16h .. 16h + 16)
        const uint8_t * b   = rw + (sb >> 1) * k_nvfp4_block;
        const int32_t   h   = sb & 1;
        const float     d0s = ue4m3_to_f32_fast(b[2 * h]) * 32768.0f;
        const float     d1s = ue4m3_to_f32_fast(b[2 * h + 1]) * 32768.0f;
        const uint8_t * q   = b + 4 + 16 * h; // 4-byte aligned (blocks of 36 bytes, rows of whole blocks)
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t u  = *reinterpret_cast<const uint32_t *>(q + 4 * i);
            const float    ds = (i < 2) ? d0s : d1s;
            const int32_t  o  = 16 * (i >> 1) + 4 * (i & 1);
            float          lo[4], hi[4];
            e2m1_unpack4_raw(u, lo[0], lo[1], lo[2], lo[3]);
            e2m1_unpack4_raw(u >> 4, hi[0], hi[1], hi[2], hi[3]);
#pragma unroll
            for (int k = 0; k < 4; ++k) {
                // fmaf(..., 0.0f) normalizes -0.0f (code 8) to +0.0f, matching ggml_dequantize_row_nvfp4 bit-for-bit
                w[o + k]     = fmaf(lo[k], ds, 0.0f);
                w[o + 8 + k] = fmaf(hi[k], ds, 0.0f);
            }
        }
    } else {
#pragma unroll
        for (int i = 0; i < 32; ++i) {
            w[i] = 0.0f;
        }
    }
}

// ---- Quarter decoders: lane t (0..3) of a sub-block's 4 lanes gets the 8 weights [32 sb + 8 t, 32 sb + 8 t + 8),
// bit for bit dec32<F>'s w[8 t .. 8 t + 8) (the same expressions), with no 32-float array. Loads stay coalesced: the 4
// lanes of a sub-block read adjacent bytes, and the warp's 8 sub-blocks a K-quant / IQ super-block are one block ----

// kvalues_iq4nl[nib] via register-packed ALU lookup (avoids divergent __constant__ serialization)
__device__ __forceinline__ int32_t iq4nl_value(uint32_t nib) {
    return fn::iq4nl::val(nib);
}

// the IQ grid tables through the read-only data cache
__device__ __forceinline__ uint32_t grid32(const uint8_t * __restrict__ grids, int32_t off, uint32_t i) {
    return __ldg(reinterpret_cast<const unsigned int *>(grids + off) + i);
}

__device__ __forceinline__ uint64_t grid64(const uint8_t * __restrict__ grids, int32_t off, uint32_t i) {
    return __ldg(reinterpret_cast<const unsigned long long *>(grids + off) + i);
}

// 4 bytes at a 4-byte aligned address: the blocks of 144 (Q4_K), 176 (Q5_K), 136 (IQ4_XS) and 36 (NVFP4) bytes in
// rows of whole blocks from 256-byte aligned allocations
__device__ __forceinline__ uint32_t ld32a4(const uint8_t * p) {
    return *reinterpret_cast<const uint32_t *>(p);
}

// 8 grid-signed values: w[k] = dl * (bit k of s ? -v : v), v byte k of g (IQ2 / IQ3 layouts)
__device__ __forceinline__ void signed8(uint64_t g, uint32_t s, float dl, float (&w)[8]) {
#pragma unroll
    for (int k = 0; k < 8; ++k) {
        const float v = static_cast<float>(static_cast<uint32_t>(g >> (8 * k)) & 0xffu);
        w[k]          = dl * ((s >> k) & 1u ? -v : v);
    }
}

template <qfmt F>
__device__ __forceinline__ void dec8(const uint8_t * __restrict__ rw, int32_t sb, int32_t t,
                                     const uint8_t * __restrict__ grids, float (&w)[8]) {
    if constexpr (F == qfmt::f32) {
        const float4 * p  = reinterpret_cast<const float4 *>(rw) + sb * 8 + 2 * t;
        const float4   v0 = p[0];
        const float4   v1 = p[1];
        w[0] = v0.x; w[1] = v0.y; w[2] = v0.z; w[3] = v0.w;
        w[4] = v1.x; w[5] = v1.y; w[6] = v1.z; w[7] = v1.w;
    } else if constexpr (F == qfmt::f16 || F == qfmt::bf16) {
        const uint4    v    = reinterpret_cast<const uint4 *>(rw)[sb * 4 + t];
        const uint32_t u[4] = {v.x, v.y, v.z, v.w};
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const uint16_t lo = static_cast<uint16_t>(u[k] & 0xffffu);
            const uint16_t hi = static_cast<uint16_t>(u[k] >> 16);
            if constexpr (F == qfmt::f16) {
                w[2 * k]     = half_to_f32(lo);
                w[2 * k + 1] = half_to_f32(hi);
            } else {
                w[2 * k]     = bf16_to_f32(lo);
                w[2 * k + 1] = bf16_to_f32(hi);
            }
        }
    } else if constexpr (F == qfmt::q8_0) {
        const uint8_t * b = rw + sb * 34;
        const float     d = half_to_f32(static_cast<uint16_t>(ld16(b)));
        const uint8_t * q = b + 2 + 8 * t;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t u = ld16(q + 2 * i);
            w[2 * i]         = d * static_cast<float>(static_cast<int8_t>(u & 0xffu));
            w[2 * i + 1]     = d * static_cast<float>(static_cast<int8_t>(u >> 8));
        }
    } else if constexpr (F == qfmt::q4_0 || F == qfmt::iq4_nl) {
        // lanes 0, 1: the low nibbles of qs[8 t ..], lanes 2, 3: the high nibbles of qs[8 (t - 2) ..]
        const uint8_t * b  = rw + sb * 18;
        const float     d  = half_to_f32(static_cast<uint16_t>(ld16(b)));
        const uint8_t * q  = b + 2 + 8 * (t & 1);
        const int32_t   sh = 4 * (t >> 1);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t u = ld16(q + 2 * i) >> sh;
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                const uint32_t nib = (u >> (8 * k)) & 0xFu;
                if constexpr (F == qfmt::q4_0) {
                    w[2 * i + k] = d * static_cast<float>(static_cast<int32_t>(nib) - 8);
                } else {
                    w[2 * i + k] = d * static_cast<float>(iq4nl_value(nib));
                }
            }
        }
    } else if constexpr (F == qfmt::q5_0) {
        // Q4_0's lane layout (weights 8 t .. 8 t + 7) plus their 5th bits, byte t of qh
        const uint8_t * b  = rw + sb * k_q5_0_block;
        const float     d  = half_to_f32(static_cast<uint16_t>(ld16(b)));
        const uint32_t  h  = b[2 + t];
        const uint8_t * q  = b + 6 + 8 * (t & 1);
        const int32_t   sh = 4 * (t >> 1);
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t u = ld16(q + 2 * i) >> sh;
#pragma unroll
            for (int k = 0; k < 2; ++k) {
                const int32_t  idx  = 2 * i + k;
                const uint32_t code = ((u >> (8 * k)) & 0xFu) | (((h >> idx) & 1u) << 4);
                w[idx]              = d * static_cast<float>(static_cast<int32_t>(code) - 16);
            }
        }
    } else if constexpr (F == qfmt::q2_0) {
        const uint8_t * b = rw + (sb >> 1) * 18;
        const float     d = half_to_f32(static_cast<uint16_t>(ld16(b)));
        const uint32_t  u = ld16(b + 2 + 8 * (sb & 1) + 2 * t);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            w[k] = d * static_cast<float>(static_cast<int32_t>((u >> (2 * k)) & 3u) - 1);
        }
    } else if constexpr (F == qfmt::q4_k || F == qfmt::q5_k) {
        constexpr bool  q5   = F == qfmt::q5_k;
        const uint8_t * b    = rw + (sb >> 3) * (q5 ? 176 : 144);
        const int32_t   j    = sb & 7;
        const float     d    = half_to_f32(static_cast<uint16_t>(ld16(b)));
        const float     dmin = half_to_f32(static_cast<uint16_t>(ld16(b + 2)));
        uint32_t        sc, m;
        get_scale_min_k4(j, b + 4, sc, m);
        const float     d1 = d * static_cast<float>(sc);
        const float     m1 = dmin * static_cast<float>(m);
        const uint8_t * qs = b + (q5 ? 48 : 16) + 32 * (j >> 1) + 8 * t;
        const int32_t   sh = (j & 1) ? 4 : 0;
        const uint32_t  u[2] = {ld32a4(qs), ld32a4(qs + 4)};
        uint32_t        h[2] = {0u, 0u};
        if constexpr (q5) {
            h[0] = ld32a4(b + 16 + 8 * t) >> j;
            h[1] = ld32a4(b + 20 + 8 * t) >> j;
        }
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            uint32_t q = (u[k >> 2] >> (8 * (k & 3) + sh)) & 0xFu;
            if constexpr (q5) {
                q |= ((h[k >> 2] >> (8 * (k & 3))) & 1u) << 4;
            }
            w[k] = d1 * static_cast<float>(q) - m1;
        }
    } else if constexpr (F == qfmt::q6_k) {
        const uint8_t * b  = rw + (sb >> 3) * 210;
        const int32_t   j  = sb & 7;
        const int32_t   n  = j >> 2, k = j & 3;
        const float     d  = half_to_f32(static_cast<uint16_t>(ld16(b + 208)));
        const uint8_t * ql = b + 64 * n + 32 * (k & 1) + 8 * t;
        const uint8_t * qh = b + 128 + 32 * n + 8 * t;
        const int8_t *  sc = reinterpret_cast<const int8_t *>(b + 192) + 8 * n + 2 * k;
        const float     dl = d * static_cast<float>(sc[t >> 1]); // weights < 16: sc[0], else sc[1]
        const int32_t   sl = (k >= 2) ? 4 : 0;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint32_t ul = ld16(ql + 2 * i) >> sl;
            const uint32_t uh = ld16(qh + 2 * i) >> (2 * k);
#pragma unroll
            for (int e = 0; e < 2; ++e) {
                const int32_t q = static_cast<int32_t>(((ul >> (8 * e)) & 0xFu) | (((uh >> (8 * e)) & 3u) << 4)) - 32;
                w[2 * i + e]    = dl * static_cast<float>(q);
            }
        }
    } else if constexpr (F == qfmt::iq4_xs) {
        const uint8_t * b  = rw + (sb >> 3) * 136;
        const int32_t   j  = sb & 7;
        const float     d  = half_to_f32(static_cast<uint16_t>(ld16(b)));
        const uint32_t  sh = ld16(b + 2);
        const uint32_t  ls = ((b[4 + (j >> 1)] >> (4 * (j & 1))) & 0xFu) | (((sh >> (2 * j)) & 3u) << 4);
        const float     dl = d * static_cast<float>(static_cast<int32_t>(ls) - 32);
        const uint8_t * qs = b + 8 + 16 * j + 8 * (t & 1);
        const int32_t   ns = 4 * (t >> 1);
        const uint32_t  u[2] = {ld32a4(qs) >> ns, ld32a4(qs + 4) >> ns};
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            w[k] = dl * static_cast<float>(iq4nl_value((u[k >> 2] >> (8 * (k & 3))) & 0xFu));
        }
    } else if constexpr (F == qfmt::iq3_s) {
        // lane t: grid pair l = t (qs[2 t], qs[2 t + 1]) with the signs sg[t]
        const uint8_t * b  = rw + (sb >> 3) * 110;
        const int32_t   j  = sb & 7;
        const float     d  = half_to_f32(static_cast<uint16_t>(ld16(b)));
        const float     db = d * static_cast<float>(1 + 2 * ((b[106 + (j >> 1)] >> (4 * (j & 1))) & 0xF));
        const uint32_t  qq = ld16(b + 2 + 8 * j + 2 * t);
        const uint32_t  qh = b[66 + j];
        const uint32_t  i1 = (qq & 0xffu) | ((qh << (8 - 2 * t)) & 256u);
        const uint32_t  i2 = (qq >> 8) | ((qh << (7 - 2 * t)) & 256u);
        const uint64_t  g  = static_cast<uint64_t>(grid32(grids, k_grid_iq3s, i1)) |
                            (static_cast<uint64_t>(grid32(grids, k_grid_iq3s, i2)) << 32);
        signed8(g, b[74 + 4 * j + t], db, w);
    } else if constexpr (F == qfmt::iq3_xxs) {
        const uint8_t * b   = rw + (sb >> 3) * 98;
        const int32_t   j   = sb & 7;
        const float     d   = half_to_f32(static_cast<uint16_t>(ld16(b)));
        const uint32_t  aux = ld32a2(b + 66 + 4 * j);
        const float     db  = d * (0.5f + static_cast<float>(aux >> 28)) * 0.5f;
        const uint32_t  qq  = ld16(b + 2 + 8 * j + 2 * t);
        const uint64_t  g   = static_cast<uint64_t>(grid32(grids, k_grid_iq3xxs, qq & 0xffu)) |
                            (static_cast<uint64_t>(grid32(grids, k_grid_iq3xxs, qq >> 8)) << 32);
        signed8(g, ksigns((aux >> (7 * t)) & 127u), db, w);
    } else if constexpr (F == qfmt::iq2_xxs) {
        const uint8_t * b  = rw + (sb >> 3) * 66;
        const int32_t   j  = sb & 7;
        const float     d  = half_to_f32(static_cast<uint16_t>(ld16(b)));
        const uint32_t  a1 = ld32a2(b + 6 + 8 * j);
        const float     db = d * (0.5f + static_cast<float>(a1 >> 28)) * 0.25f;
        signed8(grid64(grids, k_grid_iq2xxs, b[2 + 8 * j + t]), ksigns((a1 >> (7 * t)) & 127u), db, w);
    } else if constexpr (F == qfmt::iq2_xs) {
        const uint8_t * b  = rw + (sb >> 3) * 74;
        const int32_t   j  = sb & 7;
        const float     d  = half_to_f32(static_cast<uint16_t>(ld16(b)));
        const uint32_t  sc = b[66 + j];
        const float     db = d * (0.5f + static_cast<float>((sc >> (4 * (t >> 1))) & 0xFu)) * 0.25f;
        const uint32_t  q  = ld16(b + 2 + 2 * (4 * j + t));
        signed8(grid64(grids, k_grid_iq2xs, q & 511u), ksigns(q >> 9), db, w);
    } else if constexpr (F == qfmt::iq2_s) {
        const uint8_t * b   = rw + (sb >> 3) * 82;
        const int32_t   j   = sb & 7;
        const float     d   = half_to_f32(static_cast<uint16_t>(ld16(b)));
        const uint32_t  sc  = b[74 + j];
        const uint32_t  qh  = b[66 + j];
        const float     db  = d * (0.5f + static_cast<float>((sc >> (4 * (t >> 1))) & 0xFu)) * 0.25f;
        const uint32_t  idx = b[2 + 4 * j + t] | ((qh << (8 - 2 * t)) & 0x300u);
        signed8(grid64(grids, k_grid_iq2s, idx), b[34 + 4 * j + t], db, w);
    } else if constexpr (F == qfmt::iq1_s || F == qfmt::iq1_m) {
        const int32_t j = sb & 7;
        uint32_t      idx;
        float         dl, delta;
        if constexpr (F == qfmt::iq1_s) {
            const uint8_t * b  = rw + (sb >> 3) * 50;
            const float     d  = half_to_f32(static_cast<uint16_t>(ld16(b)));
            const uint32_t  qh = ld16(b + 34 + 2 * j);
            dl    = d * static_cast<float>(2 * ((qh >> 12) & 7u) + 1);
            delta = (qh & 0x8000u) ? -0.125f : 0.125f;
            idx   = b[2 + 4 * j + t] | (((qh >> (3 * t)) & 7u) << 8);
        } else {
            const uint8_t * b  = rw + (sb >> 3) * 56;
            const uint32_t  s0 = ld16(b + 48), s1 = ld16(b + 50), s2 = ld16(b + 52), s3 = ld16(b + 54);
            const uint32_t  du = (s0 >> 12) | ((s1 >> 8) & 0x00f0u) | ((s2 >> 4) & 0x0f00u) | (s3 & 0xf000u);
            const float     d  = half_to_f32(static_cast<uint16_t>(du));
            const uint32_t  sc = ld16(b + 48 + 2 * (j >> 1));
            const uint32_t  h  = b[32 + 2 * j + (t >> 1)];
            dl    = d * static_cast<float>(2 * ((sc >> (6 * (j & 1) + 3 * (t >> 1))) & 7u) + 1);
            delta = (h & (0x08u << (4 * (t & 1)))) ? -0.125f : 0.125f;
            idx   = b[4 * j + t] | ((h << (8 - 4 * (t & 1))) & 0x700u);
        }
        const uint64_t g = grid64(grids, k_grid_iq1s, idx);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            const float v = static_cast<float>(static_cast<int8_t>((g >> (8 * k)) & 0xffu));
            w[k]          = dl * (v + delta);
        }
    } else if constexpr (F == qfmt::nvfp4) {
        // half sb & 1 of block sb >> 1; lane t: 16-weight sub-block t >> 1, the low (t even) or high nibbles of its
        // 8 code bytes (4-byte aligned: blocks of 36 bytes, rows of whole blocks)
        const uint8_t * b   = rw + (sb >> 1) * k_nvfp4_block;
        const int32_t   h   = sb & 1;
        const int32_t   sub = t >> 1;
        const float     ds  = ue4m3_to_f32_fast(b[2 * h + sub]) * 32768.0f;
        const uint8_t * q   = b + 4 + 16 * h + 8 * sub;
        const int32_t   sh  = 4 * (t & 1);
        float           r[8];
        e2m1_unpack4_raw(ld32a4(q) >> sh, r[0], r[1], r[2], r[3]);
        e2m1_unpack4_raw(ld32a4(q + 4) >> sh, r[4], r[5], r[6], r[7]);
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            w[k] = fmaf(r[k], ds, 0.0f);
        }
    } else {
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            w[k] = 0.0f;
        }
    }
}

template <class Fn> bool with_fmt(qfmt f, Fn && fn) {
    switch (f) {
        case qfmt::f32:     fn(std::integral_constant<qfmt, qfmt::f32>{}); return true;
        case qfmt::f16:     fn(std::integral_constant<qfmt, qfmt::f16>{}); return true;
        case qfmt::bf16:    fn(std::integral_constant<qfmt, qfmt::bf16>{}); return true;
        case qfmt::q4_0:    fn(std::integral_constant<qfmt, qfmt::q4_0>{}); return true;
        case qfmt::q5_0:    fn(std::integral_constant<qfmt, qfmt::q5_0>{}); return true;
        case qfmt::q8_0:    fn(std::integral_constant<qfmt, qfmt::q8_0>{}); return true;
        case qfmt::q2_0:    fn(std::integral_constant<qfmt, qfmt::q2_0>{}); return true;
        case qfmt::q4_k:    fn(std::integral_constant<qfmt, qfmt::q4_k>{}); return true;
        case qfmt::q5_k:    fn(std::integral_constant<qfmt, qfmt::q5_k>{}); return true;
        case qfmt::q6_k:    fn(std::integral_constant<qfmt, qfmt::q6_k>{}); return true;
        case qfmt::iq4_nl:  fn(std::integral_constant<qfmt, qfmt::iq4_nl>{}); return true;
        case qfmt::iq4_xs:  fn(std::integral_constant<qfmt, qfmt::iq4_xs>{}); return true;
        case qfmt::iq3_s:   fn(std::integral_constant<qfmt, qfmt::iq3_s>{}); return true;
        case qfmt::iq3_xxs: fn(std::integral_constant<qfmt, qfmt::iq3_xxs>{}); return true;
        case qfmt::iq2_xxs: fn(std::integral_constant<qfmt, qfmt::iq2_xxs>{}); return true;
        case qfmt::iq2_xs:  fn(std::integral_constant<qfmt, qfmt::iq2_xs>{}); return true;
        case qfmt::iq2_s:   fn(std::integral_constant<qfmt, qfmt::iq2_s>{}); return true;
        case qfmt::iq1_s:   fn(std::integral_constant<qfmt, qfmt::iq1_s>{}); return true;
        case qfmt::iq1_m:   fn(std::integral_constant<qfmt, qfmt::iq1_m>{}); return true;
        case qfmt::nvfp4:   fn(std::integral_constant<qfmt, qfmt::nvfp4>{}); return true;
        default:            return false;
    }
}

template <class Fn> void with_nb(int32_t nb, Fn && fn) {
    if (nb <= 1) {
        fn(std::integral_constant<int, 1>{});
    } else if (nb <= 2) {
        fn(std::integral_constant<int, 2>{});
    } else if (nb <= 4) {
        fn(std::integral_constant<int, 4>{});
    } else {
        fn(std::integral_constant<int, 8>{});
    }
}

// ---- The GEMV core: 8 warps a block, one weight row a warp; every format 4 lanes a 32-weight sub-block: lane
// (g, t) = (lane >> 2, lane & 3) decodes the 8 weights [8 t, 8 t + 8) of sub-blocks g, g + 8, ... (dec8, no 32-float
// array) and keeps one partial sum, the row's sum the warp's butterfly of them. Every NB (1, 2, 4, 8) reads x directly
// from global memory via two 128-bit float4 loads a lane (adjacent lanes adjacent 32 bytes; L1 / L2-resident: <= 72 KiB
// for decode/verify), with zero shared memory and zero block barriers. Each sub-block quarter's 8 FMAs start from 0
// and are added to the lane's sum in K order, the same lanes and order for every NB and every x row, so every path
// gives the bitwise same row sums ----

constexpr int32_t k_gv_threads = 256;
constexpr int32_t k_gv_rows    = k_gv_threads / 32;

// lane t's quarter of sub-block sb against n <= NB rows of x via row_ptr(b, sb) -> const float4 * to row b's
// sub-block sb
template <qfmt F, int NB, class RowPtr>
__device__ __forceinline__ void gv_quarter(const uint8_t * wr, int32_t sb, int32_t t, int32_t n,
                                           const uint8_t * grids, RowPtr && row_ptr, float (&acc)[NB]) {
    if constexpr (F == qfmt::nvfp4) {
        // Bitwise E2M1 -> FP16 unpack with the sub-block scale hoisted outside the 8-element dot product:
        // avoids 8 per-weight multiplies, stays on exact unquantized F32 activations, and is bitwise batch-invariant.
        const uint8_t * b   = wr + (sb >> 1) * k_nvfp4_block;
        const int32_t   h   = sb & 1;
        const int32_t   sub = t >> 1;
        const float     ds  = ue4m3_to_f32_fast(b[2 * h + sub]) * 32768.0f;
        const uint8_t * q   = b + 4 + 16 * h + 8 * sub;
        const int32_t   sh  = 4 * (t & 1);
        float           w[8];
        e2m1_unpack4_raw(ld32a4(q) >> sh, w[0], w[1], w[2], w[3]);
        e2m1_unpack4_raw(ld32a4(q + 4) >> sh, w[4], w[5], w[6], w[7]);
#pragma unroll
        for (int b_i = 0; b_i < NB; ++b_i) {
            if (b_i >= n) {
                break;
            }
            const float4 * xp = row_ptr(b_i, sb) + 2 * t;
            const float4   v0 = xp[0];
            const float4   v1 = xp[1];
            float          s  = fmaf(w[0], v0.x, 0.0f);
            s                 = fmaf(w[1], v0.y, s);
            s                 = fmaf(w[2], v0.z, s);
            s                 = fmaf(w[3], v0.w, s);
            s                 = fmaf(w[4], v1.x, s);
            s                 = fmaf(w[5], v1.y, s);
            s                 = fmaf(w[6], v1.z, s);
            s                 = fmaf(w[7], v1.w, s);
            acc[b_i]          = fmaf(s, ds, acc[b_i]);
        }
        return;
    }
    float w[8];
    dec8<F>(wr, sb, t, grids, w);
#pragma unroll
    for (int b = 0; b < NB; ++b) {
        if (b >= n) {
            break;
        }
        const float4 * xp = row_ptr(b, sb) + 2 * t;
        const float4   v0 = xp[0];
        const float4   v1 = xp[1];
        float          s  = fmaf(w[0], v0.x, 0.0f);
        s                 = fmaf(w[1], v0.y, s);
        s                 = fmaf(w[2], v0.z, s);
        s                 = fmaf(w[3], v0.w, s);
        s                 = fmaf(w[4], v1.x, s);
        s                 = fmaf(w[5], v1.y, s);
        s                 = fmaf(w[6], v1.z, s);
        s                 = fmaf(w[7], v1.w, s);
        acc[b] += s;
    }
}

// one row of W (and of W2 when PAIR) against n <= NB rows of x: acc0 (acc1) the warp's full sums on every lane
template <qfmt F, int NB, bool PAIR, class RowPtr>
__device__ __forceinline__ void gv_rows(const uint8_t * w0, const uint8_t * w1, bool row_ok, int32_t K, int32_t n,
                                        RowPtr && row_ptr, const uint8_t * grids, float (&acc0)[NB],
                                        float (&acc1)[NB]) {
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
#pragma unroll
    for (int b = 0; b < NB; ++b) {
        acc0[b] = 0.0f;
        acc1[b] = 0.0f;
    }
    if (row_ok) {
        const int32_t nsb = K >> 5;
        const int32_t g   = lane >> 2;
        const int32_t t   = lane & 3;
        for (int32_t sb = g; sb < nsb; sb += 8) {
            gv_quarter<F, NB>(w0, sb, t, n, grids, row_ptr, acc0);
            if constexpr (PAIR) {
                gv_quarter<F, NB>(w1, sb, t, n, grids, row_ptr, acc1);
            }
        }
    }
#pragma unroll
    for (int b = 0; b < NB; ++b) {
        if (b < n) {
            acc0[b] = warp_sum(acc0[b]);
            if constexpr (PAIR) {
                acc1[b] = warp_sum(acc1[b]);
            }
        }
    }
}

// the weight's .scale (ggml_mul_mat_ext: products times the scale; none: the sum unchanged)
__device__ __forceinline__ float gv_scaled(float v, const float * scale, int32_t scale_n, int32_t row) {
    return scale != nullptr ? v * scale[scale_n > 1 ? row : 0] : v;
}

template <qfmt F, int NB>
__global__ __launch_bounds__(k_gv_threads) void gemv_kernel(const uint8_t * __restrict__ W, int64_t rb, int32_t rows,
                                                            int32_t K, const float * __restrict__ x, int32_t ldx,
                                                            int32_t B, float * __restrict__ y, int32_t ldy,
                                                            const float * __restrict__ scale, int32_t scale_n,
                                                            const uint8_t * __restrict__ grids) {
    const int32_t   warp = static_cast<int32_t>(threadIdx.x >> 5);
    const int32_t   lane = static_cast<int32_t>(threadIdx.x & 31);
    const int32_t   row  = static_cast<int32_t>(blockIdx.x) * k_gv_rows + warp;
    const bool      ok   = row < rows;
    const uint8_t * wr   = W + static_cast<int64_t>(ok ? row : 0) * rb;
    float           acc[NB], unused[NB];
    gv_rows<F, NB, false>(
        wr, nullptr, ok, K, B,
        [&](int b, int32_t sb) {
            return reinterpret_cast<const float4 *>(x + static_cast<int64_t>(b) * ldx + static_cast<int64_t>(sb) * 32);
        },
        grids, acc, unused);
    if (ok && lane == 0) {
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            if (b < B) {
                y[static_cast<int64_t>(b) * ldy + row] = gv_scaled(acc[b], scale, scale_n, row);
            }
        }
    }
}

// several matrices of one format and width (each its own x, y, scale): block ranges [blk0[m], blk0[m + 1])
struct gemv_multi_args {
    int32_t         n = 0;
    const uint8_t * w[k_gemv_jobs]       = {};
    int64_t         rb[k_gemv_jobs]      = {};
    int32_t         rows[k_gemv_jobs]    = {};
    const float *   x[k_gemv_jobs]       = {};
    float *         y[k_gemv_jobs]       = {};
    int32_t         ldy[k_gemv_jobs]     = {};
    const float *   scale[k_gemv_jobs]   = {};
    int32_t         scale_n[k_gemv_jobs] = {};
    int32_t         blk0[k_gemv_jobs + 1] = {};
    const uint8_t * xq[k_gemv_jobs]      = {}; // the Q8_1 x rows (gemv_multi_q8_kernel)
};

template <qfmt F, int NB>
__global__ __launch_bounds__(k_gv_threads) void gemv_multi_kernel(gemv_multi_args a, int32_t K, int32_t ldx,
                                                                  int32_t B, const uint8_t * __restrict__ grids) {
    const int32_t bx = static_cast<int32_t>(blockIdx.x);
    int32_t       m  = 0;
#pragma unroll
    for (int j = 1; j < k_gemv_jobs; ++j) {
        if (j < a.n && bx >= a.blk0[j]) {
            m = j;
        }
    }
    const int32_t   warp = static_cast<int32_t>(threadIdx.x >> 5);
    const int32_t   lane = static_cast<int32_t>(threadIdx.x & 31);
    const int32_t   row  = (bx - a.blk0[m]) * k_gv_rows + warp;
    const bool      ok   = row < a.rows[m];
    const uint8_t * wr   = a.w[m] + static_cast<int64_t>(ok ? row : 0) * a.rb[m];
    const float *   xm   = a.x[m];
    float           acc[NB], unused[NB];
    gv_rows<F, NB, false>(
        wr, nullptr, ok, K, B,
        [&](int b, int32_t sb) {
            return reinterpret_cast<const float4 *>(xm + static_cast<int64_t>(b) * ldx + static_cast<int64_t>(sb) * 32);
        },
        grids, acc, unused);
    if (ok && lane == 0) {
        float * y = a.y[m];
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            if (b < B) {
                y[static_cast<int64_t>(b) * a.ldy[m] + row] = gv_scaled(acc[b], a.scale[m], a.scale_n[m], row);
            }
        }
    }
}

// ---- Q8_1 activations + dp4a GEMVs (decode / verify, the q8_capable formats) ----
// x is quantized per row (ggml's quantize_q8_1, as fn/qwen35: one warp a 32-value block, d = amax / 127, q =
// rint(x / d) in [-127, 127], the FP16 pair {d, d * sum(q)}), so a row's codes never depend on B. The GEMV keeps the
// F32 core's layout: lane (g, t) = (lane >> 2, lane & 3) holds the 8 weights [8 t, 8 t + 8) of sub-blocks g, g + 8, ...
// as 8 int8 codes (two packed words, the format's scale aside) and dots them with the x block's codes [8 t, 8 t + 8)
// by two dp4a (CUDA dp4a on sm_61 / sm_70; v_dot4_i32_i8 on gfx1030 via the HIP shim). Each quarter's float term
// (scale_w * d_x) * dot (K-quants: minus their min times a quarter of the x block's d * sum(q)) is added to the lane's
// sum in K order, the same for every NB, so a row's sums stay bitwise batch-invariant (1, 2, 4, 8 x rows) ----

struct __align__(4) q8_1_blk {
    uint16_t d;      // FP16 scale
    uint16_t s;      // FP16 d * sum(qs)
    int8_t   qs[32];
};
static_assert(sizeof(q8_1_blk) == k_q8_blk_bytes, "q8_1_blk size");

template <qfmt F> __host__ __device__ constexpr bool q8_fmt() {
    return F == qfmt::q8_0 || F == qfmt::q4_0 || F == qfmt::q5_0 || F == qfmt::iq4_nl || F == qfmt::iq4_xs ||
           F == qfmt::q4_k || F == qfmt::q5_k || F == qfmt::q6_k || F == qfmt::nvfp4;
}

// up to k_gemv_jobs F32 sources [B][ldx] of K values each, quantized to dst [B][K / 32] blocks
struct q8_src {
    const float * x   = nullptr;
    int32_t       ldx = 0;
    int32_t       K   = 0;
    uint8_t *     dst = nullptr;
};
struct q8_quant_args {
    int32_t n = 0;
    q8_src  s[k_gemv_jobs];
};

// grid (blocks of 8 32-value blocks, B rows, sources): one warp a block, one lane a value
__global__ __launch_bounds__(256) void quant_q8_kernel(q8_quant_args a) {
    const int32_t z    = static_cast<int32_t>(blockIdx.z);
    const int32_t b    = static_cast<int32_t>(blockIdx.y);
    const int32_t warp = static_cast<int32_t>(threadIdx.x >> 5);
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
    const float * x    = a.s[z].x;
    const int32_t ldx  = a.s[z].ldx;
    const int32_t nblk = a.s[z].K >> 5;
    uint8_t *     dst  = a.s[z].dst;
    const int32_t blk  = static_cast<int32_t>(blockIdx.x) * 8 + warp;
    if (blk >= nblk) {
        return; // warp-uniform
    }
    const float   v    = x[static_cast<int64_t>(b) * ldx + static_cast<int64_t>(blk) * 32 + lane];
    const float   amax = warp_max(fabsf(v));
    const float   d    = amax / 127.0f;
    const float   invd = amax > 0.0f ? 127.0f / amax : 0.0f;
    const int32_t q    = max(-127, min(127, __float2int_rn(v * invd)));
    const float   qsum = warp_sum(static_cast<float>(q)); // exact (|sum| <= 4064)
    q8_1_blk *    o    = reinterpret_cast<q8_1_blk *>(dst) + static_cast<int64_t>(b) * nblk + blk;
    o->qs[lane]        = static_cast<int8_t>(q);
    if (lane == 0) {
        o->d = f32_to_half(d);
        o->s = f32_to_half(d * qsum);
    }
}

// the signed bytes byte - k of v's 4 bytes (each < 128, k <= 128 in each byte of k4): ((v | 0x80..) - k4) ^ 0x80..
// borrows nowhere (128 + byte - k in [0, 255] stays in its byte) and the XOR turns it into the int8 byte - k
__device__ __forceinline__ int32_t sub_bytes(uint32_t v, uint32_t k4) {
    return static_cast<int32_t>(((v | 0x80808080u) - k4) ^ 0x80808080u);
}

// 4 nibbles (one a byte) to kvalues_iq4nl bytes
__device__ __forceinline__ int32_t iq4nl_pack4(uint32_t u) {
    return static_cast<int32_t>(fn::iq4nl::lut4_lo(u));
}

// 4 E2M1 nibbles (in the low 4 bits of each byte) to exact signed int8 bytes (kvalues_mxfp4 = 2 * E2M1 in [-12..12]).
// Pure 32-bit ALU (no 64-bit shifts or constant-memory loads): nib & 7 < 4 is identity, 4..7 unpacks 0x0C080604u.
__device__ __forceinline__ int32_t e2m1_pack4(uint32_t u) {
    uint32_t r = 0;
#pragma unroll
    for (int k = 0; k < 4; ++k) {
        const uint32_t nib = (u >> (8 * k)) & 0xFu;
        const uint32_t lo2 = nib & 3u;
        const int32_t  mag = static_cast<int32_t>((nib & 4u) ? ((0x0C080604u >> (8u * lo2)) & 0xffu) : lo2);
        const int32_t  val = (nib & 8u) ? -mag : mag;
        r |= (static_cast<uint32_t>(val) & 0xffu) << (8 * k);
    }
    return static_cast<int32_t>(r);
}

// lane t's quarter of sub-block sb as 8 int8 codes (q0: weights 8 t .. 8 t + 3, q1: 8 t + 4 .. 8 t + 7, byte k weight
// k) with dec8<F>'s values w[k] = dw * code[k] - mw (mw 0 but for Q4_K / Q5_K): the same loads as dec8<F>
template <qfmt F>
__device__ __forceinline__ void dec8_i8(const uint8_t * __restrict__ rw, int32_t sb, int32_t t, int32_t & q0,
                                        int32_t & q1, float & dw, float & mw) {
    mw = 0.0f;
    if constexpr (F == qfmt::q8_0) {
        const uint8_t * b = rw + sb * 34;
        dw                = half_to_f32(static_cast<uint16_t>(ld16(b)));
        q0                = static_cast<int32_t>(ld32a2(b + 2 + 8 * t));
        q1                = static_cast<int32_t>(ld32a2(b + 6 + 8 * t));
    } else if constexpr (F == qfmt::q4_0 || F == qfmt::iq4_nl) {
        // lanes 0, 1: the low nibbles of qs[8 t ..], lanes 2, 3: the high nibbles of qs[8 (t - 2) ..]
        const uint8_t * b  = rw + sb * 18;
        dw                 = half_to_f32(static_cast<uint16_t>(ld16(b)));
        const uint8_t * q  = b + 2 + 8 * (t & 1);
        const int32_t   sh = 4 * (t >> 1);
        const uint32_t  u0 = (ld32a2(q) >> sh) & 0x0F0F0F0Fu;
        const uint32_t  u1 = (ld32a2(q + 4) >> sh) & 0x0F0F0F0Fu;
        if constexpr (F == qfmt::q4_0) {
            q0 = sub_bytes(u0, 0x08080808u);
            q1 = sub_bytes(u1, 0x08080808u);
        } else {
            q0 = iq4nl_pack4(u0);
            q1 = iq4nl_pack4(u1);
        }
    } else if constexpr (F == qfmt::q5_0) {
        // Q4_0's lanes plus the 5th bits (byte t of qh, 2-byte aligned blocks: ld32a2 and byte loads only)
        const uint8_t * b  = rw + sb * k_q5_0_block;
        dw                 = half_to_f32(static_cast<uint16_t>(ld16(b)));
        const uint32_t  h  = b[2 + t];
        const uint8_t * q  = b + 6 + 8 * (t & 1);
        const int32_t   sh = 4 * (t >> 1);
        const uint32_t  u0 = ((ld32a2(q) >> sh) & 0x0F0F0F0Fu) | q5_0_hbits4(h & 0xFu);
        const uint32_t  u1 = ((ld32a2(q + 4) >> sh) & 0x0F0F0F0Fu) | q5_0_hbits4(h >> 4);
        q0                 = sub_bytes(u0, 0x10101010u); // codes 0 .. 31 - 16
        q1                 = sub_bytes(u1, 0x10101010u);
    } else if constexpr (F == qfmt::q4_k || F == qfmt::q5_k) {
        constexpr bool  q5   = F == qfmt::q5_k;
        const uint8_t * b    = rw + (sb >> 3) * (q5 ? 176 : 144);
        const int32_t   j    = sb & 7;
        const float     d    = half_to_f32(static_cast<uint16_t>(ld16(b)));
        const float     dmin = half_to_f32(static_cast<uint16_t>(ld16(b + 2)));
        uint32_t        sc, m;
        get_scale_min_k4(j, b + 4, sc, m);
        dw                    = d * static_cast<float>(sc);
        mw                    = dmin * static_cast<float>(m);
        const uint8_t * qs    = b + (q5 ? 48 : 16) + 32 * (j >> 1) + 8 * t;
        const int32_t   sh    = (j & 1) ? 4 : 0;
        uint32_t        u0    = (ld32a4(qs) >> sh) & 0x0F0F0F0Fu;
        uint32_t        u1    = (ld32a4(qs + 4) >> sh) & 0x0F0F0F0Fu;
        if constexpr (q5) {
            u0 |= ((ld32a4(b + 16 + 8 * t) >> j) & 0x01010101u) << 4;
            u1 |= ((ld32a4(b + 20 + 8 * t) >> j) & 0x01010101u) << 4;
        }
        q0 = static_cast<int32_t>(u0); // codes 0 .. 31: positive int8
        q1 = static_cast<int32_t>(u1);
    } else if constexpr (F == qfmt::q6_k) {
        const uint8_t * b  = rw + (sb >> 3) * 210;
        const int32_t   j  = sb & 7;
        const int32_t   n  = j >> 2, k = j & 3;
        const float     d  = half_to_f32(static_cast<uint16_t>(ld16(b + 208)));
        const uint8_t * ql = b + 64 * n + 32 * (k & 1) + 8 * t;
        const uint8_t * qh = b + 128 + 32 * n + 8 * t;
        const int8_t *  sc = reinterpret_cast<const int8_t *>(b + 192) + 8 * n + 2 * k;
        dw                 = d * static_cast<float>(sc[t >> 1]); // weights < 16: sc[0], else sc[1]
        const int32_t sl   = (k >= 2) ? 4 : 0;
        const uint32_t v0  = ((ld32a2(ql) >> sl) & 0x0F0F0F0Fu) | (((ld32a2(qh) >> (2 * k)) & 0x03030303u) << 4);
        const uint32_t v1  = ((ld32a2(ql + 4) >> sl) & 0x0F0F0F0Fu) | (((ld32a2(qh + 4) >> (2 * k)) & 0x03030303u) << 4);
        q0                 = sub_bytes(v0, 0x20202020u); // codes 0 .. 63 - 32
        q1                 = sub_bytes(v1, 0x20202020u);
    } else if constexpr (F == qfmt::iq4_xs) {
        const uint8_t * b  = rw + (sb >> 3) * 136;
        const int32_t   j  = sb & 7;
        const float     d  = half_to_f32(static_cast<uint16_t>(ld16(b)));
        const uint32_t  sh = ld16(b + 2);
        const uint32_t  ls = ((b[4 + (j >> 1)] >> (4 * (j & 1))) & 0xFu) | (((sh >> (2 * j)) & 3u) << 4);
        dw                 = d * static_cast<float>(static_cast<int32_t>(ls) - 32);
        const uint8_t * qs = b + 8 + 16 * j + 8 * (t & 1);
        const int32_t   ns = 4 * (t >> 1);
        q0                 = iq4nl_pack4((ld32a4(qs) >> ns) & 0x0F0F0F0Fu);
        q1                 = iq4nl_pack4((ld32a4(qs + 4) >> ns) & 0x0F0F0F0Fu);
    } else if constexpr (F == qfmt::nvfp4) {
        const uint8_t * b   = rw + (sb >> 1) * k_nvfp4_block;
        const int32_t   h   = sb & 1;
        const int32_t   sub = t >> 1;
        dw                  = ue4m3_to_f32_fast(b[2 * h + sub]);
        const uint8_t * q   = b + 4 + 16 * h + 8 * sub;
        const int32_t   sh  = 4 * (t & 1);
        q0                  = e2m1_pack4(ld32a4(q) >> sh);
        q1                  = e2m1_pack4(ld32a4(q + 4) >> sh);
    } else {
        q0 = q1 = 0;
        dw      = 0.0f;
    }
}

// lane t's quarter of sub-block sb against n <= NB Q8_1 x rows via row_ptr(b) -> row b's first block (4-byte aligned)
template <qfmt F, int NB, class RowPtr>
__device__ __forceinline__ void gq_quarter(const uint8_t * wr, int32_t sb, int32_t t, int32_t n, RowPtr && row_ptr,
                                           float (&acc)[NB]) {
    constexpr bool has_min = F == qfmt::q4_k || F == qfmt::q5_k;
    int32_t        q0, q1;
    float          dw, mw;
    dec8_i8<F>(wr, sb, t, q0, q1, dw, mw);
#pragma unroll
    for (int b = 0; b < NB; ++b) {
        if (b >= n) {
            break;
        }
        const uint8_t * xb  = row_ptr(b) + static_cast<int64_t>(sb) * k_q8_blk_bytes;
        const uint32_t  ds  = ld32a4(xb);
        const int32_t   x0  = static_cast<int32_t>(ld32a4(xb + 4 + 8 * t));
        const int32_t   x1  = static_cast<int32_t>(ld32a4(xb + 8 + 8 * t));
        const int32_t   dot = __dp4a(q1, x1, __dp4a(q0, x0, 0));
        const float     dx  = half_to_f32(static_cast<uint16_t>(ds & 0xffffu));
        float           s   = (dw * dx) * static_cast<float>(dot);
        if constexpr (has_min) {
            const int32_t sq = __dp4a(x1, 0x01010101, __dp4a(x0, 0x01010101, 0));
            s                = fmaf(-mw * dx, static_cast<float>(sq), s);
        }
        acc[b] += s;
    }
}

// gv_rows with Q8_1 x rows
template <qfmt F, int NB, bool PAIR, class RowPtr>
__device__ __forceinline__ void gq_rows(const uint8_t * w0, const uint8_t * w1, bool row_ok, int32_t K, int32_t n,
                                        RowPtr && row_ptr, float (&acc0)[NB], float (&acc1)[NB]) {
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
#pragma unroll
    for (int b = 0; b < NB; ++b) {
        acc0[b] = 0.0f;
        acc1[b] = 0.0f;
    }
    if (row_ok) {
        const int32_t nsb = K >> 5;
        const int32_t g   = lane >> 2;
        const int32_t t   = lane & 3;
        for (int32_t sb = g; sb < nsb; sb += 8) {
            gq_quarter<F, NB>(w0, sb, t, n, row_ptr, acc0);
            if constexpr (PAIR) {
                gq_quarter<F, NB>(w1, sb, t, n, row_ptr, acc1);
            }
        }
    }
#pragma unroll
    for (int b = 0; b < NB; ++b) {
        if (b < n) {
            acc0[b] = warp_sum(acc0[b]);
            if constexpr (PAIR) {
                acc1[b] = warp_sum(acc1[b]);
            }
        }
    }
}

template <qfmt F, int NB>
__global__ __launch_bounds__(k_gv_threads) void gemv_q8_kernel(const uint8_t * __restrict__ W, int64_t rb,
                                                               int32_t rows, int32_t K,
                                                               const uint8_t * __restrict__ xq, int32_t B,
                                                               float * __restrict__ y, int32_t ldy,
                                                               const float * __restrict__ scale, int32_t scale_n) {
    const int32_t   warp = static_cast<int32_t>(threadIdx.x >> 5);
    const int32_t   lane = static_cast<int32_t>(threadIdx.x & 31);
    const int32_t   row  = static_cast<int32_t>(blockIdx.x) * k_gv_rows + warp;
    const bool      ok   = row < rows;
    const uint8_t * wr   = W + static_cast<int64_t>(ok ? row : 0) * rb;
    const int64_t   xrb  = static_cast<int64_t>(K >> 5) * k_q8_blk_bytes;
    float           acc[NB], unused[NB];
    gq_rows<F, NB, false>(wr, nullptr, ok, K, B, [&](int b) { return xq + static_cast<int64_t>(b) * xrb; }, acc,
                          unused);
    if (ok && lane == 0) {
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            if (b < B) {
                y[static_cast<int64_t>(b) * ldy + row] = gv_scaled(acc[b], scale, scale_n, row);
            }
        }
    }
}

template <qfmt F, int NB>
__global__ __launch_bounds__(k_gv_threads) void gemv_multi_q8_kernel(gemv_multi_args a, int32_t K, int32_t B) {
    const int32_t bx = static_cast<int32_t>(blockIdx.x);
    int32_t       m  = 0;
#pragma unroll
    for (int j = 1; j < k_gemv_jobs; ++j) {
        if (j < a.n && bx >= a.blk0[j]) {
            m = j;
        }
    }
    const int32_t   warp = static_cast<int32_t>(threadIdx.x >> 5);
    const int32_t   lane = static_cast<int32_t>(threadIdx.x & 31);
    const int32_t   row  = (bx - a.blk0[m]) * k_gv_rows + warp;
    const bool      ok   = row < a.rows[m];
    const uint8_t * wr   = a.w[m] + static_cast<int64_t>(ok ? row : 0) * a.rb[m];
    const uint8_t * xm   = a.xq[m];
    const int64_t   xrb  = static_cast<int64_t>(K >> 5) * k_q8_blk_bytes;
    float           acc[NB], unused[NB];
    gq_rows<F, NB, false>(wr, nullptr, ok, K, B, [&](int b) { return xm + static_cast<int64_t>(b) * xrb; }, acc,
                          unused);
    if (ok && lane == 0) {
        float * y = a.y[m];
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            if (b < B) {
                y[static_cast<int64_t>(b) * a.ldy[m] + row] = gv_scaled(acc[b], a.scale[m], a.scale_n[m], row);
            }
        }
    }
}

// fn(integral_constant<qfmt, f>) for the q8_fmt formats; false (fn not called) for the others
template <class Fn> bool with_q8_fmt(qfmt f, Fn && fn) {
    switch (f) {
        case qfmt::q8_0:   fn(std::integral_constant<qfmt, qfmt::q8_0>{}); return true;
        case qfmt::q4_0:   fn(std::integral_constant<qfmt, qfmt::q4_0>{}); return true;
        case qfmt::q5_0:   fn(std::integral_constant<qfmt, qfmt::q5_0>{}); return true;
        case qfmt::iq4_nl: fn(std::integral_constant<qfmt, qfmt::iq4_nl>{}); return true;
        case qfmt::iq4_xs: fn(std::integral_constant<qfmt, qfmt::iq4_xs>{}); return true;
        case qfmt::q4_k:   fn(std::integral_constant<qfmt, qfmt::q4_k>{}); return true;
        case qfmt::q5_k:   fn(std::integral_constant<qfmt, qfmt::q5_k>{}); return true;
        case qfmt::q6_k:   fn(std::integral_constant<qfmt, qfmt::q6_k>{}); return true;
        case qfmt::nvfp4:  fn(std::integral_constant<qfmt, qfmt::nvfp4>{}); return true;
        default:           return false;
    }
}

// the sources of a as Q8_1, B rows each (one launch)
void launch_quant_q8(const q8_quant_args & a, int32_t B, cudaStream_t st) {
    if (a.n <= 0 || B <= 0) {
        return;
    }
    int32_t max_nblk = 0;
    for (int32_t i = 0; i < a.n; ++i) {
        max_nblk = std::max(max_nblk, a.s[i].K >> 5);
    }
    const dim3 gr(static_cast<uint32_t>((max_nblk + 7) / 8), static_cast<uint32_t>(B), static_cast<uint32_t>(a.n));
    quant_q8_kernel<<<gr, 256, 0, st>>>(a);
}

// the Q8_1 path fits: a scratch, a q8 format, K a multiple of 32, n rows of K in bytes
bool q8_fits(const q8_buf & q8, qfmt f, int32_t n, int32_t K, int64_t bytes) {
    return q8.p != nullptr && q8_capable(f) && n > 0 && K > 0 && (K & 31) == 0 && q8_bytes(n, K) <= bytes;
}

// ---- Prefill: dequant to FP16 + BLAS ----

template <qfmt F>
__global__ void dequant_f16_kernel(const uint8_t * __restrict__ W, int64_t rb, int32_t rows, int32_t K,
                                   uint16_t * __restrict__ out, const uint8_t * __restrict__ grids) {
    const int32_t nsb = K >> 5;
    const int64_t i   = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= static_cast<int64_t>(rows) * nsb) {
        return;
    }
    const int32_t r  = static_cast<int32_t>(i / nsb);
    const int32_t sb = static_cast<int32_t>(i - static_cast<int64_t>(r) * nsb);
    float         w[32];
    dec32<F>(W + static_cast<int64_t>(r) * rb, sb, grids, w);
    uint16_t * o = out + static_cast<int64_t>(r) * K + sb * 32;
#pragma unroll
    for (int k = 0; k < 32; ++k) {
        o[k] = f32_to_half(w[k]);
    }
}

// a row of x [T, K] to FP16 scaled by a power of two (a_scale[t]) so its magnitude stays inside the FP16 range
__global__ void act_to_f16_kernel(const float * x, int32_t ldx, int32_t K, uint16_t * a, float * a_scale) {
    __shared__ float s_red[32];
    const int32_t    t   = static_cast<int32_t>(blockIdx.x);
    const int32_t    tid = static_cast<int32_t>(threadIdx.x);
    const float *    row = x + static_cast<int64_t>(t) * ldx;
    float            mx  = 0.0f;
    for (int32_t i = tid; i < K; i += static_cast<int32_t>(blockDim.x)) {
        mx = fmaxf(mx, fabsf(row[i]));
    }
    mx = warp_max(mx);
    __syncthreads();
    if ((tid & 31) == 0) {
        s_red[tid >> 5] = mx;
    }
    __syncthreads();
    float amax = 0.0f;
    for (int32_t w = 0; w < static_cast<int32_t>(blockDim.x >> 5); ++w) {
        amax = fmaxf(amax, s_red[w]);
    }
    float scale = 1.0f;
    if (amax > 8192.0f) {
        scale = exp2f(ceilf(log2f(amax / 8192.0f)));
    }
    const float inv = 1.0f / scale;
    for (int32_t i = tid; i < K; i += static_cast<int32_t>(blockDim.x)) {
        a[static_cast<int64_t>(t) * K + i] = f32_to_half(row[i] * inv);
    }
    if (tid == 0) {
        a_scale[t] = scale;
    }
}

// y[t][i] *= scale[scale_n > 1 ? i : 0] (a weight's .scale after a BLAS product)
__global__ void scale_out_kernel(float * y, int32_t ldy, int32_t n, const float * scale, int32_t scale_n) {
    const int32_t t = static_cast<int32_t>(blockIdx.y);
    const int32_t i = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i < n) {
        y[static_cast<int64_t>(t) * ldy + i] *= scale[scale_n > 1 ? i : 0];
    }
}

// ---- Embedding / rows ----

template <qfmt F>
__global__ void embed_kernel(const uint8_t * __restrict__ table, int64_t rb, int32_t rows, int32_t D,
                             int32_t vocab_off, const int32_t * __restrict__ tok, float * __restrict__ out,
                             int32_t ldo, const uint8_t * __restrict__ grids) {
    const int32_t b   = static_cast<int32_t>(blockIdx.x);
    const int32_t loc = tok[b] - vocab_off;
    float *       o   = out + static_cast<int64_t>(b) * ldo;
    if (loc < 0 || loc >= rows) {
        for (int32_t i = static_cast<int32_t>(threadIdx.x); i < D; i += static_cast<int32_t>(blockDim.x)) {
            o[i] = 0.0f;
        }
        return;
    }
    const uint8_t * r = table + static_cast<int64_t>(loc) * rb;
    for (int32_t sb = static_cast<int32_t>(threadIdx.x); sb < (D >> 5); sb += static_cast<int32_t>(blockDim.x)) {
        float w[32];
        dec32<F>(r, sb, grids, w);
#pragma unroll
        for (int k = 0; k < 32; ++k) {
            o[sb * 32 + k] = w[k];
        }
    }
}

__global__ void rms_rows_kernel(const float * x, int32_t ldx, const float * w, float eps, float * y, int32_t ldy,
                                int32_t n) {
    __shared__ float s_red[32];
    const int32_t    b  = static_cast<int32_t>(blockIdx.x);
    const float *    xr = x + static_cast<int64_t>(b) * ldx;
    float *          yr = y + static_cast<int64_t>(b) * ldy;
    float            ss = 0.0f;
    for (int32_t i = static_cast<int32_t>(threadIdx.x); i < n; i += static_cast<int32_t>(blockDim.x)) {
        ss += xr[i] * xr[i];
    }
    const float r = rsqrtf(block_sum(ss, s_red) / static_cast<float>(n) + eps);
    for (int32_t i = static_cast<int32_t>(threadIdx.x); i < n; i += static_cast<int32_t>(blockDim.x)) {
        yr[i] = w != nullptr ? xr[i] * r * w[i] : xr[i] * r;
    }
}

__global__ void add_rows_kernel(float * y, const float * a, const float * b, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        y[i] = a[i] + b[i];
    }
}

__global__ void copy_rows_kernel(float * dst, const float * src, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        dst[i] = src[i];
    }
}

// ---- P2P all-reduce: k_ar_blocks blocks, block i pairs with the peer's block i on its own seq counter and flags.
// Round seq writes this card's slice into send slot seq & 1, raises its ready flag, waits for the peer's, adds the
// peer's slice (a + b == b + a: both cards hold the bitwise same sum) and raises its done flag; a slot is written again
// only after the peer is done reading it (two rounds back) ----

constexpr int32_t k_ar_threads = 256;

__global__ __launch_bounds__(k_ar_threads) void all_reduce_kernel(p2p_card p2p, float * buf, int32_t n4) {
    __shared__ uint32_t s_seq;
    const int32_t       tid  = static_cast<int32_t>(threadIdx.x);
    const int32_t       blk  = static_cast<int32_t>(blockIdx.x);
    const int32_t       nblk = static_cast<int32_t>(gridDim.x);
    if (tid == 0) {
        const uint32_t seq = p2p.seq_dev[blk] + 1u;
        p2p.seq_dev[blk]   = seq;
        s_seq              = seq;
        if (seq >= 3u) {
            while (static_cast<int32_t>(p2p_load_u32(p2p.flag_rem + blk * k_flag_stride + 1) - (seq - 2u)) < 0) {
            }
#ifndef FNFL_HIP
            __threadfence_system();
#endif
        }
    }
    __syncthreads();
    const uint32_t seq   = s_seq;
    const int64_t  slot  = static_cast<int64_t>(seq & 1u) * p2p.slot_stride;
    float4 *       mine  = reinterpret_cast<float4 *>(p2p.send_buf + slot);
    const float4 * peer  = reinterpret_cast<const float4 *>(p2p.peer_buf + slot);
    float4 *       b4    = reinterpret_cast<float4 *>(buf);
    const int32_t  chunk = (n4 + nblk - 1) / nblk;
    const int32_t  lo    = blk * chunk;
    const int32_t  hi    = min(n4, lo + chunk);
    for (int32_t i = lo + tid; i < hi; i += k_ar_threads) {
        p2p_store_f4(mine + i, b4[i]);
    }
#ifdef FNFL_HIP
    fnfl_hip_store_fence();
#endif
    __threadfence_system();
    __syncthreads();
    if (tid == 0) {
        p2p_store_u32(p2p.flag_loc + blk * k_flag_stride, seq);
        while (static_cast<int32_t>(p2p_load_u32(p2p.flag_rem + blk * k_flag_stride) - seq) < 0) {
        }
#ifndef FNFL_HIP
        __threadfence_system();
#endif
    }
    __syncthreads();
    int32_t i = lo + tid;
    for (; i + 3 * k_ar_threads < hi; i += 4 * k_ar_threads) {
        const float4 * ptrs[4] = {
            peer + i, peer + i + k_ar_threads, peer + i + 2 * k_ar_threads, peer + i + 3 * k_ar_threads
        };
        float4 pv[4];
        fn::p2p::load_f4_batch<4>(ptrs, pv);
#pragma unroll
        for (int u = 0; u < 4; ++u) {
            const int32_t idx = i + u * k_ar_threads;
            const float4  a   = b4[idx];
            b4[idx]           = make_float4(a.x + pv[u].x, a.y + pv[u].y, a.z + pv[u].z, a.w + pv[u].w);
        }
    }
    for (; i < hi; i += k_ar_threads) {
        const float4 a = b4[i];
        const float4 p = p2p_load_f4(peer + i);
        b4[i]          = make_float4(a.x + p.x, a.y + p.y, a.z + p.z, a.w + p.w);
    }
    __syncthreads();
    if (tid == 0) {
        p2p_store_u32(p2p.flag_loc + blk * k_flag_stride + 1, seq);
    }
}

// ---- Depth mix ----

__global__ __launch_bounds__(256) void mix_kernel(mix_args a) {
    __shared__ float s_red[32 * 5];
    __shared__ float s_r[k_max_states];
    __shared__ float s_p[4][k_max_states];
    const int32_t    b   = static_cast<int32_t>(blockIdx.x);
    const int32_t    tid = static_cast<int32_t>(threadIdx.x);
    const int32_t    D   = a.D;
    const int64_t    ro  = static_cast<int64_t>(b) * D;
    const float      isd = 1.0f / sqrtf(static_cast<float>(D));
    for (int32_t s = 0; s < a.n_states; ++s) {
        const float * xs = a.states[s] + ro;
        float         v[5] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        for (int32_t i = tid; i < D; i += 256) {
            const float x = xs[i];
            v[0] += x * x;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                if (q < a.nq) {
                    v[1 + q] += x * a.query[static_cast<int64_t>(q) * D + i];
                }
            }
        }
        block_sum_n<5>(v, s_red);
        if (tid == 0) {
            const float r = rsqrtf(v[0] / static_cast<float>(D) + 1e-6f);
            s_r[s]        = r;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                s_p[q][s] = v[1 + q] * r * isd;
            }
        }
    }
    __syncthreads();
    if (tid < a.nq) {
        float mx = -INFINITY;
        for (int32_t s = 0; s < a.n_states; ++s) {
            mx = fmaxf(mx, s_p[tid][s]);
        }
        float sum = 0.0f;
        for (int32_t s = 0; s < a.n_states; ++s) {
            const float e = expf(s_p[tid][s] - mx);
            s_p[tid][s]   = e;
            sum += e;
        }
        const float inv = 1.0f / sum;
        for (int32_t s = 0; s < a.n_states; ++s) {
            s_p[tid][s] *= inv;
        }
    }
    __syncthreads();
    const bool norm = a.norm_out[0] != nullptr || a.norm_out[1] != nullptr || a.norm_out[2] != nullptr ||
                      a.norm_out[3] != nullptr;
    float      ss[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int32_t i = tid; i < D; i += 256) {
        float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (int32_t s = 0; s < a.n_states; ++s) {
            const float x = a.states[s][ro + i] * (a.norm_values ? s_r[s] : 1.0f);
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                acc[q] += s_p[q][s] * x;
            }
        }
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            if (q < a.nq) {
                a.out[q][ro + i] = acc[q];
                const float x    = acc[q];
                ss[q] += x * x; // rms_rows' sum: the same threads, elements and order
            }
        }
    }
    if (!norm) {
        return;
    }
    // rms_rows on the outputs (its block sum, rsqrt and products), each thread re-reading the elements it wrote
    block_sum_n<4>(ss, s_red);
#pragma unroll
    for (int q = 0; q < 4; ++q) {
        if (q >= a.nq || a.norm_out[q] == nullptr) {
            continue;
        }
        const float   r  = rsqrtf(ss[q] / static_cast<float>(D) + a.norm_eps);
        const float * xr = a.out[q] + ro;
        const float * w  = a.norm_w[q];
        float *       yr = a.norm_out[q] + ro;
        for (int32_t i = tid; i < D; i += 256) {
            yr[i] = w != nullptr ? xr[i] * r * w[i] : xr[i] * r;
        }
    }
}

// ---- Loop controllers ----

__global__ __launch_bounds__(256) void ctrl_prep_kernel(const float * cur, const float * msg, float * g2, int32_t D) {
    __shared__ float s_red[64];
    const int32_t    b  = static_cast<int32_t>(blockIdx.x);
    const float *    c  = cur + static_cast<int64_t>(b) * D;
    const float *    m  = msg + static_cast<int64_t>(b) * D;
    float *          g  = g2 + static_cast<int64_t>(b) * 2 * D;
    float            v[2] = {0.0f, 0.0f};
    for (int32_t i = static_cast<int32_t>(threadIdx.x); i < D; i += 256) {
        v[0] += c[i] * c[i];
        v[1] += m[i] * m[i];
    }
    block_sum_n<2>(v, s_red);
    const float rc = rsqrtf(v[0] / static_cast<float>(D) + 1e-6f);
    const float rm = rsqrtf(v[1] / static_cast<float>(D) + 1e-6f);
    for (int32_t i = static_cast<int32_t>(threadIdx.x); i < D; i += 256) {
        g[i]     = c[i] * rc;
        g[D + i] = m[i] * rm;
    }
}

__global__ void ctrl_apply_kernel(const float * cur, const float * msg, const float * gain, const float * forget,
                                  float * out, int64_t n) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        const float c = cur[i];
        out[i]        = (c - tanhf(forget[i]) * c) + tanhf(gain[i]) * msg[i];
    }
}

// ---- Short convolutions ----

__device__ __forceinline__ void conv_body(const conv_args & a, int32_t B, int32_t c) {
    const int32_t L  = a.L;
    const int32_t sc = a.ch_off + c;
    float         prev[k_max_conv];
    float         wv[k_max_conv];
#pragma unroll
    for (int i = 0; i < k_max_conv; ++i) {
        prev[i] = (i < L - 1) ? a.state[static_cast<int64_t>(sc) * (L - 1) + i] : 0.0f;
        wv[i]   = (i < L) ? a.w[static_cast<int64_t>(c) * L + i] : 0.0f;
    }
    const int32_t th = a.taps != nullptr ? c / a.hd : 0;
    for (int32_t t = 0; t < B; ++t) {
        const float xt = a.in[static_cast<int64_t>(t) * a.ld_in + c];
        // seq[t + i] = prev[i] (i < L - 1), x_t (i = L - 1)
        float acc = 0.0f;
#pragma unroll
        for (int i = 0; i < k_max_conv; ++i) {
            if (i < L - 1) {
                acc += wv[i] * prev[i];
            } else if (i == L - 1) {
                acc += wv[i] * xt;
            }
        }
        if (a.taps != nullptr) {
            const float * tp = a.taps + static_cast<int64_t>(t) * a.ld_taps + th * L;
#pragma unroll
            for (int lag = 0; lag < k_max_conv; ++lag) {
                if (lag < L) {
                    const float xl = lag == 0 ? xt : prev[L - 1 - lag];
                    acc += xl * tp[lag];
                }
            }
        }
        float v = (xt + acc) * a.scale;
        if (a.resid != nullptr) {
            v += a.resid[static_cast<int64_t>(t) * a.ld_resid + c];
        }
        a.out[static_cast<int64_t>(t) * a.ld_out + c] = v;
        if (a.ext != nullptr) {
            a.ext[static_cast<int64_t>(t) * a.conv_ch + sc] = xt;
        }
#pragma unroll
        for (int i = 0; i < k_max_conv - 1; ++i) {
            if (i < L - 2) {
                prev[i] = prev[i + 1];
            }
        }
        if (L >= 2) {
            prev[L - 2] = xt;
        }
    }
    if (a.commit) {
#pragma unroll
        for (int i = 0; i < k_max_conv; ++i) {
            if (i < L - 1) {
                a.state[static_cast<int64_t>(sc) * (L - 1) + i] = prev[i];
            }
        }
    }
}

__global__ __launch_bounds__(256) void conv_kernel(conv_args a, int32_t B) {
    const int32_t c = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (c < a.n_ch) {
        conv_body(a, B, c);
    }
}

// blockIdx.y selects the stream
__global__ __launch_bounds__(256) void conv2_kernel(conv_args a, conv_args b, int32_t B) {
    const int32_t c = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (blockIdx.y == 0) {
        if (c < a.n_ch) {
            conv_body(a, B, c);
        }
    } else if (c < b.n_ch) {
        conv_body(b, B, c);
    }
}

__global__ __launch_bounds__(256) void conv_commit_kernel(float * conv_all, const float * conv_ext, int32_t conv_ch,
                                                          int32_t L, const int32_t * d_n, int32_t host_n) {
    const int32_t n = d_n != nullptr ? d_n[0] : host_n;
    const int32_t c = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    const int32_t s = static_cast<int32_t>(blockIdx.y);
    if (n <= 0 || c >= conv_ch) {
        return;
    }
    float *       st  = conv_all + (static_cast<int64_t>(s) * conv_ch + c) * (L - 1);
    const float * ext = conv_ext + static_cast<int64_t>(s) * k_max_b * conv_ch + c;
    float         seq[k_max_conv - 1 + k_max_b];
    const int32_t m = L - 1;
    for (int32_t i = 0; i < m; ++i) {
        seq[i] = st[i];
    }
    for (int32_t t = 0; t < n; ++t) {
        seq[m + t] = ext[static_cast<int64_t>(t) * conv_ch];
    }
    for (int32_t i = 0; i < m; ++i) {
        st[i] = seq[n + i];
    }
}

// ---- Attention prep ----

__device__ __forceinline__ float log_tau(int32_t pos, float floor_v, float alpha) {
    const float t = static_cast<float>(pos + 1) * (1.0f / floor_v);
    return 1.0f + alpha * logf(fmaxf(t, 1.0f));
}

// grid (2 n_q + 2 n_kv, B), hd threads: Q heads, R heads, K heads, V heads
__global__ __launch_bounds__(256) void qkv_post_kernel(qkv_post_args a) {
    __shared__ float s_red[32];
    const int32_t    hx  = static_cast<int32_t>(blockIdx.x);
    const int32_t    b   = static_cast<int32_t>(blockIdx.y);
    const int32_t    t   = static_cast<int32_t>(threadIdx.x);
    const int32_t    pos = (a.d_pos != nullptr ? a.d_pos[0] : a.host_pos) + b;
    const float      tau = a.full ? log_tau(pos, a.log_floor, a.log_alpha) : 1.0f;
    if (hx < a.n_q) { // Q: * q_clip, clipped, * tau
        float *     p  = a.q + static_cast<int64_t>(b) * a.ldq + hx * a.hd;
        const float v  = t < a.hd ? p[t] * a.q_clip[hx * a.hd + t] : 0.0f;
        const float nr = sqrtf(block_sum(v * v, s_red));
        if (t < a.hd) {
            p[t] = v * (a.qk_clip / fmaxf(nr, a.qk_clip)) * tau;
        }
    } else if (hx < 2 * a.n_q) { // R: * rel_clip, clipped, * tau
        const int32_t h  = hx - a.n_q;
        float *       p  = a.r + static_cast<int64_t>(b) * a.ldr + h * a.n_rel;
        const float   v  = t < a.n_rel ? p[t] * a.rel_clip[h * a.n_rel + t] : 0.0f;
        const float   nr = sqrtf(block_sum(v * v, s_red));
        if (t < a.n_rel) {
            p[t] = v * (a.rel_clip_t / fmaxf(nr, a.rel_clip_t)) * tau;
        }
    } else {
        const bool    is_v = hx >= 2 * a.n_q + a.n_kv;
        const int32_t h    = hx - 2 * a.n_q - (is_v ? a.n_kv : 0);
        const float * p    = (is_v ? a.v : a.k) + static_cast<int64_t>(b) * a.ldkv + h * a.hd;
        const float   v    = t < a.hd ? p[t] : 0.0f;
        const float   ss   = block_sum(v * v, s_red);
        float         o;
        if (is_v) {
            o = a.value_norm ? v * rsqrtf(ss / static_cast<float>(a.hd) + a.eps) : v;
        } else {
            o = v * (a.qk_clip / fmaxf(sqrtf(ss), a.qk_clip));
        }
        if (t < a.hd) {
            const int32_t cell = a.ring ? pos % a.cells : pos;
            uint16_t *    dst  = (is_v ? a.vc : a.kc) + (static_cast<int64_t>(h) * a.cells + cell) * a.hd + t;
            *dst               = f32_to_half(o);
        }
    }
}

// grid (B, n_q), 256 threads: bias[b][h][d] = R_h . T[d] (d < extent), 0 at d = extent
__global__ __launch_bounds__(256) void rel_bias_kernel(qkv_post_args a) {
    __shared__ float sr[k_max_rel];
    const int32_t    b = static_cast<int32_t>(blockIdx.x);
    const int32_t    h = static_cast<int32_t>(blockIdx.y);
    if (static_cast<int32_t>(threadIdx.x) < a.n_rel) {
        sr[threadIdx.x] = a.r[static_cast<int64_t>(b) * a.ldr + h * a.n_rel + static_cast<int32_t>(threadIdx.x)];
    }
    __syncthreads();
    float * o = a.bias + (static_cast<int64_t>(b) * a.n_q + h) * a.bias_ld;
    for (int32_t d = static_cast<int32_t>(threadIdx.x); d <= a.extent; d += 256) {
        float s = 0.0f;
        if (d < a.extent) {
            const float * tr = a.rel_table + static_cast<int64_t>(d) * a.n_rel;
            for (int32_t k = 0; k < a.n_rel; ++k) {
                s = fmaf(sr[k], tr[k], s);
            }
        }
        o[d] = s;
    }
}

// ---- Attention: blocks (KV head, query tile, key split); the tile's query vectors (rows x the KV head's group of
// Q heads) in shared memory, 32-key tiles of K and V (FP16, padded rows), lane j scores key j, online softmax a vector,
// lane l accumulates dims l + 32 i. Partials (o[hd], m, l) a (row, head, split); the combine adds the sink logit and
// the sigmoid gate ----

constexpr int32_t k_attn_threads = 128;

template <int HD>
__global__ __launch_bounds__(k_attn_threads) void attn_kernel(attn_args a, int32_t B, int32_t n_split, float * part) {
    constexpr int32_t DPL = HD / 32;
    constexpr int32_t QV  = k_attn_qv * 128 / HD;
    constexpr int32_t VPW = QV / 4;
    constexpr int32_t KW  = HD / 2 + 1; // u32 words a padded K / V row (odd: no bank conflicts)
    __shared__ float    sq[QV * HD];
    __shared__ uint32_t sk[32 * KW];
    __shared__ uint32_t sv[32 * KW];

    const int32_t tid  = static_cast<int32_t>(threadIdx.x);
    const int32_t lane = tid & 31;
    const int32_t warp = tid >> 5;
    const int32_t G    = a.n_q / a.n_kv;
    const int32_t Tq   = max(1, QV / G);
    const int32_t kvh  = static_cast<int32_t>(blockIdx.x);
    const int32_t r0   = static_cast<int32_t>(blockIdx.y) * Tq;
    const int32_t sp   = static_cast<int32_t>(blockIdx.z);
    if (r0 >= B) {
        return;
    }
    const int32_t r1   = min(B, r0 + Tq);
    const int32_t nv   = (r1 - r0) * G;
    const int32_t base = a.d_pos != nullptr ? a.d_pos[0] : a.host_pos;

    for (int32_t idx = tid; idx < nv * HD; idx += k_attn_threads) {
        const int32_t v = idx / HD, d = idx - (idx / HD) * HD;
        const int32_t t = v / G, g = v - (v / G) * G;
        sq[v * HD + d]  = a.q[static_cast<int64_t>(r0 + t) * a.ldq + (kvh * G + g) * HD + d];
    }

    const int32_t qlo  = base + r0, qhi = base + r1 - 1;
    const int32_t kmin = a.n_swa > 0 ? max(0, qlo - a.n_swa + 1) : 0;
    const int32_t len  = qhi - kmin + 1;
    const int32_t per  = (((len + n_split - 1) / n_split) + 31) & ~31;
    const int32_t ks   = kmin + sp * per;
    const int32_t ke   = min(qhi + 1, ks + per);

    float m[VPW], l[VPW], o[VPW][DPL];
#pragma unroll
    for (int vi = 0; vi < VPW; ++vi) {
        m[vi] = -INFINITY;
        l[vi] = 0.0f;
#pragma unroll
        for (int i = 0; i < DPL; ++i) {
            o[vi][i] = 0.0f;
        }
    }

    const uint32_t * kc32 = reinterpret_cast<const uint32_t *>(a.kc);
    const uint32_t * vc32 = reinterpret_cast<const uint32_t *>(a.vc);
    for (int32_t kt = ks; kt < ke; kt += 32) {
        __syncthreads();
        for (int32_t idx = tid; idx < 32 * (HD / 2); idx += k_attn_threads) {
            const int32_t j  = idx / (HD / 2);
            const int32_t wd = idx - j * (HD / 2);
            const int32_t kp = kt + j;
            uint32_t      kw = 0u, vw = 0u;
            if (kp < ke) {
                const int32_t cell = a.ring ? kp % a.cells : kp;
                const int64_t off  = (static_cast<int64_t>(kvh) * a.cells + cell) * (HD / 2) + wd;
                kw                 = kc32[off];
                vw                 = vc32[off];
            }
            sk[j * KW + wd] = kw;
            sv[j * KW + wd] = vw;
        }
        __syncthreads();
        const int32_t kp = kt + lane;
#pragma unroll
        for (int vi = 0; vi < VPW; ++vi) {
            const int32_t v = warp + 4 * vi;
            if (v >= nv) {
                continue;
            }
            const int32_t t   = v / G;
            const int32_t h   = kvh * G + (v - t * G);
            const int32_t row = r0 + t;
            const int32_t qp  = base + row;
            const bool    ok  = kp < ke && kp <= qp && (a.n_swa <= 0 || qp - kp < a.n_swa);
            float         s   = -INFINITY;
            if (ok) {
                const float * qv  = sq + v * HD;
                float         dot = 0.0f;
#pragma unroll 8
                for (int32_t wd = 0; wd < HD / 2; ++wd) {
                    const uint32_t kw = sk[lane * KW + wd];
                    dot = fmaf(qv[2 * wd], half_to_f32(static_cast<uint16_t>(kw & 0xffffu)), dot);
                    dot = fmaf(qv[2 * wd + 1], half_to_f32(static_cast<uint16_t>(kw >> 16)), dot);
                }
                const int32_t dp = min(qp - kp, a.extent);
                s = dot * a.scale + a.bias[(static_cast<int64_t>(row) * a.n_q + h) * a.bias_ld + dp];
            }
            const float mx    = warp_max(s);
            const float m_new = fmaxf(m[vi], mx);
            if (m_new == -INFINITY) {
                continue;
            }
            const float p    = ok ? expf(s - m_new) : 0.0f;
            const float corr = m[vi] == -INFINITY ? 0.0f : expf(m[vi] - m_new);
            l[vi]            = l[vi] * corr + warp_sum(p);
#pragma unroll
            for (int i = 0; i < DPL; ++i) {
                o[vi][i] *= corr;
            }
            for (int32_t j = 0; j < 32; ++j) {
                const float pj = __shfl_sync(0xffffffffu, p, j);
#pragma unroll
                for (int i = 0; i < DPL; ++i) {
                    const int32_t  d  = lane + 32 * i;
                    const uint32_t vw = sv[j * KW + (d >> 1)];
                    const float    vv = half_to_f32(static_cast<uint16_t>((d & 1) ? (vw >> 16) : (vw & 0xffffu)));
                    o[vi][i]          = fmaf(pj, vv, o[vi][i]);
                }
            }
            m[vi] = m_new;
        }
    }
#pragma unroll
    for (int vi = 0; vi < VPW; ++vi) {
        const int32_t v = warp + 4 * vi;
        if (v >= nv) {
            continue;
        }
        const int32_t t   = v / G;
        const int32_t h   = kvh * G + (v - t * G);
        const int32_t row = r0 + t;
        float *       pp  = part + ((static_cast<int64_t>(row) * a.n_q + h) * n_split + sp) * (HD + 2);
#pragma unroll
        for (int i = 0; i < DPL; ++i) {
            pp[lane + 32 * i] = o[vi][i];
        }
        if (lane == 0) {
            pp[HD]     = m[vi];
            pp[HD + 1] = l[vi];
        }
    }
}

// grid (n_q, B), hd threads: merge the splits with the sink logit, times sigmoid(gate)
__global__ __launch_bounds__(256) void attn_combine_kernel(attn_args a, int32_t n_split, const float * part,
                                                           float * out, int32_t ldo) {
    const int32_t h   = static_cast<int32_t>(blockIdx.x);
    const int32_t b   = static_cast<int32_t>(blockIdx.y);
    const int32_t d   = static_cast<int32_t>(threadIdx.x);
    const int32_t HD  = a.hd;
    const float * pp  = part + (static_cast<int64_t>(b) * a.n_q + h) * n_split * (HD + 2);
    const float   snk = a.sinks != nullptr ? a.sinks[static_cast<int64_t>(b) * a.ld_sink + h] : -INFINITY;
    float         M   = snk;
    for (int32_t s = 0; s < n_split; ++s) {
        M = fmaxf(M, pp[s * (HD + 2) + HD]);
    }
    float L = snk == -INFINITY ? 0.0f : expf(snk - M);
    float O = 0.0f;
    for (int32_t s = 0; s < n_split; ++s) {
        const float ms = pp[s * (HD + 2) + HD];
        if (ms == -INFINITY) {
            continue;
        }
        const float e = expf(ms - M);
        L += pp[s * (HD + 2) + HD + 1] * e;
        if (d < HD) {
            O += pp[s * (HD + 2) + d] * e;
        }
    }
    if (d < HD) {
        float r = L > 0.0f ? O / L : 0.0f;
        if (a.gate != nullptr) {
            r *= sigmoidf(a.gate[static_cast<int64_t>(b) * a.ldg + h * HD + d]);
        }
        out[static_cast<int64_t>(b) * ldo + h * HD + d] = r;
    }
}

// ---- MoE ----

// one warp a token: sigmoid probabilities, the top_k by probability + bias (ties: the lower id), normalized weights;
// ss: the warp's [n_exp] scratch
__device__ __forceinline__ void route_token(const float * logits, int32_t t, int32_t n_exp, int32_t top_k,
                                            const float * bias, float w_scale, int32_t * sel_e, float * sel_w,
                                            float * ss) {
    const int32_t lane = static_cast<int32_t>(threadIdx.x & 31);
    const float * lg   = logits + static_cast<int64_t>(t) * n_exp;
    for (int32_t e = lane; e < n_exp; e += 32) {
        ss[e] = sigmoidf(lg[e]) + (bias != nullptr ? bias[e] : 0.0f);
    }
    __syncwarp();
    float   wsum = 0.0f;
    float   wk   = 0.0f;
    int32_t ek   = 0;
    for (int32_t k = 0; k < top_k; ++k) {
        float   bv = -INFINITY;
        int32_t bi = 0x7fffffff;
        for (int32_t e = lane; e < n_exp; e += 32) {
            const float v = ss[e];
            if (v > bv || (v == bv && e < bi)) {
                bv = v;
                bi = e;
            }
        }
#pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            const float   ov = __shfl_xor_sync(0xffffffffu, bv, off);
            const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
            if (ov > bv || (ov == bv && oi < bi)) {
                bv = ov;
                bi = oi;
            }
        }
        const float p = sigmoidf(lg[bi]);
        if (lane == k) {
            wk = p;
            ek = bi;
        }
        wsum += p;
        if (lane == 0) {
            ss[bi] = -INFINITY;
        }
        __syncwarp();
    }
    if (lane < top_k) {
        float w = wk / (wsum + 1e-20f);
        if (w_scale != 0.0f && w_scale != 1.0f) {
            w *= w_scale;
        }
        sel_e[static_cast<int64_t>(t) * top_k + lane] = ek;
        sel_w[static_cast<int64_t>(t) * top_k + lane] = w;
    }
}

__global__ __launch_bounds__(256) void route_kernel(const float * logits, int32_t T, int32_t n_exp, int32_t top_k,
                                                    const float * bias, float w_scale, int32_t * sel_e,
                                                    float * sel_w) {
    __shared__ float s_sel[8][1024];
    const int32_t    warp = static_cast<int32_t>(threadIdx.x >> 5);
    const int32_t    t    = static_cast<int32_t>(blockIdx.x) * 8 + warp;
    if (t < T) {
        route_token(logits, t, n_exp, top_k, bias, w_scale, sel_e, sel_w, s_sel[warp]);
    }
}

// one block of nth threads: the tiles of this card's experts (counts, offsets, then the pairs)
__device__ __forceinline__ void build_tiles_block(const int32_t * sel_e, int32_t n_pairs, int32_t e0, int32_t e_n,
                                                  int32_t tb, int32_t max_tiles, int32_t * tiles, int32_t * tiles_n,
                                                  int32_t * s_cnt, int32_t * s_off, int32_t * s_cur, int32_t nth) {
    const int32_t      tid    = static_cast<int32_t>(threadIdx.x);
    constexpr int32_t  stride = 2 + k_moe_tb;
    for (int32_t e = tid; e < e_n; e += nth) {
        s_cnt[e] = 0;
        s_cur[e] = 0;
    }
    __syncthreads();
    for (int32_t p = tid; p < n_pairs; p += nth) {
        const int32_t e = sel_e[p] - e0;
        if (e >= 0 && e < e_n) {
            atomicAdd(&s_cnt[e], 1);
        }
    }
    __syncthreads();
    if (tid == 0) {
        int32_t nt = 0;
        for (int32_t e = 0; e < e_n; ++e) {
            s_off[e] = nt;
            const int32_t c = s_cnt[e];
            for (int32_t k = 0; k * tb < c; ++k) {
                if (nt < max_tiles) {
                    tiles[nt * stride]     = e0 + e;
                    tiles[nt * stride + 1] = min(tb, c - k * tb);
                }
                ++nt;
            }
        }
        tiles_n[0] = min(nt, max_tiles);
    }
    __syncthreads();
    for (int32_t p = tid; p < n_pairs; p += nth) {
        const int32_t e = sel_e[p] - e0;
        if (e >= 0 && e < e_n) {
            const int32_t slot = atomicAdd(&s_cur[e], 1);
            const int32_t t    = s_off[e] + slot / tb;
            if (t < max_tiles) {
                tiles[t * stride + 2 + (slot - (slot / tb) * tb)] = p;
            }
        }
    }
}

__global__ __launch_bounds__(1024) void build_tiles_kernel(const int32_t * sel_e, int32_t n_pairs, int32_t e0,
                                                           int32_t e_n, int32_t tb, int32_t max_tiles,
                                                           int32_t * tiles, int32_t * tiles_n) {
    __shared__ int32_t s_cnt[1024];
    __shared__ int32_t s_off[1024];
    __shared__ int32_t s_cur[1024];
    build_tiles_block(sel_e, n_pairs, e0, e_n, tb, max_tiles, tiles, tiles_n, s_cnt, s_off, s_cur, 1024);
}

// decode: warp t < T routes token t, then the block builds the tiles (44 KiB of shared memory: Pascal's 48 fit)
__global__ __launch_bounds__(256) void route_tiles_kernel(const float * logits, int32_t T, int32_t n_exp,
                                                          int32_t top_k, const float * bias, float w_scale,
                                                          int32_t * sel_e, float * sel_w, int32_t e0, int32_t e_n,
                                                          int32_t tb, int32_t max_tiles, int32_t * tiles,
                                                          int32_t * tiles_n) {
    __shared__ float   s_sel[8][1024];
    __shared__ int32_t s_cnt[1024];
    __shared__ int32_t s_off[1024];
    __shared__ int32_t s_cur[1024];
    const int32_t      warp = static_cast<int32_t>(threadIdx.x >> 5);
    if (warp < T) {
        route_token(logits, warp, n_exp, top_k, bias, w_scale, sel_e, sel_w, s_sel[warp]);
    }
    __syncthreads(); // sel_e (global) visible to the block
    build_tiles_block(sel_e, T * top_k, e0, e_n, tb, max_tiles, tiles, tiles_n, s_cnt, s_off, s_cur, 256);
}

// MODE 0: gate | up paired (one format) -> h = SITU; MODE 1: one matrix (gate when UP false) -> out; MODE 2: down
struct moe_kparams {
    const uint64_t * p0 = nullptr; // expert table of the matrix (gate, up or down)
    const uint64_t * p1 = nullptr; // MODE 0 split: up's table
    int64_t          rb = 0;
    int32_t          rows = 0, K = 0;
    int64_t          up_off = 0;  // MODE 0 fused: bytes from gate to up rows
    const int32_t *  tiles = nullptr; const int32_t * tiles_n = nullptr;
    const float *    x = nullptr; int32_t ldx = 0; int32_t top_k = 1; bool x_by_token = true;
    float *          out = nullptr; int32_t ldo = 0;
    const float *    sel_w = nullptr;
    float            beta = 1.0f, lb = 0.0f;
    // the experts' .scale: [n_expert][s_rows] (s_rows 1: one an expert; else one an output row, s1's at s1_off)
    const float *    s0 = nullptr; int32_t s0_rows = 0;
    const float *    s1 = nullptr; int32_t s1_rows = 0; int32_t s1_off = 0;
    const uint8_t *  xq = nullptr; // Q8 kernels: x's rows as Q8_1 ([rows of x][K / 32] blocks)
};

__device__ __forceinline__ float exp_scale(const float * s, int32_t s_rows, int32_t e, int32_t off, int32_t row) {
    return s[static_cast<int64_t>(e) * s_rows + (s_rows > 1 ? off + row : 0)];
}

__device__ __forceinline__ float situ(float g, float u, float beta, float lb) {
    const float act = beta * tanhf(g / beta) * sigmoidf(g);
    const float up  = lb > 0.0f ? lb * tanhf(u / lb) : u;
    return act * up;
}

// Q8: x from p.xq (Q8_1, dp4a; q8_fmt<F> only), else the F32 core
template <qfmt F, int NB, int MODE, bool Q8>
__global__ __launch_bounds__(k_gv_threads) void moe_kernel(moe_kparams p, const uint8_t * __restrict__ grids) {
    const int32_t tile = static_cast<int32_t>(blockIdx.y);
    if (tile >= p.tiles_n[0]) {
        return;
    }
    constexpr int32_t stride = 2 + k_moe_tb;
    const int32_t *   tt     = p.tiles + tile * stride;
    const int32_t     e      = tt[0];
    const int32_t     n      = tt[1];
    const int32_t     warp   = static_cast<int32_t>(threadIdx.x >> 5);
    const int32_t     lane   = static_cast<int32_t>(threadIdx.x & 31);
    const int32_t     row    = static_cast<int32_t>(blockIdx.x) * k_gv_rows + warp;
    const bool        ok     = row < p.rows;
    const uint8_t *   base   = reinterpret_cast<const uint8_t *>(p.p0[e]);
    const uint8_t *   w0     = base + static_cast<int64_t>(ok ? row : 0) * p.rb;
    const uint8_t *   w1     = nullptr;
    if constexpr (MODE == 0) {
        w1 = (p.p1 != nullptr ? reinterpret_cast<const uint8_t *>(p.p1[e]) : base + p.up_off) +
             static_cast<int64_t>(ok ? row : 0) * p.rb;
    }
    int32_t pair[NB];
    float   acc0[NB], acc1[NB];
    if constexpr (Q8) {
        static_assert(q8_fmt<F>(), "moe_kernel: Q8 x needs a q8_fmt weight format");
        (void) grids;
        const int64_t   xrb = static_cast<int64_t>(p.K >> 5) * k_q8_blk_bytes;
        const uint8_t * xr[NB];
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            pair[b] = b < n ? tt[2 + b] : -1;
            xr[b]   = pair[b] < 0 ? nullptr
                                  : p.xq + static_cast<int64_t>(p.x_by_token ? pair[b] / p.top_k : pair[b]) * xrb;
        }
        gq_rows<F, NB, MODE == 0>(w0, w1, ok, p.K, n, [&](int b) { return xr[b]; }, acc0, acc1);
    } else {
        const float * xr[NB];
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            pair[b] = b < n ? tt[2 + b] : -1;
            xr[b]   = pair[b] < 0 ? nullptr
                                  : p.x + static_cast<int64_t>(p.x_by_token ? pair[b] / p.top_k : pair[b]) * p.ldx;
        }
        gv_rows<F, NB, MODE == 0>(
            w0, w1, ok, p.K, n,
            [&](int b, int32_t sb) { return reinterpret_cast<const float4 *>(xr[b] + static_cast<int64_t>(sb) * 32); },
            grids, acc0, acc1);
    }
    if (ok && lane == 0) {
#pragma unroll
        for (int b = 0; b < NB; ++b) {
            if (b >= n) {
                break;
            }
            float v = acc0[b];
            if (p.s0 != nullptr) {
                v *= exp_scale(p.s0, p.s0_rows, e, 0, row);
            }
            if constexpr (MODE == 0) {
                float u = acc1[b];
                if (p.s1 != nullptr) {
                    u *= exp_scale(p.s1, p.s1_rows, e, p.s1_off, row);
                }
                v = situ(v, u, p.beta, p.lb);
            } else if constexpr (MODE == 2) {
                v = p.sel_w[pair[b]] * v;
            }
            p.out[static_cast<int64_t>(pair[b]) * p.ldo + row] = v;
        }
    }
}

__global__ void situ_combine_kernel(float * h, const float * u, int64_t n, float beta, float lb) {
    const int64_t i = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        h[i] = situ(h[i], u[i], beta, lb);
    }
}

__global__ void moe_sum_kernel(const float * y, const int32_t * sel_e, int32_t top_k, int32_t e0, int32_t e_n,
                               float * out, int32_t D) {
    const int32_t t = static_cast<int32_t>(blockIdx.y);
    const int32_t i = static_cast<int32_t>(blockIdx.x * blockDim.x + threadIdx.x);
    if (i >= D) {
        return;
    }
    float s = 0.0f;
    for (int32_t k = 0; k < top_k; ++k) {
        const int32_t pr = t * top_k + k;
        const int32_t e  = sel_e[pr];
        if (e >= e0 && e < e0 + e_n) {
            s += y[static_cast<int64_t>(pr) * D + i];
        }
    }
    out[static_cast<int64_t>(t) * D + i] = s;
}

// ---- Head ----

__global__ __launch_bounds__(1024) void argmax_softcap_kernel(float * logits, int32_t n, int32_t vocab_off,
                                                              int32_t n_valid, float cap, int32_t * d_id,
                                                              float * d_val) {
    __shared__ float   s_v[32];
    __shared__ int32_t s_i[32];
    const int32_t      b    = static_cast<int32_t>(blockIdx.x);
    const int32_t      tid  = static_cast<int32_t>(threadIdx.x);
    float *            lg   = logits + static_cast<int64_t>(b) * n;
    float              bv   = -INFINITY;
    int32_t            bi   = 0x7fffffff;
    for (int32_t i = tid; i < n; i += 1024) {
        if (vocab_off + i >= n_valid) {
            break;
        }
        float v = lg[i];
        if (cap > 0.0f) {
            v     = cap * tanhf(v / cap);
            lg[i] = v;
        }
        if (v > bv || (v == bv && vocab_off + i < bi)) {
            bv = v;
            bi = vocab_off + i;
        }
    }
#pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        const float   ov = __shfl_xor_sync(0xffffffffu, bv, off);
        const int32_t oi = __shfl_xor_sync(0xffffffffu, bi, off);
        if (ov > bv || (ov == bv && oi < bi)) {
            bv = ov;
            bi = oi;
        }
    }
    if ((tid & 31) == 0) {
        s_v[tid >> 5] = bv;
        s_i[tid >> 5] = bi;
    }
    __syncthreads();
    if (tid == 0) {
        for (int32_t w = 1; w < 32; ++w) {
            if (s_v[w] > bv || (s_v[w] == bv && s_i[w] < bi)) {
                bv = s_v[w];
                bi = s_i[w];
            }
        }
        d_id[b]  = bi;
        d_val[b] = bv;
    }
}

// one block of 32 threads on the exchange channel (flag pair k_ar_blocks): lane b < B holds row b
__global__ void argmax_exchange_kernel(p2p_card p2p, const int32_t * d_id, const float * d_val, int32_t B,
                                       int32_t * dst) {
    __shared__ uint32_t s_seq;
    const int32_t       lane = static_cast<int32_t>(threadIdx.x);
    const int32_t       ch   = k_ar_blocks;
    if (lane == 0) {
        const uint32_t seq = p2p.seq_dev[ch] + 1u;
        p2p.seq_dev[ch]    = seq;
        s_seq              = seq;
        if (seq >= 3u) {
            while (static_cast<int32_t>(p2p_load_u32(p2p.flag_rem + ch * k_flag_stride + 1) - (seq - 2u)) < 0) {
            }
#ifndef FNFL_HIP
            __threadfence_system();
#endif
        }
    }
    __syncthreads();
    const uint32_t seq  = s_seq;
    float *        mine = p2p.xbuf + (seq & 1u) * 2 * k_max_b;
    const float *  peer = p2p.peer_xbuf + (seq & 1u) * 2 * k_max_b;
    if (lane < B) {
        p2p_store_u32(reinterpret_cast<uint32_t *>(mine + 2 * lane), __float_as_uint(d_val[lane]));
        p2p_store_u32(reinterpret_cast<uint32_t *>(mine + 2 * lane + 1), static_cast<uint32_t>(d_id[lane]));
    }
#ifdef FNFL_HIP
    fnfl_hip_store_fence();
#endif
    __threadfence_system();
    __syncthreads();
    if (lane == 0) {
        p2p_store_u32(p2p.flag_loc + ch * k_flag_stride, seq);
        while (static_cast<int32_t>(p2p_load_u32(p2p.flag_rem + ch * k_flag_stride) - seq) < 0) {
        }
#ifndef FNFL_HIP
        __threadfence_system();
#endif
    }
    __syncthreads();
    if (lane < B) {
        const float   pv = __uint_as_float(p2p_load_u32(reinterpret_cast<const uint32_t *>(peer + 2 * lane)));
        const int32_t pi = static_cast<int32_t>(p2p_load_u32(reinterpret_cast<const uint32_t *>(peer + 2 * lane + 1)));
        const float   mv = d_val[lane];
        const int32_t mi = d_id[lane];
        dst[lane]        = (pv > mv || (pv == mv && pi < mi)) ? pi : mi;
    }
    __syncthreads();
    if (lane == 0) {
        p2p_store_u32(p2p.flag_loc + ch * k_flag_stride + 1, seq);
    }
}

__global__ void copy_ids_kernel(const int32_t * src, int32_t * dst, int32_t B) {
    const int32_t i = static_cast<int32_t>(threadIdx.x);
    if (i < B) {
        dst[i] = src[i];
    }
}

uint32_t blocks_for(int64_t n, int32_t threads) {
    return static_cast<uint32_t>((n + threads - 1) / threads);
}

} // namespace

// ================================ host launchers ================================

bool build_grids(uint8_t * out) {
    std::memset(out, 0, k_grid_bytes);
    std::memcpy(out + k_grid_iq2xxs, fn::experts::iq2xxs_grid, sizeof(uint64_t) * 256);
    std::memcpy(out + k_grid_iq2xs, fn::experts::iq2xs_grid, sizeof(uint64_t) * 512);
    std::memcpy(out + k_grid_iq2s, fn::experts::iq2s_grid, sizeof(uint64_t) * 1024);
    std::memcpy(out + k_grid_iq3xxs, fn::experts::iq3xxs_grid, sizeof(uint32_t) * 256);
    std::memcpy(out + k_grid_iq3s, fn::experts::iq3s_grid, sizeof(uint32_t) * 512);
    uint64_t sum = 0;
    for (int32_t e = 0; e < 2048; ++e) {
        uint64_t v = 0;
        for (int32_t k = 0; k < 8; ++k) {
            const uint32_t code = (static_cast<uint32_t>(k_iq1s_codes[e]) >> (2 * k)) & 3u;
            const uint64_t byte = static_cast<uint64_t>(static_cast<uint8_t>(static_cast<int32_t>(code) - 1));
            v |= byte << (8 * k);
        }
        sum += v;
        std::memcpy(out + k_grid_iq1s + 8 * e, &v, sizeof(v));
    }
    return sum == k_iq1s_sum;
}

bool q8_capable(qfmt f) {
    if (f == qfmt::nvfp4) {
        // Hardware benchmarks on RDNA2 (gfx1030) and Volta (sm_70) show the fast bitwise E2M1->FP16 F32 path
        // outperforms Q8_1 dp4a on NVFP4 MoE experts while keeping exact F32 precision. Allow opt-in via env.
        static const bool nvfp4_dp4a = []() {
            const char * v = std::getenv("FNFL_INK_NVFP4_DP4A");
            return v != nullptr && std::strcmp(v, "1") == 0;
        }();
        return nvfp4_dp4a;
    }
    return with_q8_fmt(f, [](auto) {});
}

void gemv(const qmat & w, const float * x, int32_t ldx, float * y, int32_t ldy, int32_t B, const uint8_t * grids,
          void * stream, q8_buf q8) {
    if (w.rows <= 0 || B <= 0) {
        return;
    }
    const cudaStream_t st = to_stream(stream);
    const uint32_t     gx = blocks_for(w.rows, k_gv_rows);
    if (B <= k_max_b && q8_fits(q8, w.fmt, B, w.cols, q8.bytes)) {
        q8_quant_args qa;
        qa.n    = 1;
        qa.s[0] = {x, ldx, w.cols, q8.p};
        launch_quant_q8(qa, B, st);
        with_q8_fmt(w.fmt, [&](auto f) {
            with_nb(B, [&](auto nb) {
                gemv_q8_kernel<decltype(f)::value, decltype(nb)::value><<<gx, k_gv_threads, 0, st>>>(
                    w.data, w.row_bytes, w.rows, w.cols, q8.p, B, y, ldy, w.scale, w.scale_n);
            });
        });
        return;
    }
    with_fmt(w.fmt, [&](auto f) {
        with_nb(B, [&](auto nb) {
            gemv_kernel<decltype(f)::value, decltype(nb)::value><<<gx, k_gv_threads, 0, st>>>(
                w.data, w.row_bytes, w.rows, w.cols, x, ldx, B, y, ldy, w.scale, w.scale_n, grids);
        });
    });
}

void gemv_multi(const gemv_job * jobs, int32_t n, int32_t ldx, int32_t B, const uint8_t * grids, void * stream,
                q8_buf q8) {
    if (B <= 0) {
        return;
    }
    const cudaStream_t st = to_stream(stream);
    bool               done[64] = {};
    n = std::min<int32_t>(n, 64);
    // the Q8_1 rows of each distinct (x, K) of the q8 jobs: slots in the scratch, quantized in one launch
    const uint8_t * jxq[64] = {};
    if (q8.p != nullptr && B <= k_max_b) {
        q8_quant_args qa;
        int64_t       off = 0;
        for (int32_t j = 0; j < n; ++j) {
            const qmat * w = jobs[j].w;
            if (w == nullptr || w->rows <= 0 || !q8_fits(q8, w->fmt, B, w->cols, q8.bytes)) {
                continue;
            }
            int32_t s = -1;
            for (int32_t i = 0; i < qa.n; ++i) {
                if (qa.s[i].x == jobs[j].x && qa.s[i].K == w->cols) {
                    s = i;
                }
            }
            if (s < 0) {
                const int64_t need = q8_bytes(B, w->cols);
                if (qa.n >= k_gemv_jobs || off + need > q8.bytes) {
                    continue; // no room: this job keeps the F32 path
                }
                s       = qa.n++;
                qa.s[s] = {jobs[j].x, ldx, w->cols, q8.p + off};
                off += (need + 255) & ~static_cast<int64_t>(255);
            }
            jxq[j] = qa.s[s].dst;
        }
        launch_quant_q8(qa, B, st);
    }
    for (int32_t i = 0; i < n; ++i) {
        if (done[i] || jobs[i].w == nullptr || jobs[i].w->rows <= 0) {
            done[i] = true;
            continue;
        }
        const qfmt      f  = jobs[i].w->fmt;
        const int32_t   K  = jobs[i].w->cols;
        const bool      qx = jxq[i] != nullptr;
        gemv_multi_args a;
        int32_t         nblk = 0;
        for (int32_t j = i; j < n && a.n < k_gemv_jobs; ++j) {
            const qmat * w = jobs[j].w;
            if (done[j] || w == nullptr || w->rows <= 0 || w->fmt != f || w->cols != K || (jxq[j] != nullptr) != qx) {
                continue;
            }
            done[j]          = true;
            const int32_t m  = a.n++;
            a.w[m]           = w->data;
            a.rb[m]          = w->row_bytes;
            a.rows[m]        = w->rows;
            a.x[m]           = jobs[j].x;
            a.xq[m]          = jxq[j];
            a.y[m]           = jobs[j].y;
            a.ldy[m]         = jobs[j].ldy;
            a.scale[m]       = w->scale;
            a.scale_n[m]     = w->scale_n;
            a.blk0[m]        = nblk;
            nblk += static_cast<int32_t>(blocks_for(w->rows, k_gv_rows));
        }
        a.blk0[a.n] = nblk;
        if (qx) {
            with_q8_fmt(f, [&](auto fc) {
                with_nb(B, [&](auto nb) {
                    gemv_multi_q8_kernel<decltype(fc)::value, decltype(nb)::value>
                        <<<static_cast<uint32_t>(nblk), k_gv_threads, 0, st>>>(a, K, B);
                });
            });
            continue;
        }
        with_fmt(f, [&](auto fc) {
            with_nb(B, [&](auto nb) {
                gemv_multi_kernel<decltype(fc)::value, decltype(nb)::value>
                    <<<static_cast<uint32_t>(nblk), k_gv_threads, 0, st>>>(a, K, ldx, B, grids);
            });
        });
    }
}

void matmul(const gemm_scratch & s, const qmat & w, const float * x, int32_t ldx, float * y, int32_t ldy, int32_t T,
            const uint8_t * grids, void * stream) {
    if (T <= 0 || w.rows <= 0) {
        return;
    }
    if (T <= k_max_b) {
        gemv(w, x, ldx, y, ldy, T, grids, stream, s.q8);
        return;
    }
    const cudaStream_t st    = to_stream(stream);
    const float        alpha = 1.0f;
    const float        beta  = 0.0f;
#ifdef FNFL_HIP
    const auto algo = HIPBLAS_GEMM_DEFAULT;
#else
    const auto algo = CUBLAS_GEMM_DEFAULT;
#endif
    // row-major Y[T, M] = X[T, K] W[M, K]^T; column-major: Y^T (M x T, ldc ldy) = W (op T, lda K) X^T (ldb ldx)
    if (w.fmt == qfmt::f32) {
        (void) cublasGemmEx(static_cast<cublasHandle_t>(s.blas), CUBLAS_OP_T, CUBLAS_OP_N, w.rows, T, w.cols, &alpha,
                            w.data, CUDA_R_32F, w.cols, x, CUDA_R_32F, ldx, &beta, y, CUDA_R_32F, ldy,
                            CUBLAS_COMPUTE_32F, algo);
    } else {
        const uint16_t * wf = nullptr;
        if (w.fmt == qfmt::f16) {
            wf = reinterpret_cast<const uint16_t *>(w.data);
        } else {
            const int64_t nsb = static_cast<int64_t>(w.rows) * (w.cols >> 5);
            with_fmt(w.fmt, [&](auto f) {
                dequant_f16_kernel<decltype(f)::value>
                    <<<blocks_for(nsb, 256), 256, 0, st>>>(w.data, w.row_bytes, w.rows, w.cols, s.w_f16, grids);
            });
            wf = s.w_f16;
        }
        act_to_f16_kernel<<<static_cast<uint32_t>(T), 256, 0, st>>>(x, ldx, w.cols, s.a_f16, s.a_scale);
        fn::blas_prefill::gemm_f16_to_f32(static_cast<cublasHandle_t>(s.blas), wf, s.a_f16, w.rows, T, w.cols, y, ldy,
                                          s.a_scale, st);
    }
    if (w.scale != nullptr) {
        const dim3 gr(blocks_for(w.rows, 256), static_cast<uint32_t>(T));
        scale_out_kernel<<<gr, 256, 0, st>>>(y, ldy, w.rows, w.scale, w.scale_n);
    }
}

void embed_rows(const qmat & table, int32_t vocab_off, const int32_t * d_tok, int32_t B, float * out, int32_t ldo,
                const uint8_t * grids, void * stream) {
    with_fmt(table.fmt, [&](auto f) {
        embed_kernel<decltype(f)::value><<<static_cast<uint32_t>(B), 256, 0, to_stream(stream)>>>(
            table.data, table.row_bytes, table.rows, table.cols, vocab_off, d_tok, out, ldo, grids);
    });
}

void rms_rows(const float * x, int32_t ldx, const float * w, float eps, float * y, int32_t ldy, int32_t B, int32_t n,
              void * stream) {
    rms_rows_kernel<<<static_cast<uint32_t>(B), 256, 0, to_stream(stream)>>>(x, ldx, w, eps, y, ldy, n);
}

void add_rows(float * y, const float * a, const float * b, int32_t B, int32_t n, void * stream) {
    const int64_t tot = static_cast<int64_t>(B) * n;
    add_rows_kernel<<<blocks_for(tot, 256), 256, 0, to_stream(stream)>>>(y, a, b, tot);
}

void copy_rows(float * dst, const float * src, int32_t B, int32_t n, void * stream) {
    const int64_t tot = static_cast<int64_t>(B) * n;
    copy_rows_kernel<<<blocks_for(tot, 256), 256, 0, to_stream(stream)>>>(dst, src, tot);
}

void all_reduce(const p2p_card * p2p, float * buf, int32_t B, int32_t D, void * stream) {
    if (p2p == nullptr) {
        return;
    }
    all_reduce_kernel<<<k_ar_blocks, k_ar_threads, 0, to_stream(stream)>>>(*p2p, buf, B * D / 4);
}

void mix(const mix_args & a, int32_t B, void * stream) {
    mix_kernel<<<static_cast<uint32_t>(B), 256, 0, to_stream(stream)>>>(a);
}

void ctrl_prep(const float * cur, const float * msg, float * g2, int32_t B, int32_t D, void * stream) {
    ctrl_prep_kernel<<<static_cast<uint32_t>(B), 256, 0, to_stream(stream)>>>(cur, msg, g2, D);
}

void ctrl_apply(const float * cur, const float * msg, const float * gain, const float * forget, float * out, int32_t B,
                int32_t D, void * stream) {
    const int64_t n = static_cast<int64_t>(B) * D;
    ctrl_apply_kernel<<<blocks_for(n, 256), 256, 0, to_stream(stream)>>>(cur, msg, gain, forget, out, n);
}

void conv(const conv_args & a, int32_t B, void * stream) {
    conv_kernel<<<blocks_for(a.n_ch, 256), 256, 0, to_stream(stream)>>>(a, B);
}

void conv2(const conv_args & a, const conv_args & b, int32_t B, void * stream) {
    const dim3 gr(blocks_for(std::max(a.n_ch, b.n_ch), 256), 2);
    conv2_kernel<<<gr, 256, 0, to_stream(stream)>>>(a, b, B);
}

void conv_commit_all(float * conv_all, const float * conv_ext, int32_t n_slot, int32_t conv_ch, int32_t L,
                     const int32_t * d_n, int32_t host_n, void * stream) {
    const dim3 gr(blocks_for(conv_ch, 256), static_cast<uint32_t>(n_slot));
    conv_commit_kernel<<<gr, 256, 0, to_stream(stream)>>>(conv_all, conv_ext, conv_ch, L, d_n, host_n);
}

void qkv_post(const qkv_post_args & a, int32_t B, void * stream) {
    const cudaStream_t st = to_stream(stream);
    const int32_t      th = std::max<int32_t>(32, ((std::max(a.hd, a.n_rel) + 31) / 32) * 32);
    qkv_post_kernel<<<dim3(static_cast<uint32_t>(2 * a.n_q + 2 * a.n_kv), static_cast<uint32_t>(B)),
                      static_cast<uint32_t>(th), 0, st>>>(a);
    rel_bias_kernel<<<dim3(static_cast<uint32_t>(B), static_cast<uint32_t>(a.n_q)), 256, 0, st>>>(a);
}

int64_t attn_part_floats(int32_t B, int32_t n_q, int32_t hd, int32_t n_split) {
    return static_cast<int64_t>(B) * n_q * n_split * (hd + 2);
}

void attention(const attn_args & a, int32_t B, int32_t n_split, float * part, float * out, int32_t ldo, void * stream) {
    const cudaStream_t st = to_stream(stream);
    const int32_t      G  = a.n_q / a.n_kv;
    auto launch = [&](auto hd_c) {
        constexpr int32_t HD = decltype(hd_c)::value;
        constexpr int32_t QV = k_attn_qv * 128 / HD;
        const int32_t     Tq = std::max(1, QV / G);
        const dim3        gr(static_cast<uint32_t>(a.n_kv), static_cast<uint32_t>((B + Tq - 1) / Tq),
                             static_cast<uint32_t>(n_split));
        attn_kernel<HD><<<gr, k_attn_threads, 0, st>>>(a, B, n_split, part);
    };
    if (a.hd == 64) {
        launch(std::integral_constant<int32_t, 64>{});
    } else { // 128 (the loader accepts 64 and 128 only: hd 256 would need > 48 KiB of shared memory on Pascal)
        launch(std::integral_constant<int32_t, 128>{});
    }
    attn_combine_kernel<<<dim3(static_cast<uint32_t>(a.n_q), static_cast<uint32_t>(B)),
                          static_cast<uint32_t>(((a.hd + 31) / 32) * 32), 0, st>>>(a, n_split, part, out, ldo);
}

void route(const float * logits, int32_t T, int32_t n_exp, int32_t top_k, const float * bias, float w_scale,
           int32_t * sel_e, float * sel_w, void * stream) {
    route_kernel<<<blocks_for(T, 8), 256, 0, to_stream(stream)>>>(logits, T, n_exp, top_k, bias, w_scale, sel_e,
                                                                    sel_w);
}

void build_tiles(const int32_t * sel_e, int32_t n_pairs, int32_t e0, int32_t e_n, int32_t tb, int32_t max_tiles,
                 int32_t * tiles, int32_t * tiles_n, void * stream) {
    build_tiles_kernel<<<1, 1024, 0, to_stream(stream)>>>(sel_e, n_pairs, e0, e_n, tb, max_tiles, tiles, tiles_n);
}

void route_tiles(const float * logits, int32_t T, int32_t n_exp, int32_t top_k, const float * bias, float w_scale,
                 int32_t * sel_e, float * sel_w, int32_t e0, int32_t e_n, int32_t tb, int32_t max_tiles,
                 int32_t * tiles, int32_t * tiles_n, void * stream) {
    if (T > 8 || n_exp > 1024 || e_n > 1024) {
        route(logits, T, n_exp, top_k, bias, w_scale, sel_e, sel_w, stream);
        build_tiles(sel_e, T * top_k, e0, e_n, tb, max_tiles, tiles, tiles_n, stream);
        return;
    }
    route_tiles_kernel<<<1, 256, 0, to_stream(stream)>>>(logits, T, n_exp, top_k, bias, w_scale, sel_e, sel_w, e0,
                                                           e_n, tb, max_tiles, tiles, tiles_n);
}

namespace {

// moe_kernel<F, nb, MODE> with Q8_1 x (p.xq) when q8 and F is a q8 format, else with F32 x
template <int MODE>
void launch_moe(qfmt f, int32_t nb, bool q8, const moe_kparams & p, dim3 gr, const uint8_t * grids,
                cudaStream_t st) {
    if (q8) {
        const bool done = with_q8_fmt(f, [&](auto fc) {
            with_nb(nb, [&](auto n) {
                moe_kernel<decltype(fc)::value, decltype(n)::value, MODE, true><<<gr, k_gv_threads, 0, st>>>(p, grids);
            });
        });
        if (done) {
            return;
        }
    }
    with_fmt(f, [&](auto fc) {
        with_nb(nb, [&](auto n) {
            moe_kernel<decltype(fc)::value, decltype(n)::value, MODE, false><<<gr, k_gv_threads, 0, st>>>(p, grids);
        });
    });
}

} // namespace

void moe_experts(const moe_args & a, int32_t nb, const uint8_t * grids, void * stream) {
    const cudaStream_t st       = to_stream(stream);
    const bool         same_fmt = a.fused || a.gate.fmt == a.up.fmt;
    // the Q8_1 scratch (decode): x [T, D] at 0, h [n_pairs, n_ff] from h_off; each matrix of a q8 format a dp4a
    // product when its rows fit
    const int32_t T       = a.top_k > 0 ? a.n_pairs / a.top_k : 0;
    const int64_t h_off   = (q8_bytes(T, a.D) + 255) & ~static_cast<int64_t>(255);
    const bool    dec     = T > 0 && T <= k_max_b && a.n_pairs == T * a.top_k;
    const bool    q8_gate = dec && q8_fits(a.q8, a.gate.fmt, T, a.D, a.q8.bytes);
    const bool    q8_up   = dec && !same_fmt && q8_fits(a.q8, a.up.fmt, T, a.D, a.q8.bytes);
    const bool    q8_down = dec && a.q8.bytes > h_off && q8_fits(a.q8, a.down.fmt, a.n_pairs, a.n_ff, a.q8.bytes - h_off);
    if (q8_gate || q8_up) {
        q8_quant_args qa;
        qa.n    = 1;
        qa.s[0] = {a.x, a.ldx, a.D, a.q8.p};
        launch_quant_q8(qa, T, st);
    }
    moe_kparams p;
    p.tiles   = a.tiles;
    p.tiles_n = a.tiles_n;
    p.top_k   = a.top_k;
    p.beta    = a.beta;
    p.lb      = a.lb;
    p.sel_w   = a.sel_w;
    const dim3 gr_gu(blocks_for(a.n_ff, k_gv_rows), static_cast<uint32_t>(a.max_tiles));
    // gate | up -> h
    p.x          = a.x;
    p.ldx        = a.ldx;
    p.xq         = a.q8.p;
    p.x_by_token = true;
    p.rows       = a.n_ff;
    p.K          = a.D;
    p.rb         = a.gate.row_bytes;
    p.p0         = a.gate.ptr;
    p.s0         = a.gate.scale;
    p.s0_rows    = a.gate.scale_rows;
    if (same_fmt) {
        p.p1     = a.fused ? nullptr : a.up.ptr;
        p.up_off = a.fused ? static_cast<int64_t>(a.n_ff) * a.gate.row_bytes : 0;
        // fused: one scale tensor over the 2 n_ff rows (up's rows from n_ff)
        p.s1      = a.fused ? a.gate.scale : a.up.scale;
        p.s1_rows = a.fused ? a.gate.scale_rows : a.up.scale_rows;
        p.s1_off  = a.fused && a.gate.scale_rows > 1 ? a.n_ff : 0;
        p.out     = a.h;
        p.ldo     = a.n_ff;
        launch_moe<0>(a.gate.fmt, nb, q8_gate, p, gr_gu, grids, st);
    } else {
        p.out = a.h;
        p.ldo = a.n_ff;
        launch_moe<1>(a.gate.fmt, nb, q8_gate, p, gr_gu, grids, st);
        p.p0      = a.up.ptr;
        p.rb      = a.up.row_bytes;
        p.out     = a.h2;
        p.s0      = a.up.scale;
        p.s0_rows = a.up.scale_rows;
        launch_moe<1>(a.up.fmt, nb, q8_up, p, gr_gu, grids, st);
        // h = SITU(h, h2) over every pair row (rows of pairs without a tile on this card are never read)
        const int64_t n = static_cast<int64_t>(a.n_pairs) * a.n_ff;
        situ_combine_kernel<<<blocks_for(n, 256), 256, 0, st>>>(a.h, a.h2, n, a.beta, a.lb);
    }
    // down: h -> y (weighted); Q8_1 h: every pair row (rows of pairs without a tile here are quantized, never read)
    if (q8_down) {
        q8_quant_args qa;
        qa.n    = 1;
        qa.s[0] = {a.h, a.n_ff, a.n_ff, a.q8.p + h_off};
        launch_quant_q8(qa, a.n_pairs, st);
    }
    moe_kparams q = p;
    q.p0          = a.down.ptr;
    q.p1          = nullptr;
    q.s0          = a.down.scale;
    q.s0_rows     = a.down.scale_rows;
    q.s1          = nullptr;
    q.rb          = a.down.row_bytes;
    q.rows        = a.D;
    q.K           = a.n_ff;
    q.x           = a.h;
    q.ldx         = a.n_ff;
    q.xq          = q8_down ? a.q8.p + h_off : nullptr;
    q.x_by_token  = false;
    q.out         = a.y;
    q.ldo         = a.D;
    const dim3 gr_dn(blocks_for(a.D, k_gv_rows), static_cast<uint32_t>(a.max_tiles));
    launch_moe<2>(a.down.fmt, nb, q8_down, q, gr_dn, grids, st);
}

void moe_sum(const float * y, const int32_t * sel_e, int32_t top_k, int32_t e0, int32_t e_n, float * out, int32_t T,
             int32_t D, void * stream) {
    const dim3 gr(blocks_for(D, 256), static_cast<uint32_t>(T));
    moe_sum_kernel<<<gr, 256, 0, to_stream(stream)>>>(y, sel_e, top_k, e0, e_n, out, D);
}

void argmax_softcap(float * logits, int32_t B, int32_t n, int32_t vocab_off, int32_t n_valid, float cap,
                    int32_t * d_id, float * d_val, void * stream) {
    argmax_softcap_kernel<<<static_cast<uint32_t>(B), 1024, 0, to_stream(stream)>>>(logits, n, vocab_off, n_valid,
                                                                                     cap, d_id, d_val);
}

void argmax_exchange(const p2p_card * p2p, const int32_t * d_id, const float * d_val, int32_t B, int32_t * dst,
                     void * stream) {
    if (p2p == nullptr) {
        copy_ids_kernel<<<1, 32, 0, to_stream(stream)>>>(d_id, dst, B);
        return;
    }
    argmax_exchange_kernel<<<1, 32, 0, to_stream(stream)>>>(*p2p, d_id, d_val, B, dst);
}

} // namespace fn::inkling2::kern

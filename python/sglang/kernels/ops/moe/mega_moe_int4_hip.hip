#include <hip/hip_runtime.h>
#include <cstdint>
#include <cmath>
static __device__ __forceinline__ uint32_t swar_u4_to_i8(uint32_t x4) {
    return (((x4 & 0x0F0F0F0Fu) | 0x80808080u) - 0x08080808u) ^ 0x80808080u;
}

static __device__ __forceinline__ float bf16_to_f32(uint16_t h) {
    union { uint32_t u; float f; } v;
    v.u = ((uint32_t)h) << 16;
    return v.f;
}
static __device__ __forceinline__ uint16_t f32_to_bf16(float f) {
    union { uint32_t u; float f; } v;
    v.f = f;
    uint32_t lsb = (v.u >> 16) & 1u;
    v.u += 0x7FFFu + lsb;
    return (uint16_t)(v.u >> 16);
}

// Per-group-128 activation quantize: [M, K] bf16 -> [M, K] int8 + [M, K/128] fp32 scale
// Also packs K in even/odd interleaved nibble-aligned order for 2-op sdot4!
// Wait: uint32 weight holds nibbles [n0, n1, n2, n3, n4, n5, n6, n7] at bits [0..3, 4..7, ..., 28..31].
// Even nibbles: (w & 0x0F0F0F0F) holds bytes [n0, n2, n4, n6] in [0..15]!
// Subtract 0x08080808 -> signed int8 bytes [n0-8, n2-8, n4-8, n6-8] in [-8..7] with ZERO borrow between bytes!
// Odd nibbles: ((w >> 4) & 0x0F0F0F0F) - 0x08080808 -> signed int8 bytes [n1-8, n3-8, n5-8, n7-8]!
// So if quant_x packs each 8 consecutive x values into x_even=[x0,x2,x4,x6] and x_odd=[x1,x3,x5,x7] (2 int32s),
// then 1 uint32 weight (8 int4s) dot 8 int8 activations = JUST 2 sdot4 instructions!!
__global__ __launch_bounds__(256)
void quant_x_g128_eo_hip(
    const uint16_t* __restrict__ x,      // [M, K] bf16
    uint32_t*       __restrict__ x_eo,   // [M, K/4] uint32: for each 8 elems, 2 uint32: [e0,e2,e4,e6], [e1,e3,e5,e7]
    float*          __restrict__ x_sc,   // [M, K/128] fp32
    int M, int K
) {
    // 1 warp (64 lanes) per (m, group_of_128): each lane handles 2 elems (even, odd), 4 lanes share 1 word?
    // Even simpler: 16 lanes per group of 128 -> each lane handles 8 consecutive elems!
    // 4 warps = 256 threads = 16 groups/block -> 1 block handles ALL 16 groups of K=2048 for 1 token m!
    int m = blockIdx.x;
    int grp = threadIdx.x >> 4;   // 0..15 (for K=2048, or blockIdx.y*16 + grp)
    int lane = threadIdx.x & 15;  // 0..15 (16 lanes * 8 elems = 128 elems)
    int ng = K >> 7;
    int g_idx = blockIdx.y * 16 + grp;
    if (g_idx >= ng) return;

    int k_off = g_idx * 128 + lane * 8;
    const uint4* xp = reinterpret_cast<const uint4*>(x + (int64_t)m * K + k_off);
    uint4 v = *xp;
    const uint32_t* p = reinterpret_cast<const uint32_t*>(&v);
    float xf[8];
    float amax = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        xf[i*2+0] = bf16_to_f32((uint16_t)(p[i] & 0xFFFFu));
        xf[i*2+1] = bf16_to_f32((uint16_t)(p[i] >> 16));
        amax = fmaxf(amax, fmaxf(fabsf(xf[i*2+0]), fabsf(xf[i*2+1])));
    }
    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        amax = fmaxf(amax, __shfl_xor(amax, off, 16));
    }
    float sc = (amax > 1e-8f) ? (amax / 127.0f) : 1.0f;
    float inv = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;
    if (lane == 0) x_sc[(int64_t)m * ng + g_idx] = sc;

    int8_t q[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int qi = __float2int_rn(xf[i] * inv);
        qi = qi < -127 ? -127 : (qi > 127 ? 127 : qi);
        q[i] = (int8_t)qi;
    }
    uint32_t pe = ((uint32_t)(uint8_t)q[0]) | (((uint32_t)(uint8_t)q[2]) << 8)
                | (((uint32_t)(uint8_t)q[4]) << 16) | (((uint32_t)(uint8_t)q[6]) << 24);
    uint32_t po = ((uint32_t)(uint8_t)q[1]) | (((uint32_t)(uint8_t)q[3]) << 8)
                | (((uint32_t)(uint8_t)q[5]) << 16) | (((uint32_t)(uint8_t)q[7]) << 24);
    int64_t out_w = (int64_t)m * (K >> 2) + (int64_t)(g_idx * 16 + lane) * 2;
    x_eo[out_w + 0] = pe;
    x_eo[out_w + 1] = po;
}

// Up + SiLU using hardware sdot4!
// Each warp (64 lanes) computes 1 output channel (gate & up paired). 4 warps/block = 4 channels/block!
// 64 lanes cover ALL 2048 elements = 16 groups * 4 lanes/group! Each lane loads 1 uint4 of w_gate + 1 uint4 of w_up (32 weights = 8 sdot4s)!
// VGPR usage is TINY (~36 VGPRs vs 96 before!) -> FULL OCCUPANCY!
__global__ __launch_bounds__(256)
void mega_moe_int4_up_sdot4_hip(
    const uint32_t* __restrict__ x_eo,       // [M, K/4] uint32
    const float*    __restrict__ x_sc,       // [M, K/128] fp32
    const uint32_t* __restrict__ w1_i32,     // [E, 2*I, K/8] uint32
    const uint16_t* __restrict__ w1s,        // [E, 2*I, K/128] bf16
    const int32_t*  __restrict__ topk_ids,   // [M, 8]
    uint16_t*       __restrict__ inter,      // [M, 8, 512] bf16
    int M, int I, int K, int TOPK
) {
    int pid_mk = blockIdx.x;
    int m = pid_mk / TOPK;
    int k_idx = pid_mk % TOPK;
    int64_t e = (int64_t)topk_ids[m * TOPK + k_idx];

    int warp_id = threadIdx.x >> 6;
    int lane    = threadIdx.x & 63;
    int n = blockIdx.y * 4 + warp_id;
    if (n >= I) return;

    int grp = lane >> 2; // 0..15
    int64_t w_stride = (int64_t)(K >> 3); // 256
    int64_t e_off = e * (2 * I) * w_stride;

    // 1 x 128-bit load for w_gate, 1 x 128-bit load for w_up, 2 x 128-bit loads for x_eo (8 uint32s)
    uint4 wg4 = *reinterpret_cast<const uint4*>(w1_i32 + e_off + (int64_t)n * w_stride + lane * 4);
    uint4 wu4 = *reinterpret_cast<const uint4*>(w1_i32 + e_off + (int64_t)(n + I) * w_stride + lane * 4);
    const uint4* xp4 = reinterpret_cast<const uint4*>(x_eo + (int64_t)m * (K >> 2) + lane * 8);
    uint4 x0 = xp4[0];
    uint4 x1 = xp4[1];

    const uint32_t* pg = reinterpret_cast<const uint32_t*>(&wg4);
    const uint32_t* pu = reinterpret_cast<const uint32_t*>(&wu4);
    uint32_t xa[8] = {x0.x, x0.y, x0.z, x0.w, x1.x, x1.y, x1.z, x1.w};

    int32_t ig = 0, iu = 0;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint32_t ge = swar_u4_to_i8(pg[j]);
        uint32_t go = swar_u4_to_i8(pg[j] >> 4);
        ig = __builtin_amdgcn_sdot4(ge, xa[j*2+0], ig, false);
        ig = __builtin_amdgcn_sdot4(go, xa[j*2+1], ig, false);

        uint32_t ue = swar_u4_to_i8(pu[j]);
        uint32_t uo = swar_u4_to_i8(pu[j] >> 4);
        iu = __builtin_amdgcn_sdot4(ue, xa[j*2+0], iu, false);
        iu = __builtin_amdgcn_sdot4(uo, xa[j*2+1], iu, false);
    }

    int64_t ng = K >> 7;
    float xs = x_sc[(int64_t)m * ng + grp];
    int64_t s_off = e * (2 * I) * ng;
    float acc_g = (float)ig * (xs * bf16_to_f32(w1s[s_off + (int64_t)n * ng + grp]));
    float acc_u = (float)iu * (xs * bf16_to_f32(w1s[s_off + (int64_t)(n + I) * ng + grp]));

    #pragma unroll
    for (int off = 32; off > 0; off >>= 1) {
        acc_g += __shfl_down(acc_g, off, 64);
        acc_u += __shfl_down(acc_u, off, 64);
    }
    if (lane == 0) {
        float sig = 1.0f / (1.0f + expf(-acc_g));
        inter[(int64_t)pid_mk * I + n] = f32_to_bf16(acc_g * sig * acc_u);
    }
}

// Down + reduce using sdot4!
__global__ __launch_bounds__(256)
void mega_moe_int4_down_sdot4_hip(
    const uint32_t* __restrict__ inter_eo,   // [M*TOPK, I/4] uint32
    const float*    __restrict__ inter_sc,   // [M*TOPK, I/128] fp32
    const uint32_t* __restrict__ w2_i32,     // [E, K, I/8] uint32
    const uint16_t* __restrict__ w2s,        // [E, K, I/128] bf16
    const int32_t*  __restrict__ topk_ids,   // [M, 8]
    const float*    __restrict__ topk_w,     // [M, 8]
    uint16_t*       __restrict__ out,        // [M, K] bf16
    int M, int K, int I, int TOPK
) {
    int m = blockIdx.x;
    int sub_id = threadIdx.x >> 4;   // 0..15 (16 output channels/block)
    int sub_lane = threadIdx.x & 15; // 0..15 (16 lanes cover I=512 = 32 elems/lane)
    int n = blockIdx.y * 16 + sub_id;
    if (n >= K) return;

    int grp = sub_lane >> 2;
    int64_t w_stride = (int64_t)(I >> 3); // 64
    int64_t ng = (int64_t)(I >> 7);       // 4
    float total_acc = 0.0f;

    for (int k_idx = 0; k_idx < TOPK; ++k_idx) {
        int64_t e = (int64_t)topk_ids[m * TOPK + k_idx];
        float tw = topk_w[m * TOPK + k_idx];
        int64_t mk = (int64_t)(m * TOPK + k_idx);

        uint4 w2_4 = *reinterpret_cast<const uint4*>(w2_i32 + e * K * w_stride + (int64_t)n * w_stride + sub_lane * 4);
        const uint4* ip4 = reinterpret_cast<const uint4*>(inter_eo + mk * (I >> 2) + sub_lane * 8);
        uint4 a0 = ip4[0];
        uint4 a1 = ip4[1];
        const uint32_t* pw = reinterpret_cast<const uint32_t*>(&w2_4);
        uint32_t ia[8] = {a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w};

        int32_t idot = 0;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            uint32_t we = swar_u4_to_i8(pw[j]);
            uint32_t wo = swar_u4_to_i8(pw[j] >> 4);
            idot = __builtin_amdgcn_sdot4(we, ia[j*2+0], idot, false);
            idot = __builtin_amdgcn_sdot4(wo, ia[j*2+1], idot, false);
        }
        float sc = inter_sc[mk * ng + grp] * bf16_to_f32(w2s[e * K * ng + (int64_t)n * ng + grp]) * tw;
        total_acc = fmaf((float)idot, sc, total_acc);
    }

    #pragma unroll
    for (int off = 8; off > 0; off >>= 1) {
        total_acc += __shfl_down(total_acc, off, 16);
    }
    if (sub_lane == 0) {
        out[(int64_t)m * K + n] = f32_to_bf16(total_acc);
    }
}

// Fast on-the-fly INT4-G128 -> per-channel INT8 unpack kernel for M>8 prefill!
// Vectorized uint2 (8B) loads -> uint4 (16B) stores + warp-broadcast group scales.
// Input: w_i32 [E, N, K/8], ws [E, N, K/128] bf16
// Output: w_i8 [E, N, K] int8, row_s [E, N] fp32
// 1 warp (64 lanes) per (e, n) row; handles K=512 (ng=4) and K=2048 (ng=16).
__global__ __launch_bounds__(256)
void unpack_int4_g128_to_i8_channel_hip(
    const uint32_t* __restrict__ w_i32,
    const uint16_t* __restrict__ ws,
    int8_t*         __restrict__ w_i8,
    float*          __restrict__ row_s,
    int E, int N, int K
) {
    int row_idx = blockIdx.x * 4 + (threadIdx.x >> 6);
    int lane = threadIdx.x & 63;
    int total_rows = E * N;
    if (row_idx >= total_rows) return;

    int ng = K >> 7; // 16 for K=2048, 4 for K=512 (always <= 64)
    const uint16_t* s_row = ws + (int64_t)row_idx * ng;

    float g_sc = (lane < ng) ? bf16_to_f32(s_row[lane]) : 0.0f;
    float smax = g_sc;
    #pragma unroll
    for (int off = 32; off > 0; off >>= 1) smax = fmaxf(smax, __shfl_xor(smax, off, 64));
    float r_scale = (smax > 1e-12f) ? (smax * (8.0f / 127.0f)) : 1.0f;
    float inv_rs = (smax > 1e-12f) ? (127.0f / (smax * 8.0f)) : 0.0f;
    if (lane == 0) row_s[row_idx] = r_scale;
    float my_mul = g_sc * inv_rs;

    int k16 = K >> 4; // number of 16-element (8-byte packed / 16-byte int8) chunks
    const uint2* w_row2 = reinterpret_cast<const uint2*>(w_i32 + (int64_t)row_idx * (K >> 3));
    uint4* o_row4 = reinterpret_cast<uint4*>(w_i8 + (int64_t)row_idx * K);

    for (int idx = lane; idx < k16; idx += 64) {
        uint2 p2 = w_row2[idx];
        int g = idx >> 3; // 8 uint2 chunks per group of 128
        float mul = __shfl(my_mul, g, 64);
        int8_t tmp[16];
        uint32_t p0 = p2.x;
        uint32_t p1 = p2.y;
        #pragma unroll
        for (int b = 0; b < 8; ++b) {
            int q4a = (int)((p0 >> (b * 4)) & 0xFu) - 8;
            int q8a = __float2int_rn((float)q4a * mul);
            tmp[b] = (int8_t)(q8a < -127 ? -127 : (q8a > 127 ? 127 : q8a));
            int q4b = (int)((p1 >> (b * 4)) & 0xFu) - 8;
            int q8b = __float2int_rn((float)q4b * mul);
            tmp[8 + b] = (int8_t)(q8b < -127 ? -127 : (q8b > 127 ? 127 : q8b));
        }
        o_row4[idx] = *reinterpret_cast<const uint4*>(tmp);
    }
}

extern "C" void launch_mega_moe_int4_sdot4(
    const void* x, const void* w1, const void* w1s,
    const void* w2, const void* w2s,
    const void* topk_ids, const void* topk_w,
    void* x_eo, void* x_sc, void* inter, void* inter_eo, void* inter_sc, void* out,
    int M, int K, int I, int TOPK, hipStream_t stream
) {
    hipLaunchKernelGGL(quant_x_g128_eo_hip, dim3(M, (K/128 + 15)/16), dim3(256), 0, stream,
        (const uint16_t*)x, (uint32_t*)x_eo, (float*)x_sc, M, K);
    hipLaunchKernelGGL(mega_moe_int4_up_sdot4_hip, dim3(M * TOPK, (I + 3)/4), dim3(256), 0, stream,
        (const uint32_t*)x_eo, (const float*)x_sc, (const uint32_t*)w1, (const uint16_t*)w1s,
        (const int32_t*)topk_ids, (uint16_t*)inter, M, I, K, TOPK);
    hipLaunchKernelGGL(quant_x_g128_eo_hip, dim3(M * TOPK, (I/128 + 15)/16), dim3(256), 0, stream,
        (const uint16_t*)inter, (uint32_t*)inter_eo, (float*)inter_sc, M * TOPK, I);
    hipLaunchKernelGGL(mega_moe_int4_down_sdot4_hip, dim3(M, (K + 15)/16), dim3(256), 0, stream,
        (const uint32_t*)inter_eo, (const float*)inter_sc, (const uint32_t*)w2, (const uint16_t*)w2s,
        (const int32_t*)topk_ids, (const float*)topk_w, (uint16_t*)out, M, K, I, TOPK);
}

extern "C" void launch_unpack_int4_to_i8(
    const void* w_i32, const void* ws, void* w_i8, void* row_s,
    int E, int N, int K, hipStream_t stream
) {
    hipLaunchKernelGGL(unpack_int4_g128_to_i8_channel_hip, dim3((E * N + 3)/4), dim3(256), 0, stream,
        (const uint32_t*)w_i32, (const uint16_t*)ws, (int8_t*)w_i8, (float*)row_s, E, N, K);
}

// ===================== s02 round2: grouped active-expert AddOn =====================

#ifndef S02_WF
#define S02_WF 256
#endif

// ---------------------------------------------------------------------------
// 1. Per-group dynamic INT8 activation quantize (template on group width).
//    Each lane handles 8 contiguous bf16 (one uint4) -> two even/odd int8 words:
//    [q0,q2,q4,q6] and [q1,q3,q5,q7], exactly the incumbent packing.
// ---------------------------------------------------------------------------
template <int GS>
__global__ __launch_bounds__(256)
void quant_x_eo_hip(
    const uint16_t* __restrict__ x,     // [M, K] bf16
    uint32_t*       __restrict__ x_eo,  // [M, K/4] uint32
    float*          __restrict__ x_sc,  // [M, K/GS] fp32
    int M, int K
) {
    constexpr int LANES_PER_G = GS / 8;
    constexpr int GROUPS_PER_BLK = 256 / LANES_PER_G;
    const int m = blockIdx.x;
    const int grp = threadIdx.x / LANES_PER_G;
    const int lane = threadIdx.x & (LANES_PER_G - 1);
    const int ng = K / GS;
    const int g_idx = blockIdx.y * GROUPS_PER_BLK + grp;
    if (g_idx >= ng) return;

    const int k_off = g_idx * GS + lane * 8;
    const uint4 v = *reinterpret_cast<const uint4*>(x + (int64_t)m * K + k_off);
    const uint32_t* p = reinterpret_cast<const uint32_t*>(&v);
    float xf[8];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        xf[i * 2 + 0] = bf16_to_f32((uint16_t)(p[i] & 0xFFFFu));
        xf[i * 2 + 1] = bf16_to_f32((uint16_t)(p[i] >> 16));
        amax = fmaxf(amax, fmaxf(fabsf(xf[i * 2 + 0]), fabsf(xf[i * 2 + 1])));
    }
#pragma unroll
    for (int off = LANES_PER_G >> 1; off > 0; off >>= 1)
        amax = fmaxf(amax, __shfl_xor(amax, off, LANES_PER_G));

    const float sc = (amax > 1e-8f) ? (amax / 127.0f) : 1.0f;
    const float inv = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;
    if (lane == 0) x_sc[(int64_t)m * ng + g_idx] = sc;

    int8_t q[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int qi = __float2int_rn(xf[i] * inv);
        qi = qi < -127 ? -127 : (qi > 127 ? 127 : qi);
        q[i] = (int8_t)qi;
    }
    const uint32_t pe = ((uint32_t)(uint8_t)q[0]) | (((uint32_t)(uint8_t)q[2]) << 8)
                      | (((uint32_t)(uint8_t)q[4]) << 16) | (((uint32_t)(uint8_t)q[6]) << 24);
    const uint32_t po = ((uint32_t)(uint8_t)q[1]) | (((uint32_t)(uint8_t)q[3]) << 8)
                      | (((uint32_t)(uint8_t)q[5]) << 16) | (((uint32_t)(uint8_t)q[7]) << 24);
    const int64_t out_w = (int64_t)m * (K >> 2) + (int64_t)(g_idx * LANES_PER_G + lane) * 2;
    x_eo[out_w + 0] = pe;
    x_eo[out_w + 1] = po;
}

// ---------------------------------------------------------------------------
// 2. Counting sort + compact active list.  One block.
//    pairs[slot] = (m << 4) | k_idx   (TOPK <= 16)
//    e_off[0..256] histogram offsets; active_e[0..num_active-1] compact expert ids,
//    the rest -1 (fixed 256 slots => CUDA-Graph safe; tail slots exit immediately).
// ---------------------------------------------------------------------------
__global__ __launch_bounds__(256)
void grouped_count_sort_hip(
    const int32_t* __restrict__ topk_ids,  // [M, TOPK]
    int32_t*       __restrict__ e_off,     // [257]
    uint32_t*      __restrict__ pairs,     // [M * TOPK]
    int32_t*       __restrict__ active_e,  // [256]
    int M, int TOPK
) {
    __shared__ int32_t cnt[256];
    __shared__ int32_t excl[256];
    __shared__ int32_t ebase[256];
    __shared__ int32_t s_ids[512];
    const int tid = threadIdx.x;
    const int npair = M * TOPK;
    const int wave = tid & 63;            // 64 experts per wave, 4 waves of a 256-block
    const int lid = tid >> 6;             // wave id 0..3
    // SGLang zeroes padded rows with topk_ids = -1; clamp anything outside [0,255)
    // to expert 0 so the histogram / scatter can never index out of range.
    for (int p = tid; p < npair; p += blockDim.x) {
        const int v = topk_ids[p];
        s_ids[p] = (v >= 0 && v < 256) ? v : 0;
    }
    for (int e = tid; e < 256; e += blockDim.x) cnt[e] = 0;
    __syncthreads();
    for (int p = tid; p < npair; p += blockDim.x) atomicAdd(&cnt[s_ids[p]], 1);
    __syncthreads();
    // per-wave (64 expert) inclusive scan in LDS via 6 shuffle steps, then fix up by wave base
    __shared__ int32_t wave_tot[4];
    {
        int v = cnt[tid];
        for (int off = 1; off < 64; off <<= 1) {
            const int n = __shfl_up(v, off) * (wave >= off ? 1 : 0);
            v += n;
        }
        excl[tid] = v;                    // inclusive within the 64-wide wave
        if (wave == 63) wave_tot[lid] = v;
    }
    __syncthreads();
    if (tid == 0) {
        int acc = 0;
        for (int w = 0; w < 4; ++w) {
            const int t = wave_tot[w];
            wave_tot[w] = acc;
            acc += t;
        }
        e_off[256] = acc;
    }
    __syncthreads();
    if (tid < 256) {
        const int inc = excl[tid];                      // inclusive count
        const int base = wave_tot[lid];
        e_off[tid] = base + inc - cnt[tid];             // exclusive prefix
        excl[tid] = e_off[tid];
        ebase[tid] = cnt[tid];                          // per-expert count for the scatter cursor
    }
    __syncthreads();
    for (int p = tid; p < npair; p += blockDim.x) {
        const int e = s_ids[p];
        const int slot = excl[e] + atomicAdd(&cnt[e], 1) - ebase[e];
        pairs[slot] = ((uint32_t)(p / TOPK) << 4) | (uint32_t)(p % TOPK);
    }
    __syncthreads();
    // compact active ids: per-wave scan of "is used", then a tiny fixup
    {
        const int used = ebase[tid] > 0 ? 1 : 0;
        int v = used;
        for (int off = 1; off < 64; off <<= 1) v += __shfl_up(v, off) * (wave >= off ? 1 : 0);
        const int pos_in_wave = v - used;               // exclusive within the wave
        excl[tid] = pos_in_wave;
        if (wave == 63) wave_tot[lid] = v;
    }
    __syncthreads();
    if (tid == 0) {
        int acc = 0;
        for (int w = 0; w < 4; ++w) {
            const int t = wave_tot[w];
            wave_tot[w] = acc;
            acc += t;
        }
        for (int i = acc; i < 256; ++i) active_e[i] = -1;   // tail slots exit instantly
    }
    __syncthreads();
    if (ebase[tid] > 0) active_e[wave_tot[lid] + excl[tid]] = tid;
}

// ---------------------------------------------------------------------------
// 3. Up + SiLU, grouped by active expert.
//    CH_PER_WARP channels per warp; the packed INT4 tile stays in VGPRs across
//    every token of the expert (register reuse).
// ---------------------------------------------------------------------------
template <int GS, int CPW>
__global__ __launch_bounds__(S02_WF)
void mega_moe_up_sdot4_grouped_hip(
    const uint32_t* __restrict__ x_eo,    // [M, K/4]
    const float*    __restrict__ x_sc,    // [M, K/GS]
    const uint32_t* __restrict__ w1,      // [E, 2I, K/8] int32
    const uint16_t* __restrict__ w1s,     // [E, 2I, K/GS] bf16
    const uint32_t* __restrict__ pairs,   // [M*TOPK]
    const int32_t*  __restrict__ e_off,   // [257]
    const int32_t*  __restrict__ active_e,// [256]
    uint16_t*       __restrict__ inter,   // [M, TOPK, I] bf16
    int M, int TOPK, int K, int I
) {
    const int e = active_e[blockIdx.y];
    if (e < 0 || e > 255) return;
    const int c0 = e_off[e];
    const int count = e_off[e + 1] - c0;
    if (count <= 0) return;

    __shared__ uint32_t s_pairs[512];
    const int tid = threadIdx.x;
    for (int p = tid; p < count; p += S02_WF) s_pairs[p] = pairs[c0 + p];
    __syncthreads();

    constexpr int NWARP = S02_WF / 64;
    constexpr int LPG = GS / 32;                // lanes per GS group (G128: 4, G64: 2, G32: 1)
    constexpr int WPL = 4;                      // 64 lanes x 4 words x 4 int4 = K = 2048
    constexpr int WL_LANES = 64;                // all 64 lanes cover one GS group chain
    const int warp = tid >> 6;
    const int lane = tid & 63;
    if (lane >= WL_LANES) return;

    const int grp = (lane * 32) / GS;           // GS-wide scale group of this lane's 32 elements
    const int off = lane * 4;                   // 4 int4 words = 32 elements per lane
    const int64_t wstride = K >> 3;
    const int64_t ng = K / GS;
    const int k4 = K >> 2;
    const int64_t eoff = (int64_t)e * (2 * I) * wstride;
    const int64_t soff = (int64_t)e * (2 * I) * ng;

    uint4 wg4[CPW], wu4[CPW];
    float sg[CPW], su[CPW];
#pragma unroll
    for (int r = 0; r < CPW; ++r) {
        const int n = (blockIdx.x * NWARP + warp) * CPW + r;
        if (n < I) {
            wg4[r] = *reinterpret_cast<const uint4*>(w1 + eoff + (int64_t)n * wstride + off);
            wu4[r] = *reinterpret_cast<const uint4*>(w1 + eoff + (int64_t)(n + I) * wstride + off);
            sg[r] = bf16_to_f32(w1s[soff + (int64_t)n * ng + grp]);
            su[r] = bf16_to_f32(w1s[soff + (int64_t)(n + I) * ng + grp]);
        }
    }

    for (int t = 0; t < count; ++t) {
        const uint32_t pr = s_pairs[t];
        const int m = (int)(pr >> 4);
        const int k_idx = (int)(pr & 15);
        const int64_t mk = (int64_t)m * TOPK + k_idx;
        // x words of this lane's 32 elements: word pair (even, odd) per int4 word
        const uint4* xp4 = reinterpret_cast<const uint4*>(x_eo + (int64_t)m * k4 + (int64_t)lane * 8);
        const uint4 x4 = xp4[0];
        const uint4 x5 = xp4[1];
        const uint32_t xp[8] = {x4.x, x4.y, x4.z, x4.w, x5.x, x5.y, x5.z, x5.w};
        const float xs = x_sc[(int64_t)m * ng + grp];
#pragma unroll
        for (int r = 0; r < CPW; ++r) {
            const int n = (blockIdx.x * NWARP + warp) * CPW + r;
            if (n >= I) break;
            const uint32_t* pg = reinterpret_cast<const uint32_t*>(&wg4[r]);
            const uint32_t* pu = reinterpret_cast<const uint32_t*>(&wu4[r]);
            int32_t ig = 0, iu = 0;
#pragma unroll
            for (int j = 0; j < WPL; ++j) {
                ig = __builtin_amdgcn_sdot4(swar_u4_to_i8(pg[j]), xp[2 * j + 0], ig, false);
                ig = __builtin_amdgcn_sdot4(swar_u4_to_i8(pg[j] >> 4), xp[2 * j + 1], ig, false);
                iu = __builtin_amdgcn_sdot4(swar_u4_to_i8(pu[j]), xp[2 * j + 0], iu, false);
                iu = __builtin_amdgcn_sdot4(swar_u4_to_i8(pu[j] >> 4), xp[2 * j + 1], iu, false);
            }
            float ag = (float)ig * (xs * sg[r]);
            float au = (float)iu * (xs * su[r]);
#pragma unroll
            for (int h = 32; h > 0; h >>= 1) {
                ag += __shfl_down(ag, h, 64);
                au += __shfl_down(au, h, 64);
            }
            if (lane == 0) {
                const float v = ag / (1.0f + expf(-ag)) * au;
                inter[mk * I + n] = f32_to_bf16(v);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// 4. Down + router weight, grouped.  16-lane sub-warps, K cover = 16 * R per block.
//    One output channel per sub-warp; token loop inside -> plain lane-0 store.
// ---------------------------------------------------------------------------
template <int GS, int R>
__global__ __launch_bounds__(S02_WF)
void mega_moe_down_sdot4_grouped_hip(
    const uint32_t* __restrict__ inter_eo,  // [M*TOPK, I/4]
    const float*    __restrict__ inter_sc,  // [M*TOPK, I/GS]
    const uint32_t* __restrict__ w2,        // [E, K, I/8] int32
    const uint16_t* __restrict__ w2s,       // [E, K, I/GS] bf16
    const uint32_t* __restrict__ pairs,     // [M*TOPK]
    const int32_t*  __restrict__ e_off,     // [257]
    const int32_t*  __restrict__ active_e,  // [256]
    const float*    __restrict__ topk_w,    // [M, TOPK] fp32
    uint16_t*       __restrict__ down_tmp,  // [M*TOPK, K] bf16
    int M, int TOPK, int K, int I
) {
    const int e = active_e[blockIdx.y];
    if (e < 0 || e > 255) return;
    const int c0 = e_off[e];
    const int count = e_off[e + 1] - c0;
    if (count <= 0) return;

    __shared__ uint32_t s_pairs[512];
    const int tid = threadIdx.x;
    for (int p = tid; p < count; p += S02_WF) s_pairs[p] = pairs[c0 + p];
    __syncthreads();

    constexpr int NSUB = S02_WF / 16;           // 16 sub-warps per block
    const int sub = tid >> 4;
    const int lane = tid & 15;
    const int kc0 = blockIdx.x * NSUB * R + sub * R;  // R output channels per sub-warp
    if (kc0 >= K) return;
    constexpr int WPL_D = 4;                    // 16 lanes * 4 words * 4 int4 = I (G128)
    constexpr int LPG_D = GS / 32;              // lanes per GS group along I
    const int64_t wstride = I >> 3;
    const int64_t ng = I / GS;
    const int i4 = I >> 2;
    const int grp = (lane * 32) / GS;
    const int off = lane * WPL_D;
    const int64_t eoff = (int64_t)e * K * wstride;
    const int64_t soff = (int64_t)e * K * ng;

    uint4 w4[R];
    float w2s_v[R];
#pragma unroll
    for (int r = 0; r < R; ++r) {
        if (kc0 + r < K) {
            w4[r] = *reinterpret_cast<const uint4*>(w2 + eoff + (int64_t)(kc0 + r) * wstride + off);
            w2s_v[r] = bf16_to_f32(w2s[soff + (int64_t)(kc0 + r) * ng + grp]);
        }
    }
    for (int t = 0; t < count; ++t) {
        const uint32_t pr = s_pairs[t];
        const int m = (int)(pr >> 4);
        const int k_idx = (int)(pr & 15);
        const int64_t mk = (int64_t)m * TOPK + k_idx;
        const uint4* ap4 = reinterpret_cast<const uint4*>(inter_eo + mk * i4 + lane * 8);
        const uint4 a4 = ap4[0];
        const uint4 a5 = ap4[1];
        const uint32_t ap[8] = {a4.x, a4.y, a4.z, a4.w, a5.x, a5.y, a5.z, a5.w};
        const float isc = inter_sc[mk * ng + grp] * topk_w[m * TOPK + k_idx];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            if (kc0 + r >= K) break;
            const uint32_t* pw = reinterpret_cast<const uint32_t*>(&w4[r]);
            int32_t idot = 0;
#pragma unroll
            for (int j = 0; j < WPL_D; ++j) {
                idot = __builtin_amdgcn_sdot4(swar_u4_to_i8(pw[j]), ap[2 * j + 0], idot, false);
                idot = __builtin_amdgcn_sdot4(swar_u4_to_i8(pw[j] >> 4), ap[2 * j + 1], idot, false);
            }
            float acc = (float)idot * (isc * w2s_v[r]);
#pragma unroll
            for (int h = 8; h > 0; h >>= 1) acc += __shfl_down(acc, h, 16);
            if (lane == 0) down_tmp[(int64_t)mk * K + kc0 + r] = f32_to_bf16(acc);
        }
    }
}

// Deterministic TOPK reduction: out[m, k] = sum_{j<TOPK} down_tmp[m*TOPK + j, k].
// Grid is one thread per output element; the 8 loads are L2-resident (<= 2 MiB).
__global__ __launch_bounds__(256)
void reduce_topk_bf16_hip(
    const uint16_t* __restrict__ down_tmp,  // [M*TOPK, K]
    uint16_t*       __restrict__ out,       // [M, K]
    int M, int K, int TOPK
) {
    const int64_t o = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (o >= (int64_t)M * K) return;
    const int m = (int)(o / K);
    const int k = (int)(o % K);
    float acc = 0.0f;
    for (int j = 0; j < TOPK; ++j)
        acc += bf16_to_f32(down_tmp[(int64_t)(m * TOPK + j) * K + k]);
    out[o] = f32_to_bf16(acc);
}
// ---------------------------------------------------------------------------
// Host entry points (one per GROUP_SIZE x tuning variant).
// ---------------------------------------------------------------------------
#define S02_LAUNCH(SFX, GS, CPW, R)                                                                   \
    extern "C" void launch_s02_grouped_##SFX(                                                        \
        const void* x, const void* w1, const void* w1s, const void* w2, const void* w2s,             \
        const void* topk_ids, const void* topk_w, void* x_eo, void* x_sc, void* inter,                \
        void* inter_eo, void* inter_sc, void* e_off, void* pairs, void* active_e,                \
        void* down_tmp, void* out,                                                                  \
        int M, int K, int I, int TOPK, hipStream_t stream) {                                         \
        hipLaunchKernelGGL((quant_x_eo_hip<GS>), dim3(M, ((K / GS) + 256 / (GS / 8) - 1) / (256 / (GS / 8))), \
                           dim3(256), 0, stream, (const uint16_t*)x, (uint32_t*)x_eo, (float*)x_sc, M, K); \
        hipLaunchKernelGGL(grouped_count_sort_hip, dim3(1), dim3(256), 0, stream,                     \
                           (const int32_t*)topk_ids, (int32_t*)e_off, (uint32_t*)pairs,               \
                           (int32_t*)active_e, M, TOPK);                                              \
        hipLaunchKernelGGL((mega_moe_up_sdot4_grouped_hip<GS, CPW>),                                 \
                           dim3((I + 4 * CPW - 1) / (4 * CPW), 256), dim3(256), 0, stream,            \
                           (const uint32_t*)x_eo, (const float*)x_sc, (const uint32_t*)w1,           \
                           (const uint16_t*)w1s, (const uint32_t*)pairs, (const int32_t*)e_off,      \
                           (const int32_t*)active_e, (uint16_t*)inter, M, TOPK, K, I);                \
        hipLaunchKernelGGL((quant_x_eo_hip<GS>),                                                     \
                           dim3(M * TOPK, (I / GS + 256 / (GS / 8) - 1) / (256 / (GS / 8))),          \
                           dim3(256), 0, stream, (const uint16_t*)inter, (uint32_t*)inter_eo,         \
                           (float*)inter_sc, M * TOPK, I);                                            \
        hipLaunchKernelGGL((mega_moe_down_sdot4_grouped_hip<GS, R>),                              \
                           dim3((K + 16 * R - 1) / (16 * R), 256), dim3(256), 0, stream,             \
                           (const uint32_t*)inter_eo, (const float*)inter_sc, (const uint32_t*)w2,   \
                           (const uint16_t*)w2s, (const uint32_t*)pairs, (const int32_t*)e_off,      \
                           (const int32_t*)active_e, (const float*)topk_w, (uint16_t*)down_tmp,      \
                           M, TOPK, K, I);                                                            \
        hipLaunchKernelGGL(reduce_topk_bf16_hip, dim3((M * K + 255) / 256), dim3(256), 0, stream,      \
                           (const uint16_t*)down_tmp, (uint16_t*)out, M, K, TOPK);                    \
    }

S02_LAUNCH(g128, 128, 2, 4)
S02_LAUNCH(g64, 64, 2, 4)
S02_LAUNCH(g32, 32, 2, 4)
// ===================== s03: prefill even/odd split activation quant =====================
//
// Two minimal HIP kernels appended to `mega_moe_int4_hip.hip`.  They replace the
// per-token INT8 collapse of the legacy `unpack` prefill path with true per-group
// (``GS in {128, 64, 32}``) dynamic activation quantisation, written as an
// even/odd K-split pair so the Triton grouped GEMM can stream every packed INT4
// weight byte exactly once (even nibble == even K, odd nibble == odd K).

// 1. quantise x [M, K] bf16 -> a_even/a_odd [M, K/2] int8 + a_scale [M, K/GS] fp32
template <int GS>
__global__ __launch_bounds__(256)
void quant_x_eo_split_hip(
    const uint16_t* __restrict__ x,      // [M, K] bf16
    int8_t*         __restrict__ a_even, // [M, K/2] int8  (k = 0,2,4,...)
    int8_t*         __restrict__ a_odd,  // [M, K/2] int8  (k = 1,3,5,...)
    float*          __restrict__ a_sc,   // [M, K/GS] fp32
    int M, int K
) {
    constexpr int LANES_PER_G = GS / 8;
    constexpr int GROUPS_PER_BLK = 256 / LANES_PER_G;
    const int m = blockIdx.x;
    const int grp = threadIdx.x / LANES_PER_G;
    const int lane = threadIdx.x & (LANES_PER_G - 1);
    const int ng = K / GS;
    const int g_idx = blockIdx.y * GROUPS_PER_BLK + grp;
    if (g_idx >= ng) return;

    const int k_off = g_idx * GS + lane * 8;
    const uint4 v = *reinterpret_cast<const uint4*>(x + (int64_t)m * K + k_off);
    const uint32_t* p = reinterpret_cast<const uint32_t*>(&v);
    float xf[8];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        xf[i * 2 + 0] = bf16_to_f32((uint16_t)(p[i] & 0xFFFFu));
        xf[i * 2 + 1] = bf16_to_f32((uint16_t)(p[i] >> 16));
        amax = fmaxf(amax, fmaxf(fabsf(xf[i * 2 + 0]), fabsf(xf[i * 2 + 1])));
    }
#pragma unroll
    for (int off = LANES_PER_G >> 1; off > 0; off >>= 1)
        amax = fmaxf(amax, __shfl_xor(amax, off, LANES_PER_G));

    const float sc = (amax > 1e-8f) ? (amax / 127.0f) : 1.0f;
    const float inv = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;
    if (lane == 0) a_sc[(int64_t)m * ng + g_idx] = sc;

    int8_t q[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int qi = __float2int_rn(xf[i] * inv);
        qi = qi < -127 ? -127 : (qi > 127 ? 127 : qi);
        q[i] = (int8_t)qi;
    }
    const uint32_t pe = ((uint32_t)(uint8_t)q[0]) | (((uint32_t)(uint8_t)q[2]) << 8)
                      | (((uint32_t)(uint8_t)q[4]) << 16) | (((uint32_t)(uint8_t)q[6]) << 24);
    const uint32_t po = ((uint32_t)(uint8_t)q[1]) | (((uint32_t)(uint8_t)q[3]) << 8)
                      | (((uint32_t)(uint8_t)q[5]) << 16) | (((uint32_t)(uint8_t)q[7]) << 24);
    const int64_t base = ((int64_t)m * (K >> 1) + (int64_t)g_idx * LANES_PER_G * 4) >> 2;
    reinterpret_cast<uint32_t*>(a_even)[base + lane] = pe;
    reinterpret_cast<uint32_t*>(a_odd)[base + lane] = po;
}

// 2. fused silu(gate) * up + per-group even/odd INT8 quant of the intermediate
template <int GS>
__global__ __launch_bounds__(256)
void silu_mul_quant_eo_split_hip(
    const uint16_t* __restrict__ gate_up, // [R, 2I] bf16 (gate cols 0..I-1, up cols I..2I-1)
    int8_t*         __restrict__ i_even,  // [R, I/2] int8
    int8_t*         __restrict__ i_odd,   // [R, I/2] int8
    float*          __restrict__ i_sc,    // [R, I/GS] fp32
    int R, int I
) {
    constexpr int LANES_PER_G = GS / 8;
    constexpr int GROUPS_PER_BLK = 256 / LANES_PER_G;
    const int r = blockIdx.x;
    const int grp = threadIdx.x / LANES_PER_G;
    const int lane = threadIdx.x & (LANES_PER_G - 1);
    const int ng = I / GS;
    const int g_idx = blockIdx.y * GROUPS_PER_BLK + grp;
    if (g_idx >= ng) return;

    const int i_off = g_idx * GS + lane * 8;
    const uint4 vg = *reinterpret_cast<const uint4*>(gate_up + (int64_t)r * (2 * I) + i_off);
    const uint4 vu = *reinterpret_cast<const uint4*>(gate_up + (int64_t)r * (2 * I) + I + i_off);
    const uint32_t* pg = reinterpret_cast<const uint32_t*>(&vg);
    const uint32_t* pu = reinterpret_cast<const uint32_t*>(&vu);
    float vf[8];
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const float g0 = bf16_to_f32((uint16_t)(pg[i] & 0xFFFFu));
        const float g1 = bf16_to_f32((uint16_t)(pg[i] >> 16));
        const float u0 = bf16_to_f32((uint16_t)(pu[i] & 0xFFFFu));
        const float u1 = bf16_to_f32((uint16_t)(pu[i] >> 16));
        vf[i * 2 + 0] = (g0 / (1.0f + __expf(-g0))) * u0;
        vf[i * 2 + 1] = (g1 / (1.0f + __expf(-g1))) * u1;
        amax = fmaxf(amax, fmaxf(fabsf(vf[i * 2 + 0]), fabsf(vf[i * 2 + 1])));
    }
#pragma unroll
    for (int off = LANES_PER_G >> 1; off > 0; off >>= 1)
        amax = fmaxf(amax, __shfl_xor(amax, off, LANES_PER_G));

    const float sc = (amax > 1e-8f) ? (amax / 127.0f) : 1.0f;
    const float inv = (amax > 1e-8f) ? (127.0f / amax) : 0.0f;
    if (lane == 0) i_sc[(int64_t)r * ng + g_idx] = sc;

    int8_t q[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        int qi = __float2int_rn(vf[i] * inv);
        qi = qi < -127 ? -127 : (qi > 127 ? 127 : qi);
        q[i] = (int8_t)qi;
    }
    const uint32_t pe = ((uint32_t)(uint8_t)q[0]) | (((uint32_t)(uint8_t)q[2]) << 8)
                      | (((uint32_t)(uint8_t)q[4]) << 16) | (((uint32_t)(uint8_t)q[6]) << 24);
    const uint32_t po = ((uint32_t)(uint8_t)q[1]) | (((uint32_t)(uint8_t)q[3]) << 8)
                      | (((uint32_t)(uint8_t)q[5]) << 16) | (((uint32_t)(uint8_t)q[7]) << 24);
    const int64_t base = ((int64_t)r * (I >> 1) + (int64_t)g_idx * LANES_PER_G * 4) >> 2;
    reinterpret_cast<uint32_t*>(i_even)[base + lane] = pe;
    reinterpret_cast<uint32_t*>(i_odd)[base + lane] = po;
}

inline int s03_pick_gs(int width, int group_size) {
    if (group_size >= 128 && width % 128 == 0) return 128;
    if (group_size >= 64 && width % 64 == 0) return 64;
    return 32;
}

extern "C" void launch_s03_quant_x_eo_split(
    const void* x, void* a_even, void* a_odd, void* a_sc,
    int M, int K, int group_size, hipStream_t stream
) {
    const int gs = s03_pick_gs(K, group_size);
    const dim3 grid(M, (K / gs + (256 / (gs / 8)) - 1) / (256 / (gs / 8)));
    if (gs == 128) {
        hipLaunchKernelGGL(quant_x_eo_split_hip<128>, grid, dim3(256), 0, stream,
            (const uint16_t*)x, (int8_t*)a_even, (int8_t*)a_odd, (float*)a_sc, M, K);
    } else if (gs == 64) {
        hipLaunchKernelGGL(quant_x_eo_split_hip<64>, grid, dim3(256), 0, stream,
            (const uint16_t*)x, (int8_t*)a_even, (int8_t*)a_odd, (float*)a_sc, M, K);
    } else {
        hipLaunchKernelGGL(quant_x_eo_split_hip<32>, grid, dim3(256), 0, stream,
            (const uint16_t*)x, (int8_t*)a_even, (int8_t*)a_odd, (float*)a_sc, M, K);
    }
}

// `I` is the intermediate width (gate_up width / 2)
extern "C" void launch_s03_silu_mul_quant_eo_split(
    const void* gate_up, void* i_even, void* i_odd, void* i_sc,
    int R, int I, int group_size, hipStream_t stream
) {
    const int gs = s03_pick_gs(I, group_size);
    const dim3 grid(R, (I / gs + (256 / (gs / 8)) - 1) / (256 / (gs / 8)));
    if (gs == 128) {
        hipLaunchKernelGGL(silu_mul_quant_eo_split_hip<128>, grid, dim3(256), 0, stream,
            (const uint16_t*)gate_up, (int8_t*)i_even, (int8_t*)i_odd, (float*)i_sc, R, I);
    } else if (gs == 64) {
        hipLaunchKernelGGL(silu_mul_quant_eo_split_hip<64>, grid, dim3(256), 0, stream,
            (const uint16_t*)gate_up, (int8_t*)i_even, (int8_t*)i_odd, (float*)i_sc, R, I);
    } else {
        hipLaunchKernelGGL(silu_mul_quant_eo_split_hip<32>, grid, dim3(256), 0, stream,
            (const uint16_t*)gate_up, (int8_t*)i_even, (int8_t*)i_odd, (float*)i_sc, R, I);
    }
}

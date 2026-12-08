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

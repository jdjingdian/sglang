# SPDX-License-Identifier: Apache-2.0
"""CDNA2 (gfx90a) Zero-Sort Fused Mega MoE kernels for small-M decode/verify (M<=6).

Eliminates moe_align_block_size, count_and_sort_expert_tokens, dynamic
per_token_quant_int8 (x2), separate silu_and_mul, and moe_sum in favor of two
deterministic, CUDA-Graph-safe Triton kernels:
  1. _mega_moe_int8_up_silu_kernel: fused gate + up + silu_and_mul -> [M, TOPK, I] BF16 (L2-hot)
  2. _mega_moe_int8_down_reduce_kernel: fused down + topk_weights + sum -> [M, K] BF16 (no atomics)
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _mega_moe_int8_up_silu_kernel(
    x_ptr,
    w1_ptr,
    w1s_ptr,
    topk_ids_ptr,
    inter_ptr,
    K: tl.constexpr,
    I: tl.constexpr,
    TOPK: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_mk = tl.program_id(0)
    pid_n = tl.program_id(1)
    m = pid_mk // TOPK
    k_idx = pid_mk % TOPK
    e = tl.load(topk_ids_ptr + m * TOPK + k_idx).to(tl.int64)
    n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    w1_base = e * (2 * I * K)
    g_ptrs_base = w1_ptr + w1_base + n[:, None].to(tl.int64) * K
    u_ptrs_base = w1_ptr + w1_base + (n[:, None] + I).to(tl.int64) * K
    x_base = x_ptr + m.to(tl.int64) * K
    acc_g = tl.zeros((BLOCK_N, BLOCK_K), dtype=tl.float32)
    acc_u = tl.zeros((BLOCK_N, BLOCK_K), dtype=tl.float32)
    for k0 in tl.static_range(0, K, BLOCK_K):
        k = k0 + offs_k
        xk = tl.load(x_base + k).to(tl.float32)
        wg = tl.load(g_ptrs_base + k[None, :]).to(tl.float32)
        wu = tl.load(u_ptrs_base + k[None, :]).to(tl.float32)
        acc_g += wg * xk[None, :]
        acc_u += wu * xk[None, :]
    sg = tl.load(w1s_ptr + e * (2 * I) + n).to(tl.float32)
    su = tl.load(w1s_ptr + e * (2 * I) + I + n).to(tl.float32)
    g = tl.sum(acc_g, axis=1) * sg
    u = tl.sum(acc_u, axis=1) * su
    val = (g * tl.sigmoid(g) * u).to(tl.bfloat16)
    tl.store(inter_ptr + pid_mk.to(tl.int64) * I + n, val)


@triton.jit
def _mega_moe_int8_down_reduce_kernel(
    inter_ptr,
    w2_ptr,
    w2s_ptr,
    topk_ids_ptr,
    topk_w_ptr,
    out_ptr,
    K: tl.constexpr,
    I: tl.constexpr,
    TOPK: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_I: tl.constexpr,
):
    m = tl.program_id(0)
    pid_n = tl.program_id(1)
    n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_i = tl.arange(0, BLOCK_I)
    out_acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for k_idx in tl.static_range(0, TOPK):
        e = tl.load(topk_ids_ptr + m * TOPK + k_idx).to(tl.int64)
        tw = tl.load(topk_w_ptr + m * TOPK + k_idx).to(tl.float32)
        w2_base = w2_ptr + e * (K * I) + n[:, None].to(tl.int64) * I
        inter_base = inter_ptr + (m * TOPK + k_idx).to(tl.int64) * I
        acc = tl.zeros((BLOCK_N, BLOCK_I), dtype=tl.float32)
        for i0 in tl.static_range(0, I, BLOCK_I):
            ii = i0 + offs_i
            iv = tl.load(inter_base + ii).to(tl.float32)
            w2 = tl.load(w2_base + ii[None, :]).to(tl.float32)
            acc += w2 * iv[None, :]
        s2 = tl.load(w2s_ptr + e * K + n).to(tl.float32)
        out_acc += (tl.sum(acc, axis=1) * s2) * tw
    tl.store(out_ptr + m.to(tl.int64) * K + n, out_acc.to(tl.bfloat16))


def hip_mega_moe_int8_forward(
    x: torch.Tensor,
    w1: torch.Tensor,
    w1_scale: torch.Tensor,
    w2: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    inplace: bool = False,
) -> torch.Tensor:
    """Zero-sort 2-kernel fused MoE for per-channel symmetric INT8 on MI210 (M <= 6)."""
    M, K = x.shape
    I = w2.shape[2]
    TOPK = topk_ids.shape[1]
    inter = torch.empty((M, TOPK, I), dtype=torch.bfloat16, device=x.device)
    out = x if inplace else torch.empty((M, K), dtype=torch.bfloat16, device=x.device)

    # MI210 (gfx90a) tuned configs from 3-set disjoint expert sweep
    if M == 1:
        bn1, bk1, nw1 = 8, 256, 2
        bn2, bi2, nw2 = 8, min(512, I), 4
    elif M == 2:
        bn1, bk1, nw1 = 8, 512, 4
        bn2, bi2, nw2 = 8, min(256, I), 2
    else:
        bn1, bk1, nw1 = 8, 256, 2
        bn2, bi2, nw2 = 16, min(256, I), 2

    _mega_moe_int8_up_silu_kernel[(M * TOPK, I // bn1)](
        x,
        w1,
        w1_scale,
        topk_ids,
        inter,
        K=K,
        I=I,
        TOPK=TOPK,
        BLOCK_N=bn1,
        BLOCK_K=bk1,
        num_warps=nw1,
        num_stages=1,
    )
    _mega_moe_int8_down_reduce_kernel[(M, K // bn2)](
        inter,
        w2,
        w2_scale,
        topk_ids,
        topk_weights,
        out,
        K=K,
        I=I,
        TOPK=TOPK,
        BLOCK_N=bn2,
        BLOCK_I=bi2,
        num_warps=nw2,
        num_stages=1,
    )
    return out


import ctypes
import os

_INT4_LIB = None
_PREFILL_SCRATCH = {}


def _get_int4_lib():
    global _INT4_LIB
    if _INT4_LIB is None:
        src_dir = os.path.dirname(os.path.abspath(__file__))
        hip_src = os.path.join(src_dir, "mega_moe_int4_hip.hip")
        cache_dir = os.path.expanduser("~/.cache/sglang-rocm102")
        os.makedirs(cache_dir, exist_ok=True)
        so_path = os.path.join(cache_dir, "libmega_moe_int4_gfx90a.so")
        if (not os.path.exists(so_path)) or (
            os.path.exists(hip_src) and os.path.getmtime(hip_src) > os.path.getmtime(so_path)
        ):
            import subprocess
            subprocess.check_call(
                ["hipcc", "-O3", "--offload-arch=gfx90a", "-shared", "-fPIC", hip_src, "-o", so_path]
            )
        lib = ctypes.CDLL(so_path)
        lib.launch_mega_moe_int4_sdot4.argtypes = (
            [ctypes.c_void_p] * 13 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
        )
        lib.launch_unpack_int4_to_i8.argtypes = (
            [ctypes.c_void_p] * 4 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
        )
        _INT4_LIB = lib
    return _INT4_LIB


def hip_mega_moe_int4_forward(
    x: torch.Tensor,
    w1_u8: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_u8: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    inplace: bool = False,
) -> torch.Tensor:
    """SWAR sdot4 HIP Mega MoE for G128 symmetric INT4 on MI210 (1 <= M <= 8)."""
    M, K = x.shape
    I = w2_u8.shape[2] * 2
    TOPK = topk_ids.shape[1]
    dev = x.device
    x_eo = torch.empty((M, K // 4), dtype=torch.int32, device=dev)
    x_sc = torch.empty((M, K // 128), dtype=torch.float32, device=dev)
    inter = torch.empty((M, TOPK, I), dtype=torch.bfloat16, device=dev)
    inter_eo = torch.empty((M * TOPK, I // 4), dtype=torch.int32, device=dev)
    inter_sc = torch.empty((M * TOPK, I // 128), dtype=torch.float32, device=dev)
    out = x if inplace else torch.empty((M, K), dtype=torch.bfloat16, device=dev)
    stream = torch.cuda.current_stream(dev).cuda_stream
    lib = _get_int4_lib()
    lib.launch_mega_moe_int4_sdot4(
        x.data_ptr(),
        w1_u8.data_ptr(),
        w1_scale.data_ptr(),
        w2_u8.data_ptr(),
        w2_scale.data_ptr(),
        topk_ids.data_ptr(),
        topk_weights.data_ptr(),
        x_eo.data_ptr(),
        x_sc.data_ptr(),
        inter.data_ptr(),
        inter_eo.data_ptr(),
        inter_sc.data_ptr(),
        out.data_ptr(),
        M,
        K,
        I,
        TOPK,
        stream,
    )
    return out


def hip_unpack_int4_g128_to_i8_scratch(
    w_u8: torch.Tensor,
    w_scale: torch.Tensor,
    tag: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Unpack [E, N, K//2] uint8 G128 -> shared reusable [E, N, K] int8 + [E, N, 1] fp32."""
    E, N, K2 = w_u8.shape
    K = K2 * 2
    dev = w_u8.device
    key = (dev, tag, E, N, K)
    bufs = _PREFILL_SCRATCH.get(key)
    if bufs is None:
        # Dedicated reusable scratch per tag (w1_prefill=512MB, w2_prefill=256MB, shared across all 40 layers)
        w_i8 = torch.empty((E, N, K), dtype=torch.int8, device=dev)
        row_s = torch.empty((E, N, 1), dtype=torch.float32, device=dev)
        bufs = (w_i8, row_s)
        _PREFILL_SCRATCH[key] = bufs
    w_i8, row_s = bufs
    stream = torch.cuda.current_stream(dev).cuda_stream
    _get_int4_lib().launch_unpack_int4_to_i8(
        w_u8.data_ptr(), w_scale.data_ptr(), w_i8.data_ptr(), row_s.data_ptr(), E, N, K, stream
    )
    return w_i8, row_s

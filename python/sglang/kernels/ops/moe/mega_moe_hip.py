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

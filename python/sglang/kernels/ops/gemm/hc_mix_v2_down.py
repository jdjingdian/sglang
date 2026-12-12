"""
HC residual-mix v2, down projection (Split-K + in-kernel merge, one CTA merges).

Ported from `moe4-1.2/steps/s11b/work/v2b/hc_v2b_down.py` (s11b `json/v2b_final.json`).
Each (n-block, split) CTA writes its fp32 partial, then the last CTA to arrive
(picked with an atomic counter) sums the SPLIT_K partials in fixed sk order,
applies x * 1/hc and SiLU, writes the final ``t`` as bf16, and resets the counter.
The merge order is fixed, so the result is deterministic (no float atomics) and a
captured CUDA graph replays with the counters back in their initial state.

W_KMAJOR=1 reads a pre-transposed [K, LOWRANK] weight copy; 0 reads the original
[LOWRANK, K] weight. s11b measured the N-major (0) layout as the fastest, so that
is what the production configuration uses.
"""

from __future__ import annotations

import triton
import triton.language as tl


@triton.jit
def _hc_mix_v2_down_kernel(
    x_ptr,
    w_ptr,
    part_ptr,
    t_ptr,
    cnt_ptr,
    rows,
    inv_hc,
    K: tl.constexpr,            # hc * hs
    LOWRANK: tl.constexpr,
    K_PER_SPLIT: tl.constexpr,  # K // SPLIT_K
    SPLIT_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    W_KMAJOR: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_sk = tl.program_id(1)
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    mask_m = offs_m < rows
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K_PER_SPLIT, BLOCK_K):
        k = pid_sk * K_PER_SPLIT + k0 + offs_k
        xt = tl.load(
            x_ptr + offs_m[:, None] * K + k[None, :], mask=mask_m[:, None], other=0.0
        )
        if W_KMAJOR:
            w = tl.load(w_ptr + k[:, None] * LOWRANK + offs_n[None, :])
            acc = tl.dot(xt, w, acc)
        else:
            w = tl.load(w_ptr + offs_n[:, None] * K + k[None, :])
            acc = tl.dot(xt, tl.trans(w), acc)
    tl.store(
        part_ptr
        + pid_sk * (BLOCK_M * LOWRANK)
        + offs_m[:, None] * LOWRANK
        + offs_n[None, :],
        acc,
        mask=mask_m[:, None],
    )
    tl.debug_barrier()
    cnt = tl.atomic_add(cnt_ptr + pid_n, 1)
    if cnt == SPLIT_K - 1:
        tot = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for sk in tl.static_range(SPLIT_K):
            tot += tl.load(
                part_ptr
                + sk * (BLOCK_M * LOWRANK)
                + offs_m[:, None] * LOWRANK
                + offs_n[None, :],
                mask=mask_m[:, None],
                other=0.0,
            )
        a = tot * inv_hc
        tl.store(
            t_ptr + offs_m[:, None] * LOWRANK + offs_n[None, :],
            (a * tl.sigmoid(a)).to(t_ptr.dtype.element_ty),
            mask=mask_m[:, None],
        )
        tl.atomic_xchg(cnt_ptr + pid_n, 0)

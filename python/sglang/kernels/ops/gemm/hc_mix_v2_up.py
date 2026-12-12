"""
HC residual-mix v2, up projection (reads only the final ``t``).

Ported from `moe4-1.2/steps/s11b/work/v2b/hc_v2b_up.py` (s11b `json/v2b_final.json`).
The HC branches are folded into the N dimension of one ``tl.dot``, so every CTA
does its own intra-CTA mean. ``t`` is the bf16 [BLOCK_M, LOWRANK] output of the
down kernel (already x * 1/hc and SiLU applied), so the partial sums are read
once instead of SPLIT_K times.

``BLOCK_J`` is capped by the 64 KiB LDS budget: ``HC * BLOCK_J`` bf16 weight
columns times LOWRANK floats; ``BLOCK_J=32`` needs exactly 64 KiB, 64 does not fit.
"""

from __future__ import annotations

import triton
import triton.language as tl


@triton.jit
def _hc_mix_v2_up_kernel(
    t_ptr,
    wu_t_ptr,
    x_ptr,
    out_ptr,
    rows,
    inv_hc,
    HC: tl.constexpr,
    HS: tl.constexpr,
    LOWRANK: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_J: tl.constexpr,
):
    pid = tl.program_id(0)
    j0 = pid * BLOCK_J
    offs_m = tl.arange(0, BLOCK_M)
    mask_m = offs_m < rows
    offs_r = tl.arange(0, LOWRANK)
    t = tl.load(
        t_ptr + offs_m[:, None] * LOWRANK + offs_r[None, :],
        mask=mask_m[:, None],
        other=0.0,
    )
    offs_cj = tl.arange(0, HC * BLOCK_J)
    cc = offs_cj // BLOCK_J
    jj = offs_cj % BLOCK_J
    w = tl.load(
        wu_t_ptr + cc[None, :] * (LOWRANK * HS) + offs_r[:, None] * HS + (j0 + jj)[None, :]
    )
    logits = tl.dot(t, w)
    xg = tl.load(
        x_ptr + offs_m[:, None] * (HC * HS) + (cc * HS + j0 + jj)[None, :],
        mask=mask_m[:, None],
        other=0.0,
    ).to(tl.float32)
    acc = tl.sigmoid(logits) * xg
    acc = tl.reshape(acc, (BLOCK_M, HC, BLOCK_J))
    outv = tl.sum(acc, axis=1) * inv_hc
    tl.store(
        out_ptr + offs_m[:, None] * HS + (j0 + tl.arange(0, BLOCK_J))[None, :],
        outv.to(out_ptr.dtype.element_ty),
        mask=mask_m[:, None],
    )

# SPDX-License-Identifier: Apache-2.0
"""s03: zero-scratch W4A8 (INT4 weights, per-group INT8 activations) grouped MoE.

Replaces the ``M > 64`` prefill path that used to run
``hip_unpack_int4_g128_to_i8_scratch`` (768 MiB persistent INT8 scratch shared by
all 40 MoE layers) plus a per-token-quantised Triton W8A8 grouped GEMM.

Activations arrive already per-group quantised into an even/odd K-split pair
(``a_even / a_odd [M, K//2] int8`` + ``a_scale [M, K//GS] fp32``). One ``a_even``
element corresponds to exactly one packed INT4 weight byte, so every weight byte
is loaded exactly once and the nibbles are unpacked in registers
(``even = (u8 & 15) - 8``, ``odd = ((u8 >> 4) & 15) - 8``) before two native
``mfma_i32_32x32x8i8`` dots accumulate into one INT8 accumulator that is rescaled
with the true per-group activation *and* weight scales.

The weight tile is loaded K-major (``[BK, BN]``) so it feeds ``tl.dot`` directly:
no ``tl.trans`` and no LDS round-trip per scale group.

Exactly one ``@triton.jit`` lives in this file (Triton 3.9 ``JITFunction._set_src``
mis-parses files with several kernel definitions).

Gated from ``compressed_tensors_wNa16_moe.py`` by
``SGLANG_HIP_MEGA_MOE_INT4_FUSED_W4A8_PREFILL`` (default ``"1"``).
"""

from __future__ import annotations

import triton
import triton.language as tl


@triton.jit
def fused_moe_w4a8_eo_kernel(
    a_even_ptr,  # [M, K//2] int8, even-K half
    a_odd_ptr,  # [M, K//2] int8, odd-K half
    a_scale_ptr,  # [M, K//GS] fp32
    b_ptr,  # [E, N, K//2] uint8 packed INT4 (low nibble even K, high nibble odd K)
    b_scale_ptr,  # [E, N, K//GS] bf16 (true weight scales)
    c_ptr,  # [M*TOPK, N]
    topk_weights_ptr,  # [M*TOPK] fp32
    sorted_token_ids_ptr,  # [EM]
    expert_ids_ptr,  # [num_pid_m]
    num_tokens_post_padded_ptr,  # [1]
    num_valid_tokens,
    EM,
    NUM_EXPERTS: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    GS: tl.constexpr,
    TOPK: tl.constexpr,
    stride_am: tl.constexpr,
    stride_asm: tl.constexpr,
    stride_be: tl.constexpr,
    stride_bn: tl.constexpr,
    stride_bse: tl.constexpr,
    stride_bsn: tl.constexpr,
    stride_cm: tl.constexpr,
    stride_cn: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    DIVIDE_TOPK: tl.constexpr,
    MUL_ROUTED_WEIGHT: tl.constexpr,
):
    pid = tl.program_id(axis=0)
    num_pid_m = tl.cdiv(EM, BLOCK_SIZE_M)
    num_pid_n = tl.cdiv(N, BLOCK_SIZE_N)
    num_pid_in_group = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    num_tokens_post_padded = tl.load(num_tokens_post_padded_ptr)
    if pid_m * BLOCK_SIZE_M >= num_tokens_post_padded:
        return
    offs_token = tl.load(
        sorted_token_ids_ptr + pid_m * BLOCK_SIZE_M + tl.arange(0, BLOCK_SIZE_M)
    ).to(tl.int64)
    token_mask = offs_token < num_valid_tokens

    off_experts = tl.load(expert_ids_ptr + pid_m).to(tl.int64)
    if off_experts == -1:
        return
    n_active = tl.sum(token_mask.to(tl.int32))
    if n_active == 0:
        return
    off_experts = tl.where(off_experts < 0, 0, off_experts) % NUM_EXPERTS

    if DIVIDE_TOPK:
        row_ids = offs_token // TOPK
    else:
        row_ids = offs_token
    row_ids = row_ids % num_valid_tokens

    offs_bn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    bk2: tl.constexpr = GS // 2
    offs_k = tl.arange(0, bk2).to(tl.int64)

    a_even_base = a_even_ptr + row_ids[:, None] * stride_am + offs_k[None, :]
    a_odd_base = a_odd_ptr + row_ids[:, None] * stride_am + offs_k[None, :]
    b_base = b_ptr + off_experts * stride_be + offs_bn[None, :] * stride_bn + offs_k[:, None]
    b_sc_base = b_scale_ptr + off_experts * stride_bse + offs_bn * stride_bsn

    acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for k_grp in tl.range(0, K // GS):
        koff = k_grp * bk2
        a_ev = tl.load(a_even_base + koff, mask=token_mask[:, None], other=0)
        a_od = tl.load(a_odd_base + koff, mask=token_mask[:, None], other=0)
        b_u8 = tl.load(b_base + koff)
        b_i32 = b_u8.to(tl.int32)
        b_ev = ((b_i32 & 15) - 8).to(tl.int8)
        b_od = (((b_i32 >> 4) & 15) - 8).to(tl.int8)
        dot_i32 = tl.dot(a_ev, b_ev, out_dtype=tl.int32)
        dot_i32 = tl.dot(a_od, b_od, acc=dot_i32, out_dtype=tl.int32)
        a_sc = tl.load(a_scale_ptr + row_ids * stride_asm + k_grp,
                       mask=token_mask, other=0.0)
        b_sc = tl.load(b_sc_base + k_grp).to(tl.float32)
        acc += dot_i32.to(tl.float32) * (a_sc[:, None] * b_sc[None, :])

    if MUL_ROUTED_WEIGHT:
        moe_w = tl.load(topk_weights_ptr + offs_token, mask=token_mask, other=0.0)
        acc = acc * moe_w[:, None]

    offs_token_c = tl.minimum(offs_token, num_valid_tokens - 1)
    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N)
    c_mask = token_mask[:, None] & (offs_cn[None, :] < N)
    tl.store(
        c_ptr + offs_token_c[:, None] * stride_cm + offs_cn[None, :] * stride_cn,
        acc.to(tl.bfloat16),
        mask=c_mask,
    )

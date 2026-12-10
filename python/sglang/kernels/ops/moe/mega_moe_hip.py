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


"""s02 round2: grouped-active-expert SWAR sdot4 Mega-MoE wrapper (gfx90a).

Appended to `mega_moe_hip.py`. The ungrouped `hip_mega_moe_int4_forward`
(1 <= M <= 8) is untouched; M >= 9 is routed here by
`compressed_tensors_wNa16_moe.py` when SGLANG_HIP_MEGA_MOE_INT4_GROUPED=1.
"""
import ctypes
import os

_GROUPED_LIB = None
_GROUPED_BUF = {}


def _get_grouped_lib():
    global _GROUPED_LIB
    if _GROUPED_LIB is None:
        src_dir = os.path.dirname(os.path.abspath(__file__))
        hip_src = os.path.join(src_dir, "mega_moe_int4_hip.hip")
        cache_dir = os.path.expanduser("~/.cache/sglang-rocm102")
        os.makedirs(cache_dir, exist_ok=True)
        so_path = os.path.join(cache_dir, "libmega_moe_int4_gfx90a.so")
        # libmega_moe_int4_gfx90a.so is shared with the ungrouped launcher; the
        # grouped entry points live in the same TU (mega_moe_int4_hip.hip).
        need = (not os.path.exists(so_path)) or (
            os.path.exists(hip_src) and os.path.getmtime(hip_src) > os.path.getmtime(so_path)
        )
        if need:
            import subprocess

            tmp = so_path + ".tmp"
            subprocess.check_call(
                ["hipcc", "-O3", "--offload-arch=gfx90a",
                 "-shared", "-fPIC", hip_src, "-o", tmp]
            )
            os.replace(tmp, so_path)
        lib = ctypes.CDLL(so_path)
        sig = [ctypes.c_void_p] * 17 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
        for k in ("128", "64", "32"):
            getattr(lib, f"launch_s02_grouped_g{k}").argtypes = sig
        lib.launch_mega_moe_int4_sdot4.argtypes = (
            [ctypes.c_void_p] * 13 + [ctypes.c_int] * 4 + [ctypes.c_void_p]
        )
        lib.launch_unpack_int4_to_i8.argtypes = (
            [ctypes.c_void_p] * 4 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
        )
        _GROUPED_LIB = lib
    return _GROUPED_LIB


def _grouped_buffers(M, K, I, TOPK, group_size, dev):
    """Scratch sized for the MAX_M horizon (64) so nothing is ever allocated while a
    CUDA Graph is being captured; callers slice the first M rows.

    Allocating inside `torch.cuda.graph(...)` returns stale/illegal pointers, which is
    exactly the `mega_moe_up_sdot4_grouped_hip` page fault seen during decode capture.
    """
    cap = 64
    key = (cap, K, I, TOPK, group_size, str(dev))
    buf = _GROUPED_BUF.get(key)
    if buf is None:
        buf = {
            "x_eo": torch.empty((cap, K // 4), dtype=torch.int32, device=dev),
            "x_sc": torch.empty((cap, K // group_size), dtype=torch.float32, device=dev),
            "inter": torch.empty((cap, TOPK, I), dtype=torch.bfloat16, device=dev),
            "inter_eo": torch.empty((cap * TOPK, I // 4), dtype=torch.int32, device=dev),
            "inter_sc": torch.empty((cap * TOPK, I // group_size), dtype=torch.float32, device=dev),
            "e_off": torch.empty((257,), dtype=torch.int32, device=dev),
            "pairs": torch.empty((cap * TOPK,), dtype=torch.int32, device=dev),
            "active_e": torch.full((256,), -1, dtype=torch.int32, device=dev),
            "down_tmp": torch.empty((cap * TOPK, K), dtype=torch.bfloat16, device=dev),
        }
        _GROUPED_BUF[key] = buf
    return buf


def hip_grouped_moe_int4_forward(
    x: torch.Tensor,
    w1_i32: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_i32: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    group_size: int = 128,
    inplace: bool = False,
) -> torch.Tensor:
    """Grouped-active-expert SWAR sdot4 Mega MoE (M = 9..64, GS in {128,64,32}).

    Every active expert's INT4 tile is streamed once and reused for all of its
    (token, slot) pairs: HBM traffic drops from M*TOPK to #unique-experts copies.
    """
    M, K = x.shape
    # The model hands over the runtime tensors as uint8 views of the int32 words
    # ([E, 2I, K/2] uint8); normalise to I regardless of the incoming dtype.
    if w2_i32.dtype == torch.uint8:
        I = w2_i32.shape[2] * 2
    else:
        I = w2_i32.shape[2] * 8
    TOPK = topk_ids.shape[1]
    dev = x.device
    lib = _get_grouped_lib()
    b = _grouped_buffers(M, K, I, TOPK, group_size, dev)
    out = x if inplace else torch.empty((M, K), dtype=torch.bfloat16, device=dev)
    stream = torch.cuda.current_stream(dev).cuda_stream
    getattr(lib, f"launch_s02_grouped_g{group_size}")(
        x.data_ptr(),
        w1_i32.data_ptr(),
        w1_scale.data_ptr(),
        w2_i32.data_ptr(),
        w2_scale.data_ptr(),
        topk_ids.data_ptr(),
        topk_weights.data_ptr(),
        b["x_eo"].data_ptr(),
        b["x_sc"].data_ptr(),
        b["inter"].data_ptr(),
        b["inter_eo"].data_ptr(),
        b["inter_sc"].data_ptr(),
        b["e_off"].data_ptr(),
        b["pairs"].data_ptr(),
        b["active_e"].data_ptr(),
        b["down_tmp"].data_ptr(),
        out.data_ptr(),
        M,
        K,
        I,
        TOPK,
        stream,
    )
    return out
# SPDX-License-Identifier: Apache-2.0
"""s03: host orchestration for the zero-scratch W4A8 prefill MoE (gfx90a).

Appended to ``mega_moe_hip.py``.  The ``M <= 64`` grouped / ungrouped SWAR paths
(``hip_grouped_moe_int4_forward`` / ``hip_mega_moe_int4_forward``) are untouched;
the ``M > 64`` prefill path is routed here when
``SGLANG_HIP_MEGA_MOE_INT4_FUSED_W4A8_PREFILL`` is ``"1"`` (the default).

Every temporary lives in one fixed-size per-``(chunk, K, I, TOPK, GS)`` buffer set
sized for ``CHUNK_M`` token rows, so nothing is allocated during CUDA Graph
capture and the peak footprint is ``CHUNK_M * TOPK * (2I + I + K) * 2`` bytes
(~38 MiB at ``CHUNK_M = 1024``) instead of the legacy 768 MiB unpack scratch.
"""

import ctypes
import os

import torch
import triton

from sglang.kernels.ops.moe.fused_moe_w4a8_triton import fused_moe_w4a8_eo_kernel

_S03_LIB = None
_S03_BUF = {}

# (BLOCK_SIZE_M, BLOCK_SIZE_N, GROUP_SIZE_M, num_warps, num_stages) per GEMM phase.
# Chosen by sweep_w4a8.py at M=8192 on gfx90a: the align block is fixed at 64 so the
# sorted-token padding stays 25% instead of 50%, and BN=256/nw=4/ns=1 hits the measured
# dense INT8 MFMA roofline (~75 TOPS) on the gate/up shape.
S03_ALIGN_M = 64
S03_CONFIG_UP = (64, 256, 8, 4, 1)
S03_CONFIG_DOWN = (64, 256, 8, 4, 1)


def _env_int(name, default):
    try:
        return int(os.environ.get(name, str(default)))
    except ValueError:
        return default


def _s03_chunk_m():
    return max(256, _env_int("SGLANG_HIP_MEGA_MOE_INT4_W4A8_CHUNK_M", 8192))


def _get_s03_lib():
    global _S03_LIB
    if _S03_LIB is None:
        src_dir = os.path.dirname(os.path.abspath(__file__))
        hip_src = os.path.join(src_dir, "mega_moe_int4_hip.hip")
        cache_dir = os.path.expanduser("~/.cache/sglang-rocm102")
        os.makedirs(cache_dir, exist_ok=True)
        so_path = os.path.join(cache_dir, "libmega_moe_int4_gfx90a.so")
        need = (not os.path.exists(so_path)) or (
            os.path.exists(hip_src) and os.path.getmtime(hip_src) > os.path.getmtime(so_path)
        )
        if need:
            import subprocess

            tmp = so_path + ".tmp"
            subprocess.check_call(
                ["hipcc", "-O3", "--offload-arch=gfx90a", "-shared", "-fPIC", hip_src, "-o", tmp]
            )
            os.replace(tmp, so_path)
        lib = ctypes.CDLL(so_path)
        sig = [ctypes.c_void_p] * 4 + [ctypes.c_int] * 3 + [ctypes.c_void_p]
        lib.launch_s03_quant_x_eo_split.argtypes = sig
        lib.launch_s03_silu_mul_quant_eo_split.argtypes = sig
        _S03_LIB = lib
    return _S03_LIB


def _s03_buffers(chunk, K, I, TOPK, group_size, dev):
    key = (chunk, K, I, TOPK, group_size, str(dev))
    buf = _S03_BUF.get(key)
    if buf is None:
        rows = chunk * TOPK
        buf = {
            "a_ev": torch.empty((chunk, K // 2), dtype=torch.int8, device=dev),
            "a_od": torch.empty((chunk, K // 2), dtype=torch.int8, device=dev),
            "a_sc": torch.empty((chunk, K // group_size), dtype=torch.float32, device=dev),
            "c1": torch.empty((rows, 2 * I), dtype=torch.bfloat16, device=dev),
            "i_ev": torch.empty((rows, I // 2), dtype=torch.int8, device=dev),
            "i_od": torch.empty((rows, I // 2), dtype=torch.int8, device=dev),
            "i_sc": torch.empty((rows, I // group_size), dtype=torch.float32, device=dev),
            "c3": torch.empty((rows, K), dtype=torch.bfloat16, device=dev),
            "out": torch.empty((chunk, K), dtype=torch.bfloat16, device=dev),
        }
        _S03_BUF[key] = buf
    return buf


def _moe_align(topk_ids, E, block_m):
    from sglang.srt.layers.moe.moe_runner.triton_utils import moe_align_block_size

    return moe_align_block_size(topk_ids, block_m, E)


def w4a8_prefill_moe_forward(
    x: torch.Tensor,
    w1_u8: torch.Tensor,
    w1_scale: torch.Tensor,
    w2_u8: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    group_size: int = 128,
    inplace: bool = False,
) -> torch.Tensor:
    """Zero-768-MiB-scratch W4A8 grouped MoE for prefill (M > 64)."""
    M, K = x.shape
    I = w2_u8.shape[2] * 2
    E = w1_u8.shape[0]
    TOPK = topk_ids.shape[1]
    dev = x.device
    lib = _get_s03_lib()
    stream = torch.cuda.current_stream(dev).cuda_stream
    out = x if inplace else torch.empty((M, K), dtype=torch.bfloat16, device=dev)
    chunk = max(1, min(_s03_chunk_m(), M))
    b = _s03_buffers(chunk, K, I, TOPK, group_size, dev)

    bm_up, bn_up, gm_up, nw_up, ns_up = S03_CONFIG_UP
    bm_dn, bn_dn, gm_dn, nw_dn, ns_dn = S03_CONFIG_DOWN

    rows_buf = b["c1"].shape[0]
    for s0 in range(0, M, chunk):
        cm = min(chunk, M - s0)
        rows = cm * TOPK
        x_c = x[s0 : s0 + cm]
        tid_c = topk_ids[s0 : s0 + cm].contiguous()
        tw_c = topk_weights[s0 : s0 + cm].contiguous()

        lib.launch_s03_quant_x_eo_split(
            x_c.data_ptr(), b["a_ev"].data_ptr(), b["a_od"].data_ptr(),
            b["a_sc"].data_ptr(), cm, K, group_size, stream,
        )
        srt, eid, ntok = _moe_align(tid_c, E, S03_ALIGN_M)
        EM = srt.numel()
        c1 = b["c1"][:rows]
        # Padding (sentinel) slots are never stored by the GEMM, so clear them first:
        # keeps the intermediate (and therefore the whole forward) bit-deterministic.
        c1.zero_()
        grid = (triton.cdiv(EM, bm_up) * triton.cdiv(2 * I, bn_up),)
        fused_moe_w4a8_eo_kernel[grid](
            b["a_ev"], b["a_od"], b["a_sc"], w1_u8, w1_scale, c1, tw_c,
            srt, eid, ntok, rows, EM,
            NUM_EXPERTS=E, N=2 * I, K=K, GS=group_size, TOPK=TOPK,
            stride_am=K // 2, stride_asm=K // group_size,
            stride_be=w1_u8.stride(0), stride_bn=w1_u8.stride(1),
            stride_bse=w1_scale.stride(0), stride_bsn=w1_scale.stride(1),
            stride_cm=2 * I, stride_cn=1,
            BLOCK_SIZE_M=bm_up, BLOCK_SIZE_N=bn_up, GROUP_SIZE_M=gm_up,
            DIVIDE_TOPK=True, MUL_ROUTED_WEIGHT=False,
            num_warps=nw_up, num_stages=ns_up,
        )
        lib.launch_s03_silu_mul_quant_eo_split(
            c1.data_ptr(), b["i_ev"].data_ptr(), b["i_od"].data_ptr(),
            b["i_sc"].data_ptr(), rows, I, group_size, stream,
        )
        srt, eid, ntok = _moe_align(tid_c, E, S03_ALIGN_M)
        EM = srt.numel()
        c3 = b["c3"][:rows]
        c3.zero_()
        grid = (triton.cdiv(EM, bm_dn) * triton.cdiv(K, bn_dn),)
        fused_moe_w4a8_eo_kernel[grid](
            b["i_ev"], b["i_od"], b["i_sc"], w2_u8, w2_scale, c3, tw_c,
            srt, eid, ntok, rows, EM,
            NUM_EXPERTS=E, N=K, K=I, GS=group_size, TOPK=TOPK,
            stride_am=I // 2, stride_asm=I // group_size,
            stride_be=w2_u8.stride(0), stride_bn=w2_u8.stride(1),
            stride_bse=w2_scale.stride(0), stride_bsn=w2_scale.stride(1),
            stride_cm=K, stride_cn=1,
            BLOCK_SIZE_M=bm_dn, BLOCK_SIZE_N=bn_dn, GROUP_SIZE_M=gm_dn,
            DIVIDE_TOPK=False, MUL_ROUTED_WEIGHT=True,
            num_warps=nw_dn, num_stages=ns_dn,
        )
        out[s0 : s0 + cm] = c3.view(cm, TOPK, K).sum(dim=1)
    return out
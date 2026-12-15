"""Fused HC low-rank mix for decode-size batches.

One persistent kernel replaces the five-kernel `GatedResidual._mix_compute` chain.
One CTA per SM keeps every CTA resident, so the software grid barrier cannot deadlock;
the last CTA to finish resets the barrier counters,
so a captured CUDA graph replays with them in their initial state.
Row counts beyond ``_FUSED_MIX_MAX_ROWS`` stay on the torch.compile path.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from sglang.kernels.arch import current_arch
from sglang.kernels.ops.gemm.hc_mix_v2_down import _hc_mix_v2_down_kernel
from sglang.kernels.ops.gemm.hc_mix_v2_up import _hc_mix_v2_up_kernel
from sglang.srt.utils import is_hip, is_npu

_is_npu = is_npu()
_is_hip = is_hip()

_FUSED_MIX_MAX_ROWS = 16

# Row counts the v2 Split-K pair handles. rows == 1 stays on the m1 pair and rows
# above this stay on the torch.compile chain. 64 covers a 4-request speculative
# verify (4 x (1 + 8) = 36 rows), which is what bs4 runs in the server.
_V2_MAX_ROWS = 64
# s11b's fastest 200 W configuration, measured on the MI210 at 64 KiB LDS.
# The down kernel reads the weights in their stored [LOWRANK, K] layout
# (w_k_major = 0): the pre-transposed K-major variant was slower in every sweep.
_V2_DOWN_BLOCK_N = 16
_V2_DOWN_BLOCK_K = 1024
_V2_DOWN_SPLIT_K = 8
_V2_DOWN_NUM_WARPS = 4
_V2_DOWN_NUM_STAGES = 1
_V2_DOWN_W_K_MAJOR = 0
_V2_UP_BLOCK_J = 32
_V2_UP_NUM_WARPS = 4
_V2_UP_NUM_STAGES = 1
# rows 33-64 run a BLOCK_M=64 tile (s13). That doubles the [BLOCK_M, BLOCK_K] LDS
# tile to 2 * 64 * BLOCK_K bytes, so BLOCK_K=1024 no longer fits (131072 B >
# 65536 B) and this tile uses the K=512 / split_k=4 variant instead. 8 warps for
# the up kernel is worth 1.4-1.9 us at 36 and 64 rows (s13 offline sweep).
_V2_WIDE_MAX_ROWS = 64
_V2_WIDE_BLOCK_N = 16
_V2_WIDE_BLOCK_K = 512
_V2_WIDE_SPLIT_K = 4
_V2_WIDE_NUM_WARPS = 4
_V2_WIDE_NUM_STAGES = 1
_V2_WIDE_W_K_MAJOR = 0
_V2_WIDE_UP_BLOCK_J = 32
_V2_WIDE_UP_NUM_WARPS = 8
_V2_WIDE_UP_NUM_STAGES = 1


@triton.jit
def _grid_barrier(counter_ptr, num_ctas):
    tl.atomic_add(counter_ptr, 1, sem="acq_rel", scope="gpu")
    while tl.atomic_add(counter_ptr, 0, sem="acq_rel", scope="gpu") < num_ctas:
        pass


@triton.jit
def _hc_mix_persistent_kernel(
    x_ptr,
    w_down_ptr,
    w_up_ptr,
    t_raw_ptr,
    out_ptr,
    counters_ptr,
    K,
    LOWRANK,
    HS,
    num_rows,
    num_ctas,
    inv_hc,
    ROWS: tl.constexpr,
    HC: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_J: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_m = tl.arange(0, ROWS)
    mask_m = offs_m < num_rows

    zero_span = ROWS * LOWRANK
    offs_z = tl.arange(0, 256)
    for z0 in range(pid * 256, zero_span, num_ctas * 256):
        idx = z0 + offs_z
        tl.store(t_raw_ptr + idx, 0.0, mask=idx < zero_span)
    _grid_barrier(counters_ptr + 0, num_ctas)

    offs_k = tl.arange(0, BLOCK_K)
    offs_n = tl.arange(0, BLOCK_N)
    n_blocks = tl.cdiv(LOWRANK, BLOCK_N)
    k_chunks = tl.cdiv(K, BLOCK_K)
    for tile in range(pid, n_blocks * k_chunks, num_ctas):
        nb = tile % n_blocks
        kc = tile // n_blocks
        n = nb * BLOCK_N + offs_n
        k = kc * BLOCK_K + offs_k
        mask_n = n < LOWRANK
        xt = tl.load(
            x_ptr + offs_m[:, None] * K + k[None, :],
            mask=mask_m[:, None],
            other=0.0,
        )
        w = tl.load(
            w_down_ptr + n[:, None] * K + k[None, :],
            mask=mask_n[:, None],
            other=0.0,
        )
        acc = tl.dot(xt, tl.trans(w))
        tl.atomic_add(
            t_raw_ptr + offs_m[:, None] * LOWRANK + n[None, :],
            acc,
            mask=mask_n[None, :],
            sem="relaxed",
            scope="gpu",
        )
    _grid_barrier(counters_ptr + 1, num_ctas)

    offs_j = tl.arange(0, BLOCK_J)
    offs_r = tl.arange(0, BLOCK_R)
    offs_g = tl.arange(0, HC)
    j_blocks = tl.cdiv(HS, BLOCK_J)
    for jb in range(pid, j_blocks, num_ctas):
        j = jb * BLOCK_J + offs_j
        mask_j = j < HS
        gj = offs_g[:, None] * HS + j[None, :]
        gj_flat = tl.reshape(gj, (HC * BLOCK_J,))
        mask_gj = tl.reshape(
            tl.broadcast_to(mask_j[None, :], (HC, BLOCK_J)), (HC * BLOCK_J,)
        )
        acc = tl.zeros((ROWS, HC * BLOCK_J), dtype=tl.float32)
        for r0 in range(0, LOWRANK, BLOCK_R):
            r = r0 + offs_r
            mask_r = r < LOWRANK
            a = tl.load(
                t_raw_ptr + offs_m[:, None] * LOWRANK + r[None, :],
                mask=mask_r[None, :],
                other=0.0,
            )
            a = a * inv_hc
            t = (a * tl.sigmoid(a)).to(x_ptr.dtype.element_ty)
            w = tl.load(
                w_up_ptr + gj_flat[:, None] * LOWRANK + r[None, :],
                mask=mask_gj[:, None] & mask_r[None, :],
                other=0.0,
            )
            acc = tl.dot(t, tl.trans(w), acc)
        gate = tl.sigmoid(tl.reshape(acc, (ROWS, HC, BLOCK_J)))
        xg = tl.load(
            x_ptr
            + offs_m[:, None, None] * (HC * HS)
            + offs_g[None, :, None] * HS
            + j[None, None, :],
            mask=mask_m[:, None, None] & mask_j[None, None, :],
            other=0.0,
        ).to(tl.float32)
        out = tl.sum(gate * xg, axis=1) * inv_hc
        tl.store(
            out_ptr + offs_m[:, None] * HS + j[None, :],
            out.to(out_ptr.dtype.element_ty),
            mask=mask_m[:, None] & mask_j[None, :],
        )

    ticket = tl.atomic_add(counters_ptr + 2, 1, sem="acq_rel", scope="gpu")
    if ticket == num_ctas - 1:
        tl.store(counters_ptr + 0, 0)
        tl.store(counters_ptr + 1, 0)
        tl.store(counters_ptr + 2, 0)


_counters_cache = {}


def _get_counters(device: torch.device) -> torch.Tensor:
    buf = _counters_cache.get(device)
    if buf is None:
        buf = torch.zeros(3, dtype=torch.int32, device=device)
        _counters_cache[device] = buf
    return buf


def _deterministic_inference() -> bool:
    from sglang.srt.runtime_context import get_exec

    try:
        exec_cfg = get_exec()
    except ValueError:
        return False
    return bool(exec_cfg.deterministic.enable_deterministic_inference)




@triton.jit
def _hc_mix_down_hip_m1_kernel(
    x_ptr,
    w_down_ptr,
    t_ptr,
    K,
    LOWRANK,
    inv_hc,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Barrier-free, atomic-free M=1 down projection + SiLU for HIP (CDNA2)."""
    pid = tl.program_id(0)
    n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = n < LOWRANK
    offs_k = tl.arange(0, BLOCK_K)
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        k = k0 + offs_k
        x = tl.load(x_ptr + k).to(tl.float32)
        w = tl.load(
            w_down_ptr + n[:, None] * K + k[None, :],
            mask=mask_n[:, None],
            other=0.0,
        ).to(tl.float32)
        acc += tl.sum(w * x[None, :], axis=1)
    a = acc * inv_hc
    t = (a * tl.sigmoid(a)).to(t_ptr.dtype.element_ty)
    tl.store(t_ptr + n, t, mask=mask_n)


@triton.jit
def _hc_mix_down_hip_mfma_kernel(
    x_ptr,
    w_down_ptr,
    partial_ptr,
    K,
    LOWRANK,
    num_rows,
    K_PER_SPLIT: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    """Split-K pure-MFMA down projection for 1 < rows <= 16 (zero atomics, zero barriers)."""
    pid_n = tl.program_id(0)
    pid_sk = tl.program_id(1)
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_m = offs_m < num_rows
    mask_n = offs_n < LOWRANK
    offs_k = tl.arange(0, BLOCK_K)
    k_start = pid_sk * K_PER_SPLIT
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K_PER_SPLIT, BLOCK_K):
        k = k_start + k0 + offs_k
        mask_k = k < K
        x = tl.load(
            x_ptr + offs_m[:, None] * K + k[None, :],
            mask=mask_m[:, None] & mask_k[None, :],
            other=0.0,
        )
        w = tl.load(
            w_down_ptr + offs_n[:, None] * K + k[None, :],
            mask=mask_n[:, None] & mask_k[None, :],
            other=0.0,
        )
        acc = tl.dot(x, tl.trans(w), acc)
    tl.store(
        partial_ptr
        + pid_sk * (BLOCK_M * LOWRANK)
        + offs_m[:, None] * LOWRANK
        + offs_n[None, :],
        acc,
        mask=mask_m[:, None] & mask_n[None, :],
    )


@triton.jit
def _hc_mix_up_hip_m1_kernel(
    t_ptr,
    w_up_ptr,
    x_ptr,
    out_ptr,
    LOWRANK,
    HS,
    inv_hc,
    HC: tl.constexpr,
    BLOCK_J: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    """Barrier-free M=1 fused up projection + sigmoid gate + branch mean for HIP."""
    pid = tl.program_id(0)
    j = pid * BLOCK_J + tl.arange(0, BLOCK_J)
    mask_j = j < HS
    offs_r = tl.arange(0, BLOCK_R)
    acc = tl.zeros((BLOCK_J,), dtype=tl.float32)
    if LOWRANK <= BLOCK_R:
        mask_r = offs_r < LOWRANK
        t_vec = tl.load(t_ptr + offs_r, mask=mask_r, other=0.0).to(tl.float32)
        for c in tl.static_range(HC):
            w = tl.load(
                w_up_ptr + (c * HS + j)[:, None] * LOWRANK + offs_r[None, :],
                mask=mask_j[:, None] & mask_r[None, :],
                other=0.0,
            ).to(tl.float32)
            logits = tl.sum(w * t_vec[None, :], axis=1)
            xg = tl.load(x_ptr + c * HS + j, mask=mask_j, other=0.0).to(tl.float32)
            acc += tl.sigmoid(logits) * xg
    else:
        for c in tl.static_range(HC):
            logits = tl.zeros((BLOCK_J,), dtype=tl.float32)
            for r0 in range(0, LOWRANK, BLOCK_R):
                r = r0 + offs_r
                mask_r = r < LOWRANK
                t_vec = tl.load(t_ptr + r, mask=mask_r, other=0.0).to(tl.float32)
                w = tl.load(
                    w_up_ptr + (c * HS + j)[:, None] * LOWRANK + r[None, :],
                    mask=mask_j[:, None] & mask_r[None, :],
                    other=0.0,
                ).to(tl.float32)
                logits += tl.sum(w * t_vec[None, :], axis=1)
            xg = tl.load(x_ptr + c * HS + j, mask=mask_j, other=0.0).to(tl.float32)
            acc += tl.sigmoid(logits) * xg
    tl.store(out_ptr + j, (acc * inv_hc).to(out_ptr.dtype.element_ty), mask=mask_j)


@triton.jit
def _hc_mix_up_hip_mfma_kernel(
    partial_ptr,
    w_up_ptr,
    x_ptr,
    out_ptr,
    LOWRANK,
    HS,
    num_rows,
    inv_hc,
    HC: tl.constexpr,
    SPLIT_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_J: tl.constexpr,
    BLOCK_R: tl.constexpr,
):
    """Reduce Split-K partials + SiLU + pure-MFMA up projection + sigmoid gate + mean."""
    pid = tl.program_id(0)
    j = pid * BLOCK_J + tl.arange(0, BLOCK_J)
    mask_j = j < HS
    offs_m = tl.arange(0, BLOCK_M)
    mask_m = offs_m < num_rows
    offs_r = tl.arange(0, BLOCK_R)
    acc = tl.zeros((BLOCK_M, BLOCK_J), dtype=tl.float32)
    for c in tl.static_range(HC):
        logits = tl.zeros((BLOCK_M, BLOCK_J), dtype=tl.float32)
        for r0 in range(0, LOWRANK, BLOCK_R):
            r = r0 + offs_r
            mask_r = r < LOWRANK
            t_sum = tl.zeros((BLOCK_M, BLOCK_R), dtype=tl.float32)
            for sk in tl.static_range(SPLIT_K):
                t_sum += tl.load(
                    partial_ptr
                    + sk * (BLOCK_M * LOWRANK)
                    + offs_m[:, None] * LOWRANK
                    + r[None, :],
                    mask=mask_m[:, None] & mask_r[None, :],
                    other=0.0,
                )
            a = t_sum * inv_hc
            t = (a * tl.sigmoid(a)).to(x_ptr.dtype.element_ty)
            w = tl.load(
                w_up_ptr + (c * HS + j)[:, None] * LOWRANK + r[None, :],
                mask=mask_j[:, None] & mask_r[None, :],
                other=0.0,
            )
            logits = tl.dot(t, tl.trans(w), logits)
        xg = tl.load(
            x_ptr + offs_m[:, None] * (HC * HS) + c * HS + j[None, :],
            mask=mask_m[:, None] & mask_j[None, :],
            other=0.0,
        ).to(tl.float32)
        acc += tl.sigmoid(logits) * xg
    tl.store(
        out_ptr + offs_m[:, None] * HS + j[None, :],
        (acc * inv_hc).to(out_ptr.dtype.element_ty),
        mask=mask_m[:, None] & mask_j[None, :],
    )


def _fused_hc_mix_hip(
    hyper_input_normed: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    hc: int,
    hs: int,
    *,
    down_bn: int = 2,
    down_bk: int = 1024,
    down_nw: int = 4,
    up_bj: int = 8,
    up_nw: int = 4,
) -> torch.Tensor:
    rows, k = hyper_input_normed.shape
    lowrank = w_down.shape[0]
    device = hyper_input_normed.device
    out = torch.empty((rows, hs), dtype=hyper_input_normed.dtype, device=device)
    if rows == 0:
        return out
    if rows == 1:
        t_buf = torch.empty((1, lowrank), dtype=hyper_input_normed.dtype, device=device)
        block_r = min(256, triton.next_power_of_2(lowrank))
        _hc_mix_down_hip_m1_kernel[(triton.cdiv(lowrank, down_bn),)](
            hyper_input_normed,
            w_down,
            t_buf,
            k,
            lowrank,
            1.0 / hc,
            BLOCK_N=down_bn,
            BLOCK_K=down_bk,
            num_warps=down_nw,
            num_stages=1,
        )
        _hc_mix_up_hip_m1_kernel[(triton.cdiv(hs, up_bj),)](
            t_buf,
            w_up,
            hyper_input_normed,
            out,
            lowrank,
            hs,
            1.0 / hc,
            HC=hc,
            BLOCK_J=up_bj,
            BLOCK_R=block_r,
            num_warps=up_nw,
            num_stages=1,
        )
        return out

    # Batched 1 < rows <= 16: pure MFMA Split-K down + fused reduce/SiLU/up (zero atomics!)
    block_m = 16
    block_n = 16
    split_k = 8
    k_per_split = triton.cdiv(k, split_k)
    # Round k_per_split up to multiple of 128
    k_per_split = triton.cdiv(k_per_split, 128) * 128
    split_k = triton.cdiv(k, k_per_split)
    partial = torch.empty((split_k, block_m, lowrank), dtype=torch.float32, device=device)
    _hc_mix_down_hip_mfma_kernel[(triton.cdiv(lowrank, block_n), split_k)](
        hyper_input_normed,
        w_down,
        partial,
        k,
        lowrank,
        rows,
        K_PER_SPLIT=k_per_split,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_K=128,
        num_warps=4,
        num_stages=1,
    )
    block_j = 16
    block_r = min(128, triton.next_power_of_2(lowrank))
    _hc_mix_up_hip_mfma_kernel[(triton.cdiv(hs, block_j),)](
        partial,
        w_up,
        hyper_input_normed,
        out,
        lowrank,
        hs,
        rows,
        1.0 / hc,
        HC=hc,
        SPLIT_K=split_k,
        BLOCK_M=block_m,
        BLOCK_J=block_j,
        BLOCK_R=block_r,
        num_warps=4,
        num_stages=1,
    )
    return out


def hc_mix_v2_block_m(rows: int) -> int:
    """``BLOCK_M`` the v2 kernels use for ``rows`` (also the caller's tile height)."""
    if rows <= 16:
        return 16
    return 32 if rows <= 32 else 64


def _v2_launch_config(rows: int) -> dict:
    """Down/up launch constants for ``rows``: the 16/32-row tile or the 33-64 wide tile."""
    if rows <= 32:
        return {
            "block_n": _V2_DOWN_BLOCK_N,
            "block_k": _V2_DOWN_BLOCK_K,
            "split_k": _V2_DOWN_SPLIT_K,
            "num_warps": _V2_DOWN_NUM_WARPS,
            "num_stages": _V2_DOWN_NUM_STAGES,
            "w_k_major": _V2_DOWN_W_K_MAJOR,
            "block_j": _V2_UP_BLOCK_J,
            "up_num_warps": _V2_UP_NUM_WARPS,
            "up_num_stages": _V2_UP_NUM_STAGES,
        }
    return {
        "block_n": _V2_WIDE_BLOCK_N,
        "block_k": _V2_WIDE_BLOCK_K,
        "split_k": _V2_WIDE_SPLIT_K,
        "num_warps": _V2_WIDE_NUM_WARPS,
        "num_stages": _V2_WIDE_NUM_STAGES,
        "w_k_major": _V2_WIDE_W_K_MAJOR,
        "block_j": _V2_WIDE_UP_BLOCK_J,
        "up_num_warps": _V2_WIDE_UP_NUM_WARPS,
        "up_num_stages": _V2_WIDE_UP_NUM_STAGES,
    }


def hc_mix_v2_default_parts(rows: int = 16) -> tuple[int, int]:
    """``(split_k, num_n_blocks)`` the v2 down kernel launches with at ``rows``."""
    cfg = _v2_launch_config(rows)
    return cfg["split_k"], 256 // cfg["block_n"]


def v2_supported(
    hyper_input_normed: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    w_up_t: torch.Tensor | None = None,
    hc: int = 4,
    hs: int = 2048,
) -> bool:
    """Shapes and dtypes the v2 Split-K pair handles (1 < rows <= ``_V2_MAX_ROWS``).

    ``w_up_t`` is the [HC, LOWRANK, HS] up-weight copy the up kernel reads; it must
    be prepared before graph capture, so a None here means "not prepared yet".
    """
    if (
        _is_npu
        or not _is_hip
        or not hyper_input_normed.is_cuda
        or hyper_input_normed.dim() != 2
        or hyper_input_normed.dtype not in (torch.bfloat16, torch.float16)
        or not hyper_input_normed.is_contiguous()
    ):
        return False
    rows, k = hyper_input_normed.shape
    if rows <= 1 or rows > _V2_MAX_ROWS or k != hc * hs or k % 2048 != 0:
        return False
    if w_down.dtype != hyper_input_normed.dtype or w_up.dtype != hyper_input_normed.dtype:
        return False
    if not w_down.is_contiguous() or not w_up.is_contiguous():
        return False
    lowrank = w_down.shape[0]
    cfg = _v2_launch_config(rows)
    return (
        lowrank > 0
        and w_down.shape[1] == k
        and lowrank % cfg["block_n"] == 0
        and k % (cfg["split_k"] * cfg["block_k"]) == 0
        and (k // cfg["split_k"]) % cfg["block_k"] == 0
        and hs % cfg["block_j"] == 0
        and w_up_t is not None
        and w_up_t.is_contiguous()
        and w_up_t.dtype == hyper_input_normed.dtype
        and w_up_t.numel() == hc * lowrank * hs
    )


def fused_hc_mix_supported(
    hyper_input_normed: torch.Tensor, w_down: torch.Tensor, w_up: torch.Tensor
) -> bool:
    # The CUDA persistent kernel uses device-scope atomics, so skip when
    # deterministic; the HIP 2-kernel path has no atomics and is deterministic.
    if not _is_hip and _deterministic_inference():
        return False
    return (
        not _is_npu
        and hyper_input_normed.is_cuda
        and hyper_input_normed.dtype in (torch.bfloat16, torch.float16)
        and w_down.dtype == hyper_input_normed.dtype
        and w_up.dtype == hyper_input_normed.dtype
        and hyper_input_normed.shape[0] <= _FUSED_MIX_MAX_ROWS
        and hyper_input_normed.dim() == 2
        and hyper_input_normed.shape[1] % 2048 == 0
        and hyper_input_normed.is_contiguous()
        and w_down.is_contiguous()
        and w_up.is_contiguous()
    )


def fused_hc_mix_v2(
    hyper_input_normed: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    w_up_t: torch.Tensor,
    hc: int,
    hs: int,
    counters: torch.Tensor | None = None,
) -> torch.Tensor:
    """Split-K down with an in-kernel merge, then an up pass that reads only ``t``.

    Buffers are allocated per call, so they land in the CUDA graph pool on capture
    and are reused on replay. The down kernel's arrival counters are zeroed here and
    reset in-kernel, so replaying the graph starts from the initial state.

    ``counters`` (optional): a pre-zeroed int32 buffer of at least
    ``lowrank // block_n`` elements on the input device, owned by the caller
    (GatedResidual._mix_v2_counters, allocated before graph capture). When
    supplied it is reused as-is, so decode no longer launches a ``torch.zeros``
    fill kernel per HC site; the down kernel resets the entries it touched to
    zero before returning, so the buffer is reusable on every replay. When omitted
    (offline callers) a fresh zeroed buffer is allocated as before.
    """
    rows, k = hyper_input_normed.shape
    lowrank = w_down.shape[0]
    device = hyper_input_normed.device
    dtype = hyper_input_normed.dtype
    block_m = hc_mix_v2_block_m(rows)
    cfg = _v2_launch_config(rows)
    split_k = cfg["split_k"]
    t = torch.empty((block_m, lowrank), dtype=dtype, device=device)
    partial = torch.empty((split_k, block_m, lowrank), dtype=torch.float32, device=device)
    n_counters = lowrank // cfg["block_n"]
    if (
        counters is not None
        and counters.dtype == torch.int32
        and counters.device == device
        and counters.numel() >= n_counters
        and counters.is_contiguous()
    ):
        # Reuse in place (zero allocations, zero fill kernels). Slice when the
        # preallocated buffer is larger than this config's block count.
        if counters.numel() != n_counters:
            counters = counters[:n_counters]
    else:
        counters = torch.zeros((n_counters,), dtype=torch.int32, device=device)
    out = torch.empty((rows, hs), dtype=dtype, device=device)
    _hc_mix_v2_down_kernel[(lowrank // cfg["block_n"], split_k)](
        hyper_input_normed,
        w_down,
        partial,
        t,
        counters,
        rows,
        1.0 / hc,
        K=k,
        LOWRANK=lowrank,
        K_PER_SPLIT=k // split_k,
        SPLIT_K=split_k,
        BLOCK_M=block_m,
        BLOCK_N=cfg["block_n"],
        BLOCK_K=cfg["block_k"],
        W_KMAJOR=cfg["w_k_major"],
        num_warps=cfg["num_warps"],
        num_stages=cfg["num_stages"],
    )
    _hc_mix_v2_up_kernel[(hs // cfg["block_j"],)](
        t,
        w_up_t,
        hyper_input_normed,
        out,
        rows,
        1.0 / hc,
        HC=hc,
        HS=hs,
        LOWRANK=lowrank,
        BLOCK_M=block_m,
        BLOCK_J=cfg["block_j"],
        num_warps=cfg["up_num_warps"],
        num_stages=cfg["up_num_stages"],
    )
    return out


def fused_hc_mix(
    hyper_input_normed: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    hc: int,
    hs: int,
    w_up_t: torch.Tensor | None = None,
    counters: torch.Tensor | None = None,
) -> torch.Tensor:
    if w_up_t is not None and v2_supported(hyper_input_normed, w_down, w_up, w_up_t, hc, hs):
        return fused_hc_mix_v2(
            hyper_input_normed, w_down, w_up, w_up_t, hc, hs, counters=counters
        )
    if _is_hip:
        return _fused_hc_mix_hip(hyper_input_normed, w_down, w_up, hc, hs)
    rows, k = hyper_input_normed.shape
    lowrank = w_down.shape[0]
    rows_pad = 16
    device = hyper_input_normed.device
    num_ctas = current_arch().num_sms
    t_raw = torch.empty((rows_pad, lowrank), dtype=torch.float32, device=device)
    out = torch.empty((rows, hs), dtype=hyper_input_normed.dtype, device=device)
    if rows == 0:
        return out
    _hc_mix_persistent_kernel[(num_ctas,)](
        hyper_input_normed,
        w_down,
        w_up,
        t_raw,
        out,
        _get_counters(device),
        k,
        lowrank,
        hs,
        rows,
        num_ctas,
        1.0 / hc,
        ROWS=rows_pad,
        HC=hc,
        BLOCK_N=32,
        BLOCK_K=256,
        BLOCK_J=32,
        BLOCK_R=64,
        num_warps=8,
    )
    return out

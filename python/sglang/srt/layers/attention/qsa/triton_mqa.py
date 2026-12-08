import math
from typing import Optional

import torch

import triton
import triton.language as tl


# ---------------------------------------------------------------------------
# Launch configuration, selected by a sweep on MI210 (gfx90a, bf16, heads=4,
# head_dim=128) over BLOCK_M {32,64,128} x BLOCK_N {64,128} x warps {2,4,8}.
#     prefill :  M=512 N=65536 0.694 ms (64/64/2) vs 0.700 ms (64/128/4);
#                M=512 N=8192 0.088 ms and M=128 N=65536 0.136 ms (64/128/4).
#     decode  :  B=1 ctx=65536 0.089 ms (128/4/1), B=1 ctx=8192 0.087 ms,
#                B=8 mixed 0.080 ms.
# The two prefill tiles tie on the large case; BLOCK_M=64 with BLOCK_N=128 and
# four warps is the best or within 1% of best on every shape, so it is fixed
# here and shared with the request-relative variant.
# ---------------------------------------------------------------------------
_PREFILL_BLOCK_M = 64
_PREFILL_BLOCK_N = 128
_PREFILL_NUM_WARPS = 4
_PREFILL_NUM_STAGES = 1

_DECODE_BLOCK_N = 128
_DECODE_NUM_WARPS = 4
_DECODE_NUM_STAGES = 1

_I32_MAX = tl.constexpr(2147483647)


@triton.jit
def _qsa_mqa_prefill_kernel(
    q_ptr,
    k_ptr,
    logits_ptr,
    starts_ptr,
    ends_ptr,
    M,
    N,
    sq_m,
    sq_h,
    sq_d,
    sk_n,
    sk_d,
    stride_l_m,
    inv_scale,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    row_start = pid_m * BLOCK_M
    col_start = pid_n * BLOCK_N

    rows = row_start + tl.arange(0, BLOCK_M)
    row_ok = rows < M
    cols = col_start + tl.arange(0, BLOCK_N)
    col_ok = cols < N

    # int64 addresses: a [tokens, keys] fp32 matrix of a long context overflows
    # int32 once the row stride is multiplied by the row index.
    rows64 = rows.to(tl.int64)
    cols64 = cols.to(tl.int64)
    logits_ptrs = logits_ptr + rows64[:, None] * stride_l_m + cols64[None, :]

    rs = tl.load(starts_ptr + rows, mask=row_ok, other=0).to(tl.int64)
    re = tl.load(ends_ptr + rows, mask=row_ok, other=0).to(tl.int64)

    # Whole-tile early exit: no row of this tile scores any column of it.
    tile_min_s = tl.min(tl.where(row_ok, rs, _I32_MAX), axis=0)
    tile_max_e = tl.max(tl.where(row_ok, re, -1), axis=0)
    if col_start >= tile_max_e or col_start + BLOCK_N <= tile_min_s:
        # -inf, not a skipped store: the caller only guarantees allocation.
        tl.store(
            logits_ptrs,
            tl.full((BLOCK_M, BLOCK_N), -float("inf"), dtype=tl.float32),
            mask=row_ok[:, None] & col_ok[None, :],
        )
        return

    dims = tl.arange(0, BLOCK_D)
    d_ok = dims < HEAD_DIM
    # K is loaded once per tile; all heads reuse it.
    keys = tl.load(
        k_ptr + cols64[None, :] * sk_n + dims[:, None] * sk_d,
        mask=col_ok[None, :] & d_ok[:, None],
        other=0.0,
    )

    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for h in tl.static_range(0, NUM_HEADS):
        q_h = tl.load(
            q_ptr + rows64[:, None] * sq_m + h * sq_h + dims[None, :] * sq_d,
            mask=row_ok[:, None] & d_ok[None, :],
            other=0.0,
        )
        acc += tl.maximum(tl.dot(q_h, keys, out_dtype=tl.float32), 0.0)
    acc = acc * inv_scale

    valid = (
        row_ok[:, None]
        & col_ok[None, :]
        & (cols[None, :] >= rs[:, None])
        & (cols[None, :] < re[:, None])
    )
    tl.store(
        logits_ptrs,
        tl.where(valid, acc, -float("inf")),
        mask=row_ok[:, None] & col_ok[None, :],
    )


@triton.jit
def _qsa_mqa_prefill_relative_kernel(
    q_ptr,
    k_ptr,
    logits_ptr,
    starts_ptr,
    ends_ptr,
    M,
    N,
    WIDTH,
    sq_m,
    sq_h,
    sq_d,
    sk_n,
    sk_d,
    stride_l_m,
    inv_scale,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_D: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    row_start = pid_m * BLOCK_M
    col_start = pid_n * BLOCK_N

    rows = row_start + tl.arange(0, BLOCK_M)
    row_ok = rows < M
    cols = col_start + tl.arange(0, BLOCK_N)
    col_ok = cols < WIDTH

    rows64 = rows.to(tl.int64)
    cols64 = cols.to(tl.int64)
    logits_ptrs = logits_ptr + rows64[:, None] * stride_l_m + cols64[None, :]
    out_mask = row_ok[:, None] & col_ok[None, :]

    rs_i = tl.load(starts_ptr + rows, mask=row_ok, other=0)
    re_i = tl.load(ends_ptr + rows, mask=row_ok, other=0)
    rs = rs_i.to(tl.int64)
    rlen = (re_i - rs_i).to(tl.int64)

    # Whole-tile early exit: every column of this tile is past every row's end.
    max_len = tl.max(tl.where(row_ok, rlen, 0), axis=0)
    if col_start >= max_len:
        tl.store(
            logits_ptrs,
            tl.full((BLOCK_M, BLOCK_N), -float("inf"), dtype=tl.float32),
            mask=out_mask,
        )
        return

    dims = tl.arange(0, BLOCK_D)
    d_ok = dims < HEAD_DIM

    min_s = tl.min(tl.where(row_ok, rs_i, _I32_MAX), axis=0)
    max_s = tl.max(tl.where(row_ok, rs_i, -1), axis=0)

    if min_s == max_s:
        # Fast path: every valid row of the tile starts at the same key, so one
        # contiguous [BLOCK_D, BLOCK_N] load of K serves them all. This covers
        # 100% of tiles for a single request and >99% for a batch.
        k_cols64 = min_s.to(tl.int64) + cols64
        keys = tl.load(
            k_ptr + k_cols64[None, :] * sk_n + dims[:, None] * sk_d,
            mask=col_ok[None, :] & (k_cols64[None, :] < N) & d_ok[:, None],
            other=0.0,
        )
        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for h in tl.static_range(0, NUM_HEADS):
            q_h = tl.load(
                q_ptr + rows64[:, None] * sq_m + h * sq_h + dims[None, :] * sq_d,
                mask=row_ok[:, None] & d_ok[None, :],
                other=0.0,
            )
            acc += tl.maximum(tl.dot(q_h, keys, out_dtype=tl.float32), 0.0)
        valid = row_ok[:, None] & col_ok[None, :] & (cols[None, :] < rlen[:, None])
        tl.store(
            logits_ptrs,
            tl.where(valid, acc * inv_scale, -float("inf")),
            mask=out_mask,
        )
        return

    # Boundary path: the tile straddles several requests. Walk the distinct row
    # starts present in the tile and accumulate each group's rows only; rows
    # outside a group keep their accumulated value.
    out_acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    cur_s = min_s
    while cur_s < _I32_MAX:
        rows_s = row_ok & (rs_i == cur_s)
        k_cols64 = cur_s.to(tl.int64) + cols64
        keys = tl.load(
            k_ptr + k_cols64[None, :] * sk_n + dims[:, None] * sk_d,
            mask=col_ok[None, :] & (k_cols64[None, :] < N) & d_ok[:, None],
            other=0.0,
        )
        acc_s = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for h in tl.static_range(0, NUM_HEADS):
            q_h = tl.load(
                q_ptr + rows64[:, None] * sq_m + h * sq_h + dims[None, :] * sq_d,
                mask=rows_s[:, None] & d_ok[None, :],
                other=0.0,
            )
            acc_s += tl.maximum(tl.dot(q_h, keys, out_dtype=tl.float32), 0.0)
        out_acc = tl.where(rows_s[:, None], acc_s, out_acc)
        cur_s = tl.min(tl.where(row_ok & (rs_i > cur_s), rs_i, _I32_MAX), axis=0)

    valid = row_ok[:, None] & col_ok[None, :] & (cols[None, :] < rlen[:, None])
    tl.store(
        logits_ptrs,
        tl.where(valid, out_acc * inv_scale, -float("inf")),
        mask=out_mask,
    )


@triton.jit
def _qsa_mqa_decode_kernel(
    q_ptr,
    k_cache_ptr,
    page_table_ptr,
    lens_ptr,
    logits_ptr,
    TOTAL_COLS,
    TABLE_WIDTH,
    NUM_PAGES,
    sq_b,
    sq_h,
    sq_d,
    sk_page,
    sk_tok,
    sk_d,
    stride_pt_b,
    stride_pt_p,
    stride_l_b,
    inv_scale,
    NUM_HEADS: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    BLOCK_H: tl.constexpr,
    BLOCK_D: tl.constexpr,
    BLOCK_N: tl.constexpr,
    PAGE_SIZE: tl.constexpr,
    MIN_SCORED_LEN: tl.constexpr,
):
    b = tl.program_id(0)
    pid_n = tl.program_id(1)
    col_start = pid_n * BLOCK_N

    # The only per-row dynamic value is read on the device: no host sync, so a
    # CUDA graph can capture and replay this launch.
    ctx_len = tl.load(lens_ptr + b).to(tl.int64)
    if col_start >= ctx_len:
        return
    # Rows at or below min_scored_len select every block (top-k >= all blocks),
    # so their scores are never read and are left unset.
    if MIN_SCORED_LEN > 0 and ctx_len <= MIN_SCORED_LEN:
        return

    cols = col_start + tl.arange(0, BLOCK_N)
    col_ok = (cols < ctx_len) & (cols < TOTAL_COLS)
    cols64 = cols.to(tl.int64)

    logical_page = cols // PAGE_SIZE
    page_off = cols % PAGE_SIZE
    phys_page = tl.load(
        page_table_ptr
        + b * stride_pt_b
        + tl.minimum(logical_page, TABLE_WIDTH - 1) * stride_pt_p,
        mask=col_ok & (logical_page < TABLE_WIDTH),
        other=-1,
    )
    valid = col_ok & (phys_page >= 0) & (phys_page < NUM_PAGES)
    safe_page = tl.maximum(phys_page, 0).to(tl.int64)

    dims = tl.arange(0, BLOCK_D)
    d_ok = dims < HEAD_DIM
    keys = tl.load(
        k_cache_ptr
        + safe_page[None, :] * sk_page
        + page_off[None, :].to(tl.int64) * sk_tok
        + dims[:, None].to(tl.int64) * sk_d,
        mask=valid[None, :] & d_ok[:, None],
        other=0.0,
    )

    # One BF16 MFMA [BLOCK_H, HEAD_DIM] @ [HEAD_DIM, BLOCK_N]; ROCm requires 16
    # GEMM rows, the padding heads are zero and leave the sum unchanged.
    hs = tl.arange(0, BLOCK_H)
    h_ok = hs < NUM_HEADS
    q_pad = tl.load(
        q_ptr + b * sq_b + hs[:, None].to(tl.int64) * sq_h + dims[None, :] * sq_d,
        mask=h_ok[:, None] & d_ok[None, :],
        other=0.0,
    )
    scores = tl.dot(q_pad, keys, out_dtype=tl.float32)
    scores = tl.where(h_ok[:, None], tl.maximum(scores, 0.0), 0.0)
    out = tl.sum(scores, axis=0) * inv_scale

    if MIN_SCORED_LEN > 0:
        # Columns past each context may stay unset for these rows.
        tl.store(
            logits_ptr + b.to(tl.int64) * stride_l_b + cols64,
            out,
            mask=cols < TOTAL_COLS,
        )
    else:
        tl.store(
            logits_ptr + b.to(tl.int64) * stride_l_b + cols64,
            tl.where(valid, out, -float("inf")),
            mask=cols < TOTAL_COLS,
        )


def _validate_q(q: torch.Tensor) -> None:
    if q.ndim != 3 or q.shape[1] <= 0 or q.shape[2] <= 0:
        raise ValueError(f"QSA requires q [tokens, heads, head_dim], got {q.shape}")


def _validate_k(k: torch.Tensor) -> None:
    if k.ndim != 3 or k.shape[1] != 1 or k.shape[2] <= 0:
        raise ValueError(f"QSA MQA requires k [tokens, 1, head_dim], got {k.shape}")


def _as_int32_device(t: torch.Tensor, device: torch.device) -> torch.Tensor:
    if t.device == device and t.dtype == torch.int32 and t.is_contiguous():
        return t
    return t.to(device=device, dtype=torch.int32).contiguous()


def triton_qsa_mqa_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    score_scale: Optional[float] = None,
) -> torch.Tensor:
    """Packed prefill MQA: ``logits[m, n] = sum_h relu(q[m, h] . k[n, 0]) *
    inv_scale`` for ``row_starts[m] <= n < row_ends[m]`` and ``-inf`` outside."""

    _validate_q(q)
    _validate_k(k)
    if q.shape[-1] != k.shape[-1]:
        raise ValueError("QSA query and key head dimensions must match")
    m, n = q.shape[0], k.shape[0]
    logits = torch.empty((m, n), dtype=torch.float32, device=q.device)
    if not m or not n:
        logits.fill_(-float("inf"))
        return logits

    heads, head_dim = q.shape[1:]
    q = q.contiguous()
    k = k[:, 0].contiguous()
    starts = _as_int32_device(row_starts, q.device)
    ends = _as_int32_device(row_ends, q.device)

    block_m = _PREFILL_BLOCK_M
    block_n = _PREFILL_BLOCK_N
    _qsa_mqa_prefill_kernel[(triton.cdiv(m, block_m), triton.cdiv(n, block_n))](
        q,
        k,
        logits,
        starts,
        ends,
        m,
        n,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k.stride(0),
        k.stride(1),
        logits.stride(0),
        1.0 / (score_scale or math.sqrt(head_dim)),
        NUM_HEADS=heads,
        HEAD_DIM=head_dim,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_D=triton.next_power_of_2(head_dim),
        num_warps=_PREFILL_NUM_WARPS,
        num_stages=_PREFILL_NUM_STAGES,
    )
    return logits


def triton_qsa_mqa_prefill_relative(
    q: torch.Tensor,
    k: torch.Tensor,
    row_starts: torch.Tensor,
    row_ends: torch.Tensor,
    width: int,
    score_scale: Optional[float] = None,
) -> torch.Tensor:
    """Packed prefill into request-relative columns: ``out[r, j]`` is row r's
    score for key ``row_starts[r] + j`` for ``j < row_ends[r] - row_starts[r]``
    and ``-inf`` beyond."""

    _validate_q(q)
    _validate_k(k)
    if q.shape[-1] != k.shape[-1]:
        raise ValueError("QSA query and key head dimensions must match")
    m, n = q.shape[0], k.shape[0]
    width = max(int(width), 1)
    out = torch.empty((m, width), dtype=torch.float32, device=q.device)
    if not m or not n:
        out.fill_(-float("inf"))
        return out

    heads, head_dim = q.shape[1:]
    q = q.contiguous()
    k = k[:, 0].contiguous()
    starts = _as_int32_device(row_starts, q.device)
    ends = _as_int32_device(row_ends, q.device)

    block_m = _PREFILL_BLOCK_M
    block_n = _PREFILL_BLOCK_N
    _qsa_mqa_prefill_relative_kernel[
        (triton.cdiv(m, block_m), triton.cdiv(width, block_n))
    ](
        q,
        k,
        out,
        starts,
        ends,
        m,
        n,
        width,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k.stride(0),
        k.stride(1),
        out.stride(0),
        1.0 / (score_scale or math.sqrt(head_dim)),
        NUM_HEADS=heads,
        HEAD_DIM=head_dim,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        BLOCK_D=triton.next_power_of_2(head_dim),
        num_warps=_PREFILL_NUM_WARPS,
        num_stages=_PREFILL_NUM_STAGES,
    )
    return out


def triton_qsa_mqa_decode(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    context_lens: torch.Tensor,
    max_model_len: int,
    score_scale: Optional[float] = None,
    *,
    min_scored_len: int = 0,
) -> torch.Tensor:
    """Paged decode MQA with the same contract as ``torch_qsa_mqa_decode``.

    Every shape comes from tensors and host ints and the per-row context length
    is only read on the device, so the launch is CUDA-graph safe. With
    ``min_scored_len`` > 0, rows at or below that length are not scored and the
    columns past each row's context are left unset (``torch.empty``): only for
    a top-k that selects every block of a row that fits k and reads nothing
    past the row's length."""

    _validate_q(q)
    if k_cache.ndim != 4 or k_cache.shape[2] != 1:
        raise ValueError(
            "QSA decode cache must be [pages, page_size, 1, head_dim], "
            f"got {tuple(k_cache.shape)}"
        )
    if k_cache.shape[-1] != q.shape[-1]:
        raise ValueError("QSA query and key head dimensions must match")
    if page_table.ndim != 2 or page_table.shape[0] != q.shape[0]:
        raise ValueError("QSA decode page table must have one row per query")
    if context_lens.numel() != q.shape[0]:
        raise ValueError("QSA decode context lengths must have one entry per query")

    batch, heads, head_dim = q.shape
    page_size = int(k_cache.shape[1])
    num_pages = int(k_cache.shape[0])
    table_width = int(page_table.shape[1])
    total_cols = min(table_width * page_size, int(max_model_len))
    min_scored_len = int(min_scored_len)

    if min_scored_len > 0:
        logits = torch.empty(
            (batch, max_model_len), dtype=torch.float32, device=q.device
        )
    else:
        logits = torch.full(
            (batch, max_model_len), -float("inf"), dtype=torch.float32, device=q.device
        )
    if not batch or total_cols <= 0:
        return logits

    q = q.contiguous()
    k_cache = k_cache.contiguous()
    pt = _as_int32_device(page_table, q.device)
    lens = _as_int32_device(context_lens, q.device)

    block_n = _DECODE_BLOCK_N
    block_h = max(16, triton.next_power_of_2(heads))
    _qsa_mqa_decode_kernel[(batch, triton.cdiv(total_cols, block_n))](
        q,
        k_cache,
        pt,
        lens,
        logits,
        total_cols,
        table_width,
        num_pages,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(3),
        pt.stride(0),
        pt.stride(1),
        logits.stride(0),
        1.0 / (score_scale or math.sqrt(head_dim)),
        NUM_HEADS=heads,
        HEAD_DIM=head_dim,
        BLOCK_H=block_h,
        BLOCK_D=triton.next_power_of_2(head_dim),
        BLOCK_N=block_n,
        PAGE_SIZE=page_size,
        MIN_SCORED_LEN=min_scored_len,
        num_warps=_DECODE_NUM_WARPS,
        num_stages=_DECODE_NUM_STAGES,
    )
    return logits


__all__ = [
    "triton_qsa_mqa_decode",
    "triton_qsa_mqa_prefill",
    "triton_qsa_mqa_prefill_relative",
]

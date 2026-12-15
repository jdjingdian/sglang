"""A DFLASH draft block's KV ring locs in one launch, bitwise equal to
``DFlashDraftKVRing.locs(req_pool_indices.repeat_interleave(block_size), positions)``."""

import torch
import triton
import triton.language as tl


@triton.jit
def _dflash_ring_block_locs_kernel(
    req_pool_indices_ptr,
    positions_ptr,
    out_ptr,
    num_tokens,
    req_pool_indices_stride,
    positions_stride,
    block_size,
    rows_per_req,
    dcp_size,
    BLOCK: tl.constexpr,
):
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    mask = offs < num_tokens
    req = tl.load(
        req_pool_indices_ptr + (offs // block_size) * req_pool_indices_stride,
        mask=mask,
        other=0,
    ).to(tl.int64)
    pos = tl.load(positions_ptr + offs * positions_stride, mask=mask, other=0).to(
        tl.int64
    )
    # Floor division and remainder as torch computes them (the divisors are positive).
    q = pos // dcp_size
    r = pos - q * dcp_size
    q = tl.where(r < 0, q - 1, q)
    r = tl.where(r < 0, r + dcp_size, r)
    row = q % rows_per_req
    row = tl.where(row < 0, row + rows_per_req, row)
    local = 1 + req * rows_per_req + row
    tl.store(out_ptr + offs, local * dcp_size + r, mask=mask)


def dflash_ring_block_locs(
    req_pool_indices: torch.Tensor,
    positions: torch.Tensor,
    *,
    block_size: int,
    rows_per_req: int,
    dcp_size: int,
) -> torch.Tensor:
    """Ring locs (int64 [num_tokens]) of ``positions``, ``block_size`` per request of
    ``req_pool_indices`` in order."""
    if req_pool_indices.dim() != 1 or positions.dim() != 1:
        raise ValueError(
            "DFLASH ring block locs take 1-D req_pool_indices and positions."
        )
    num_tokens = int(positions.numel())
    if int(req_pool_indices.numel()) * int(block_size) != num_tokens:
        raise ValueError(
            f"DFLASH ring block locs: {req_pool_indices.numel()} requests x block "
            f"{block_size} != {num_tokens} positions."
        )
    out = torch.empty(num_tokens, dtype=torch.int64, device=positions.device)
    if num_tokens == 0:
        return out
    block = min(1024, triton.next_power_of_2(num_tokens))
    _dflash_ring_block_locs_kernel[(triton.cdiv(num_tokens, block),)](
        req_pool_indices,
        positions,
        out,
        num_tokens,
        req_pool_indices.stride(0),
        positions.stride(0),
        int(block_size),
        int(rows_per_req),
        int(dcp_size),
        BLOCK=block,
        num_warps=1 if block <= 128 else 4,
    )
    return out


@triton.jit
def _dflash_ring_window_indices_kernel(
    req_pool_indices_ptr,
    rel_starts_ptr,
    kv_indptr_ptr,
    out_ptr,
    sink_rows,
    rows_per_req,
    max_window,
    BLOCK: tl.constexpr,
):
    # One program per (request, block of window offsets): static grid, so the
    # kernel is CUDA-graph capturable without any host-side sync.
    b = tl.program_id(0)
    start = tl.load(kv_indptr_ptr + b).to(tl.int64)
    end = tl.load(kv_indptr_ptr + b + 1).to(tl.int64)
    length = end - start
    offs = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    valid = (offs < length) & (offs < max_window)
    req = tl.load(req_pool_indices_ptr + b).to(tl.int64)
    rel_start = tl.load(rel_starts_ptr + b).to(tl.int64)
    pos = rel_start + offs
    # pos is non-negative (rel_lens >= 0); torch.remainder of a non-negative
    # int64 by a positive divisor equals the Euclidean remainder.
    row = pos % rows_per_req
    loc = sink_rows + req * rows_per_req + row
    tl.store(out_ptr + start + offs, loc, mask=valid)


def dflash_ring_window_indices(
    req_pool_indices: torch.Tensor,
    rel_starts: torch.Tensor,
    kv_indptr: torch.Tensor,
    out: torch.Tensor,
    *,
    sink_rows: int,
    rows_per_req: int,
    max_window: int,
) -> None:
    """Fill ``out`` with the paged draft KV-ring row of every key a request's
    window reads: for request ``b`` and window offset ``offs`` in
    ``[0, kv_indptr[b + 1] - kv_indptr[b])``,

        pos = rel_starts[b] + offs
        out[kv_indptr[b] + offs] = sink_rows + req * rows_per_req + pos % rows_per_req

    Static grid ``(bs, cdiv(max_window, BLOCK))``: no host sync, CUDA-graph
    capturable. ``kv_indptr`` is int32/int64 on device; ``req_pool_indices``
    and ``rel_starts`` are 1-D per request.
    """
    bs = int(req_pool_indices.numel())
    if bs == 0 or int(max_window) <= 0:
        return
    block = 256
    grid = (bs, triton.cdiv(int(max_window), block))
    _dflash_ring_window_indices_kernel[grid](
        req_pool_indices,
        rel_starts,
        kv_indptr,
        out,
        int(sink_rows),
        int(rows_per_req),
        int(max_window),
        BLOCK=block,
        num_warps=4,
    )

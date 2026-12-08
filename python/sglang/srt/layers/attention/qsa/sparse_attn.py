"""Validated sparse GQA operators migrated from the QSA reference branch."""

from typing import Optional

import torch
import triton
import triton.language as tl

from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled

_H20_CONFIGS = [
    (32, (32, 8, 2)),
    (64, (64, 8, 2)),
    (1024, (32, 4, 2)),
    (float("inf"), (16, 1, 2)),
]
_L20_CONFIGS = [
    (32, (32, 8, 2)),
    (64, (64, 8, 2)),
    (128, (64, 4, 2)),
    (512, (32, 4, 2)),
    (float("inf"), (16, 1, 2)),
]


_HIP_CONFIGS = [
    (32, (32, 4, 1)),
    (128, (64, 4, 1)),
    (float("inf"), (64, 2, 1)),
]


def _get_best_config(total_q: int):
    if is_batch_invariant_mode_enabled():
        return (32, 4, 2)
    if torch.version.hip is not None:
        return next(cfg for limit, cfg in _HIP_CONFIGS if total_q <= limit)
    table = _H20_CONFIGS if "H20" in torch.cuda.get_device_name(0) else _L20_CONFIGS
    return next(cfg for limit, cfg in table if total_q <= limit)


@triton.jit
def _sparse_gqa_prefill(
    q,
    k,
    v,
    out,
    indices,
    cu_seqlens,
    scale,
    topk,
    sq_m: tl.constexpr,
    sq_h: tl.constexpr,
    sq_d: tl.constexpr,
    sk_n: tl.constexpr,
    sk_h: tl.constexpr,
    sk_d: tl.constexpr,
    sv_n: tl.constexpr,
    sv_h: tl.constexpr,
    sv_d: tl.constexpr,
    so_m: tl.constexpr,
    so_h: tl.constexpr,
    so_d: tl.constexpr,
    si_m: tl.constexpr,
    si_g: tl.constexpr,
    si_n: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    batch_group = tl.program_id(1)
    group = batch_group % NUM_KV_HEADS
    batch = batch_group // NUM_KV_HEADS
    seq_start = tl.load(cu_seqlens + batch).to(tl.int64)
    seq_end = tl.load(cu_seqlens + batch + 1).to(tl.int64)
    query_relative = tl.program_id(0).to(tl.int64)
    query = seq_start + query_relative
    if query >= seq_end:
        return

    row_topk = tl.minimum(topk, query_relative + 1)
    row_limit = tl.minimum(topk, ((row_topk + BLOCK_N - 1) // BLOCK_N) * BLOCK_N)
    offs_h = tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    head_start = group * GROUP_SIZE
    q_values = tl.load(
        q
        + query * sq_m
        + (head_start + offs_h[:, None]) * sq_h
        + offs_d[None, :] * sq_d,
        mask=(offs_h < GROUP_SIZE)[:, None],
        other=0.0,
    )
    q_values = (q_values * scale * 1.4426950408).to(q_values.dtype)
    k_base = k + seq_start * sk_n + group * sk_h
    v_base = v + seq_start * sv_n + group * sv_h
    idx_row = indices + query * si_m + group * si_g
    max_value = tl.full([BLOCK_M], -float("inf"), tl.float32)
    normalizer = tl.zeros([BLOCK_M], tl.float32)
    accumulator = tl.zeros([BLOCK_M, HEAD_DIM], tl.float32)
    offs_n = tl.arange(0, BLOCK_N)
    for start in range(0, row_limit, BLOCK_N):
        current = start + offs_n
        token = tl.load(idx_row + current * si_n, mask=current < topk, other=-1)
        valid = token >= 0
        keys = tl.load(
            k_base + token[None, :] * sk_n + offs_d[:, None] * sk_d,
            mask=valid[None, :],
            other=0.0,
        )
        values = tl.load(
            v_base + token[:, None] * sv_n + offs_d[None, :] * sv_d,
            mask=valid[:, None],
            other=0.0,
        )
        scores = tl.where(valid[None, :], tl.dot(q_values, keys), -float("inf"))
        next_max = tl.maximum(max_value, tl.max(scores, 1))
        alpha = tl.math.exp2(max_value - next_max)
        probabilities = tl.math.exp2(scores - next_max[:, None])
        accumulator = tl.dot(
            probabilities.to(values.dtype), values, accumulator * alpha[:, None]
        )
        normalizer = normalizer * alpha + tl.sum(probabilities, 1)
        max_value = next_max
    output = accumulator / normalizer[:, None]
    tl.store(
        out
        + query * so_m
        + (head_start + offs_h[:, None]) * so_h
        + offs_d[None, :] * so_d,
        output,
        mask=(offs_h < GROUP_SIZE)[:, None],
    )


def sparse_gqa_fwd_interface_triton(q, k, v, max_seqlen_k, indices, cu_seqlens, scale):
    total_q, num_q_heads, head_dim = q.shape
    num_kv_heads = k.shape[1]
    group_size = num_q_heads // num_kv_heads
    block_m = max(16, triton.next_power_of_2(group_size))
    block_n, warps, stages = _get_best_config(total_q)
    out = torch.empty_like(q)
    _sparse_gqa_prefill[(max_seqlen_k, (cu_seqlens.shape[0] - 1) * num_kv_heads)](
        q,
        k,
        v,
        out,
        indices,
        cu_seqlens,
        scale,
        indices.shape[-1],
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        indices.stride(0),
        indices.stride(1) if indices.ndim == 3 else 0,
        indices.stride(2) if indices.ndim == 3 else indices.stride(1),
        NUM_KV_HEADS=num_kv_heads,
        GROUP_SIZE=group_size,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        HEAD_DIM=head_dim,
        num_warps=warps,
        num_stages=stages,
    )
    return out


@triton.jit
def _sparse_gqa_chunk_prefill(
    q,
    k,
    v,
    out,
    indices,
    cu_q,
    cu_k,
    kv_lens,
    scale,
    topk,
    sq_m: tl.constexpr,
    sq_h: tl.constexpr,
    sq_d: tl.constexpr,
    sk_n: tl.constexpr,
    sk_h: tl.constexpr,
    sk_d: tl.constexpr,
    sv_n: tl.constexpr,
    sv_h: tl.constexpr,
    sv_d: tl.constexpr,
    so_m: tl.constexpr,
    so_h: tl.constexpr,
    so_d: tl.constexpr,
    si_m: tl.constexpr,
    si_g: tl.constexpr,
    si_n: tl.constexpr,
    NUM_KV_HEADS: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    SLOT_INDICES: tl.constexpr,
):
    """One query row x one KV head group over its ``topk`` selected tokens.

    ``indices`` hold positions relative to row ``cu_k[batch]`` of ``k``/``v``
    (a packed context), or, with ``SLOT_INDICES``, rows of ``k``/``v`` itself
    (KV-pool slots; ``cu_k`` is unused)."""
    query_relative = tl.program_id(0).to(tl.int64)
    batch_group = tl.program_id(1)
    group = batch_group % NUM_KV_HEADS
    batch = batch_group // NUM_KV_HEADS
    q_start = tl.load(cu_q + batch)
    q_end = tl.load(cu_q + batch + 1)
    query = (q_start + query_relative).to(tl.int64)
    if query >= q_end:
        return
    if SLOT_INDICES:
        k_start = 0
    else:
        k_start = tl.load(cu_k + batch).to(tl.int64)
    kv_len = tl.load(kv_lens + batch).to(tl.int64)
    visible = query_relative + kv_len - (q_end - q_start) + 1
    row_topk = tl.minimum(topk, visible)
    row_limit = tl.minimum(topk, ((row_topk + BLOCK_N - 1) // BLOCK_N) * BLOCK_N)
    offs_h = tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    q_values = tl.load(
        q
        + query * sq_m
        + (group * GROUP_SIZE + offs_h[:, None]) * sq_h
        + offs_d[None, :] * sq_d,
        mask=(offs_h < GROUP_SIZE)[:, None],
        other=0.0,
    )
    q_values = (q_values * scale * 1.4426950408).to(q_values.dtype)
    k_base = k + k_start * sk_n + group * sk_h
    v_base = v + k_start * sv_n + group * sv_h
    idx_row = indices + query * si_m + group * si_g
    max_value = tl.full([BLOCK_M], -float("inf"), tl.float32)
    normalizer = tl.zeros([BLOCK_M], tl.float32)
    accumulator = tl.zeros([BLOCK_M, HEAD_DIM], tl.float32)
    offs_n = tl.arange(0, BLOCK_N)
    for start in range(0, row_limit, BLOCK_N):
        current = start + offs_n
        token = tl.load(idx_row + current * si_n, mask=current < topk, other=-1)
        valid = token >= 0
        if SLOT_INDICES:
            # 64-bit: slot * sk_n overflows int32 on a pool of a few M tokens.
            token = token.to(tl.int64)
        keys = tl.load(
            k_base + token[None, :] * sk_n + offs_d[:, None] * sk_d,
            mask=valid[None, :],
            other=0.0,
        )
        values = tl.load(
            v_base + token[:, None] * sv_n + offs_d[None, :] * sv_d,
            mask=valid[:, None],
            other=0.0,
        )
        # Direct callers and the KV pool can be FP8; packing uses Q's dtype.
        # QSA stores unscaled K/V, so a plain cast supports both callers.
        keys = keys.to(q_values.dtype)
        values = values.to(q_values.dtype)
        scores = tl.where(valid[None, :], tl.dot(q_values, keys), -float("inf"))
        next_max = tl.maximum(max_value, tl.max(scores, 1))
        alpha = tl.math.exp2(max_value - next_max)
        probabilities = tl.math.exp2(scores - next_max[:, None])
        accumulator = tl.dot(
            probabilities.to(values.dtype), values, accumulator * alpha[:, None]
        )
        normalizer = normalizer * alpha + tl.sum(probabilities, 1)
        max_value = next_max
    output = accumulator / normalizer[:, None]
    tl.store(
        out
        + query * so_m
        + (group * GROUP_SIZE + offs_h[:, None]) * so_h
        + offs_d[None, :] * so_d,
        output,
        mask=(offs_h < GROUP_SIZE)[:, None],
    )


# SR0 varies per batch for the KV-shard scratch slot table; do not recompile on it.
@triton.jit(do_not_specialize=["TOTAL_K", "BS", "SR0"])
def _pack_qsa_prefill_kv(
    k,
    v,
    packed_k,
    packed_v,
    req_to_token,
    req_indices,
    cu_k,
    SK0: tl.constexpr,
    SK1: tl.constexpr,
    SK2: tl.constexpr,
    SV0: tl.constexpr,
    SV1: tl.constexpr,
    SV2: tl.constexpr,
    SR0,
    SR1: tl.constexpr,
    HEADS: tl.constexpr,
    DIM: tl.constexpr,
    BLOCK: tl.constexpr,
    TOTAL_K,
    BS,
    COMPACT: tl.constexpr,
):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    token = offsets // (HEADS * DIM)
    if COMPACT:
        valid = token < TOTAL_K
        lo = tl.full((BLOCK,), 0, tl.int32)
        hi = lo + BS
        steps = BS
        while steps > 0:
            mid = (lo + hi + 1) // 2
            start = tl.load(cu_k + mid).to(tl.int64)
            after = token >= start
            lo = tl.where(after, mid, lo)
            hi = tl.where(after, hi, mid - 1)
            steps = steps // 2
        start = tl.load(cu_k + lo, valid, 0).to(tl.int64)
        req = tl.load(req_indices + lo, valid, 0).to(tl.int64)
        token = token - start
        dst = offsets
    else:
        batch = tl.program_id(1)
        start = tl.load(cu_k + batch).to(tl.int64)
        end = tl.load(cu_k + batch + 1).to(tl.int64)
        valid = token < end - start
        req = tl.load(req_indices + batch).to(tl.int64)
        dst = start * HEADS * DIM + offsets
    head = offsets // DIM % HEADS
    dim = offsets % DIM
    slot = tl.load(req_to_token + req * SR0 + token * SR1, valid, 0).to(tl.int64)
    keys = tl.load(k + slot * SK0 + head * SK1 + dim * SK2, valid, 0.0)
    values = tl.load(v + slot * SV0 + head * SV1 + dim * SV2, valid, 0.0)
    tl.store(packed_k + dst, keys, valid)
    tl.store(packed_v + dst, values, valid)


def pack_qsa_prefill_kv(
    *, k, v, req_to_token, req_indices, cu_k, total_k, max_k, output_dtype=None
):
    heads, dim = k.shape[1:]
    packed_k = torch.empty(
        (total_k, heads, dim), dtype=output_dtype or k.dtype, device=k.device
    )
    packed_v = torch.empty(
        (total_k, heads, dim), dtype=output_dtype or v.dtype, device=v.device
    )
    batch_size = req_indices.numel()
    blocks_per_request = triton.cdiv(max_k * heads * dim, 1024)
    compact = (
        max_k * batch_size > 2 * total_k and blocks_per_request * batch_size >= 4096
    )
    grid = (
        (triton.cdiv(total_k * heads * dim, 1024),)
        if compact
        else (blocks_per_request, batch_size)
    )
    _pack_qsa_prefill_kv[grid](
        k,
        v,
        packed_k,
        packed_v,
        req_to_token,
        req_indices,
        cu_k,
        *k.stride(),
        *v.stride(),
        *req_to_token.stride(),
        HEADS=heads,
        DIM=dim,
        BLOCK=1024,
        TOTAL_K=total_k,
        BS=batch_size,
        COMPACT=compact,
    )
    return packed_k, packed_v


def sparse_gqa_fwd_interface_triton_ck(
    q, k, v, indices, cu_q, cu_k, kv_lens, scale, max_q: Optional[int] = None
):
    k, v = k.contiguous(), v.contiguous()
    total_q, num_q_heads, head_dim = q.shape
    num_kv_heads = k.shape[1]
    group_size = num_q_heads // num_kv_heads
    if max_q is None:
        # Host sync; callers that know the longest entry pass it instead.
        max_q = int((cu_q[1:] - cu_q[:-1]).max().item())
    block_m = max(16, triton.next_power_of_2(group_size))
    block_n, warps, stages = _get_best_config(total_q)
    out = torch.empty_like(q)
    _sparse_gqa_chunk_prefill[(max_q, (cu_q.shape[0] - 1) * num_kv_heads)](
        q,
        k,
        v,
        out,
        indices,
        cu_q,
        cu_k,
        kv_lens,
        scale,
        indices.shape[-1],
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        indices.stride(0),
        indices.stride(1) if indices.ndim == 3 else 0,
        indices.stride(2) if indices.ndim == 3 else indices.stride(1),
        NUM_KV_HEADS=num_kv_heads,
        GROUP_SIZE=group_size,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        HEAD_DIM=head_dim,
        SLOT_INDICES=False,
        num_warps=warps,
        num_stages=stages,
    )
    return out


def sparse_gqa_packed_decode_triton(q, k, v, indices, cu_q, cu_k, kv_lens, scale):
    """Run one packed sparse-attention row per request without a host sync.

    Reuses the chunk-prefill kernel at a fixed query length of one, so graph
    capture never hits the ``.item()`` that the general interface needs to
    derive ``max_q``.
    """

    k, v = k.contiguous(), v.contiguous()
    total_q, num_q_heads, head_dim = q.shape
    num_kv_heads = k.shape[1]
    group_size = num_q_heads // num_kv_heads
    block_m = max(16, triton.next_power_of_2(group_size))
    block_n, warps, stages = _get_best_config(total_q)
    out = torch.empty_like(q)
    _sparse_gqa_chunk_prefill[(1, (cu_q.shape[0] - 1) * num_kv_heads)](
        q,
        k,
        v,
        out,
        indices,
        cu_q,
        cu_k,
        kv_lens,
        scale,
        indices.shape[-1],
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k.stride(0),
        k.stride(1),
        k.stride(2),
        v.stride(0),
        v.stride(1),
        v.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        indices.stride(0),
        indices.stride(1) if indices.ndim == 3 else 0,
        indices.stride(2) if indices.ndim == 3 else indices.stride(1),
        NUM_KV_HEADS=num_kv_heads,
        GROUP_SIZE=group_size,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        HEAD_DIM=head_dim,
        SLOT_INDICES=False,
        num_warps=warps,
        num_stages=stages,
    )
    return out


@triton.jit
def _sparse_gqa_decode_split(
    q,
    k,
    v,
    req_to_token,
    row_req,
    indices,
    seq_lens,
    part_out,
    part_lse,
    scale,
    topk,
    sq_m,
    sq_h,
    sk_n,
    sk_h,
    sv_n,
    sv_h,
    sr_m,
    si_m,
    sp_m,
    sp_h,
    sp_s,
    sl_m,
    sl_h,
    GROUP_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    SPLIT_LEN: tl.constexpr,
):
    """One query row x one KV head group over one split of its selected tokens."""
    row = tl.program_id(0).to(tl.int64)
    group = tl.program_id(1)
    split = tl.program_id(2)
    seq_len = tl.load(seq_lens + row)
    req = tl.load(row_req + row).to(tl.int64)
    offs_h = tl.arange(0, BLOCK_M)
    offs_d = tl.arange(0, HEAD_DIM)
    head_mask = offs_h < GROUP_SIZE
    heads = group * GROUP_SIZE + offs_h
    q_values = tl.load(
        q + row * sq_m + heads[:, None] * sq_h + offs_d[None, :],
        mask=head_mask[:, None],
        other=0.0,
    )
    q_values = (q_values * scale * 1.4426950408).to(q_values.dtype)
    k_base = k + group * sk_h
    v_base = v + group * sv_h
    idx_row = indices + row * si_m
    slot_row = req_to_token + req * sr_m
    max_value = tl.full([BLOCK_M], -float("inf"), tl.float32)
    normalizer = tl.zeros([BLOCK_M], tl.float32)
    accumulator = tl.zeros([BLOCK_M, HEAD_DIM], tl.float32)
    offs_n = tl.arange(0, BLOCK_N)
    split_start = split * SPLIT_LEN
    for start in range(0, SPLIT_LEN, BLOCK_N):
        cols = split_start + start + offs_n
        in_cols = cols < topk
        position = tl.load(idx_row + cols, mask=in_cols, other=-1)
        valid = in_cols & (position >= 0) & (position < seq_len)
        safe_pos = tl.where(valid, position, 0).to(tl.int64)
        slot = tl.load(slot_row + safe_pos, mask=valid, other=0).to(tl.int64)
        keys = tl.load(
            k_base + slot[None, :] * sk_n + offs_d[:, None],
            mask=valid[None, :],
            other=0.0,
        ).to(q_values.dtype)
        values = tl.load(
            v_base + slot[:, None] * sv_n + offs_d[None, :],
            mask=valid[:, None],
            other=0.0,
        ).to(q_values.dtype)
        scores = tl.where(valid[None, :], tl.dot(q_values, keys), -float("inf"))
        next_max = tl.maximum(max_value, tl.max(scores, 1))
        safe_max = tl.where(next_max == -float("inf"), 0.0, next_max)
        alpha = tl.math.exp2(max_value - safe_max)
        probabilities = tl.math.exp2(scores - safe_max[:, None])
        accumulator = tl.dot(
            probabilities.to(values.dtype), values, accumulator * alpha[:, None]
        )
        normalizer = normalizer * alpha + tl.sum(probabilities, 1)
        max_value = next_max
    has_tokens = normalizer > 0
    denom = tl.where(has_tokens, normalizer, 1.0)
    lse = tl.where(has_tokens, max_value + tl.math.log2(denom), -float("inf"))
    tl.store(
        part_out + row * sp_m + heads[:, None] * sp_h + split * sp_s + offs_d[None, :],
        accumulator / denom[:, None],
        mask=head_mask[:, None],
    )
    tl.store(part_lse + row * sl_m + heads * sl_h + split, lse, mask=head_mask)


@triton.jit
def _sparse_gqa_decode_combine(
    part_out,
    part_lse,
    out,
    sp_m,
    sp_h,
    sp_s,
    sl_m,
    sl_h,
    so_m,
    so_h,
    NUM_SPLITS: tl.constexpr,
    BLOCK_S: tl.constexpr,
    HEAD_DIM: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    head = tl.program_id(1)
    offs_s = tl.arange(0, BLOCK_S)
    offs_d = tl.arange(0, HEAD_DIM)
    split_mask = offs_s < NUM_SPLITS
    lse = tl.load(
        part_lse + row * sl_m + head * sl_h + offs_s,
        mask=split_mask,
        other=-float("inf"),
    )
    top = tl.max(lse, 0)
    safe_top = tl.where(top == -float("inf"), 0.0, top)
    weights = tl.where(split_mask, tl.math.exp2(lse - safe_top), 0.0)
    total = tl.sum(weights, 0)
    partial = tl.load(
        part_out + row * sp_m + head * sp_h + offs_s[:, None] * sp_s + offs_d[None, :],
        mask=split_mask[:, None],
        other=0.0,
    )
    result = tl.sum(partial * weights[:, None], 0) / tl.where(total > 0, total, 1.0)
    tl.store(out + row * so_m + head * so_h + offs_d, result.to(out.dtype.element_ty))


_DECODE_SPLIT_TARGET_PROGRAMS = 512


def sparse_gqa_decode_splitk_triton(
    q,
    k_cache,
    v_cache,
    req_to_token,
    row_req_pool_indices,
    indices,
    seq_lens,
    scale,
    num_splits: Optional[int] = None,
    block_n: int = 32,
    num_warps: int = 4,
):
    """In-place Split-K sparse GQA decode/verify over KV-pool slots (CUDA Graph safe)."""
    rows, num_q_heads, head_dim = q.shape
    num_kv_heads = k_cache.shape[1]
    group_size = num_q_heads // num_kv_heads
    topk = indices.shape[-1]
    out = torch.empty_like(q)
    if rows == 0:
        return out
    assert indices.ndim == 2 and indices.stride(-1) == 1
    assert req_to_token.stride(-1) == 1
    assert q.stride(-1) == 1 and k_cache.stride(-1) == 1 and v_cache.stride(-1) == 1
    num_tiles = triton.cdiv(topk, block_n)
    if num_splits is None:
        num_splits = triton.cdiv(_DECODE_SPLIT_TARGET_PROGRAMS, rows * num_kv_heads)
    num_splits = max(1, min(num_splits, num_tiles))
    tiles_per_split = triton.cdiv(num_tiles, num_splits)
    num_splits = triton.cdiv(num_tiles, tiles_per_split)
    part_out = torch.empty(
        (rows, num_q_heads, num_splits, head_dim),
        dtype=torch.float32,
        device=q.device,
    )
    part_lse = torch.empty(
        (rows, num_q_heads, num_splits), dtype=torch.float32, device=q.device
    )
    _sparse_gqa_decode_split[(rows, num_kv_heads, num_splits)](
        q,
        k_cache,
        v_cache,
        req_to_token,
        row_req_pool_indices,
        indices,
        seq_lens,
        part_out,
        part_lse,
        scale,
        topk,
        q.stride(0),
        q.stride(1),
        k_cache.stride(0),
        k_cache.stride(1),
        v_cache.stride(0),
        v_cache.stride(1),
        req_to_token.stride(0),
        indices.stride(0),
        part_out.stride(0),
        part_out.stride(1),
        part_out.stride(2),
        part_lse.stride(0),
        part_lse.stride(1),
        GROUP_SIZE=group_size,
        BLOCK_M=max(16, triton.next_power_of_2(group_size)),
        BLOCK_N=block_n,
        HEAD_DIM=head_dim,
        SPLIT_LEN=tiles_per_split * block_n,
        num_warps=num_warps,
        num_stages=1,
    )
    _sparse_gqa_decode_combine[(rows, num_q_heads)](
        part_out,
        part_lse,
        out,
        part_out.stride(0),
        part_out.stride(1),
        part_out.stride(2),
        part_lse.stride(0),
        part_lse.stride(1),
        out.stride(0),
        out.stride(1),
        NUM_SPLITS=num_splits,
        BLOCK_S=triton.next_power_of_2(num_splits),
        HEAD_DIM=head_dim,
        num_warps=4,
    )
    return out


@triton.jit
def _build_qsa_union_kernel(
    blocks_ptr,
    req_to_token,
    req_idx_ptr,
    u4_ptr,
    mt_ptr,
    cnt_ptr,
    kv_len,
    sr_m,
    CAP: tl.constexpr,
    NB: tl.constexpr,
    R: tl.constexpr,
    Q: tl.constexpr,
):
    """Single-launch sort+dedupe of R*NB compressed block IDs into pre-resolved KV-pool slots + membership."""
    tile = tl.program_id(0).to(tl.int64)
    offs = tl.arange(0, CAP)
    vals = tl.load(blocks_ptr + tile * CAP + offs)
    skey = tl.sort((vals + 1) * CAP + offs)
    val = skey // CAP - 1
    src = skey - (val + 1) * CAP

    prev = tl.gather(val, tl.maximum(offs - 1, 0), 0)
    prev = tl.where(offs == 0, -1, prev)
    valid = (val >= 0) & (val != prev)
    pos = tl.cumsum(valid.to(tl.int32), axis=0) - 1
    total = tl.sum(valid.to(tl.int32), axis=0)

    req = tl.load(req_idx_ptr).to(tl.int64)
    slot_row = req_to_token + req * sr_m
    q = tl.arange(0, Q)
    tok = val[:, None] * Q + q[None, :]
    tok_valid = valid[:, None] & (tok >= 0) & (tok < kv_len)
    safe_tok = tl.where(tok_valid, tok, 0).to(tl.int64)
    phys_slot = tl.load(slot_row + safe_tok, mask=tok_valid, other=-1)

    base = tile * (Q * CAP)
    tl.store(cnt_ptr + tile, total * Q)
    tl.store(
        u4_ptr + base + pos[:, None] * Q + q[None, :],
        phys_slot,
        mask=tl.broadcast_to(valid[:, None], (CAP, Q)),
    )
    row = src // NB
    one = tl.full((CAP, Q), 1, tl.int8)
    tl.store(
        mt_ptr
        + tile * (R * Q * CAP)
        + row[:, None] * (Q * CAP)
        + pos[:, None] * Q
        + q[None, :],
        one,
        mask=tl.broadcast_to((val >= 0)[:, None], (CAP, Q)),
    )


@triton.jit
def _sparse_gqa_union_paged_prefill_kernel(
    q_ptr,
    k_ptr,
    v_ptr,
    req_to_token,
    req_idx_ptr,
    idx_ptr,
    u4_ptr,
    cnt_ptr,
    mt_ptr,
    o_ptr,
    scale,
    kv_len,
    sq_row,
    sq_head,
    so_row,
    so_head,
    sk_n,
    sk_h,
    sv_n,
    sv_h,
    sr_m,
    sidx_row,
    su_tile,
    sm_tile,
    sm_row,
    num_rows,
    TOPK_TOKENS: tl.constexpr,
    TAIL: tl.constexpr,
    R: tl.constexpr,
    BN: tl.constexpr,
    G: tl.constexpr,
    MR: tl.constexpr,
    DIM: tl.constexpr,
):
    tile = tl.program_id(0).to(tl.int64)
    kvh = tl.program_id(1)
    m_off = tl.arange(0, MR)
    d_off = tl.arange(0, DIM)
    r_idx = m_off // G
    h_idx = kvh * G + (m_off % G)
    rows = tile * R + r_idx
    row_ok = rows < num_rows

    qq = tl.load(
        q_ptr + rows[:, None] * sq_row + h_idx[:, None] * sq_head + d_off[None, :],
        mask=row_ok[:, None],
        other=0.0,
    )
    k_base = k_ptr + kvh * sk_h
    v_base = v_ptr + kvh * sv_h

    ulen = tl.load(cnt_ptr + tile)
    sc = scale * 1.4426950408889634
    mval = tl.full((MR,), -float("inf"), dtype=tl.float32)
    mnorm = tl.zeros((MR,), dtype=tl.float32)
    acc = tl.zeros((MR, DIM), dtype=tl.float32)

    mx = tl.cdiv(ulen, BN)
    offs_n = tl.arange(0, BN)
    for tb in range(0, mx):
        cols = tb * BN + offs_n
        in_u = cols < ulen
        slot_i32 = tl.load(u4_ptr + tile * su_tile + cols, mask=in_u, other=-1)
        valid = in_u & (slot_i32 >= 0)
        slot = tl.where(valid, slot_i32, 0).to(tl.int64)
        kk = tl.load(
            k_base + slot[None, :] * sk_n + d_off[:, None],
            mask=valid[None, :],
            other=0.0,
        )
        mm = tl.load(
            mt_ptr + tile * sm_tile + r_idx[:, None] * sm_row + cols[None, :],
            mask=valid[None, :],
            other=0,
        )
        s = tl.dot(qq, kk) * sc
        s = tl.where((mm != 0) & valid[None, :], s, -float("inf"))
        nx = tl.maximum(mval, tl.max(s, axis=1))
        safe_nx = tl.where(nx == -float("inf"), 0.0, nx)
        alpha = tl.math.exp2(mval - safe_nx)
        p = tl.math.exp2(s - safe_nx[:, None])
        vv = tl.load(
            v_base + slot[:, None] * sv_n + d_off[None, :],
            mask=valid[:, None],
            other=0.0,
        )
        acc = tl.dot(p.to(vv.dtype), vv, acc=acc * alpha[:, None])
        mnorm = mnorm * alpha + tl.sum(p, axis=1)
        mval = nx

    req = tl.load(req_idx_ptr).to(tl.int64)
    slot_row = req_to_token + req * sr_m
    qf = qq.to(tl.float32)
    for j in tl.static_range(0, TAIL):
        ttok = tl.load(
            idx_ptr + rows * sidx_row + TOPK_TOKENS + j,
            mask=row_ok,
            other=-1,
        )
        tvalid = row_ok & (ttok >= 0) & (ttok < kv_len)
        safe_ttok = tl.where(tvalid, ttok, 0).to(tl.int64)
        tslot = tl.load(slot_row + safe_ttok, mask=tvalid, other=0).to(tl.int64)
        tk = tl.load(
            k_base + tslot[:, None] * sk_n + d_off[None, :],
            mask=tvalid[:, None],
            other=0.0,
        ).to(tl.float32)
        s = tl.sum(qf * tk, axis=1) * sc
        s = tl.where(tvalid, s, -float("inf"))
        nx = tl.maximum(mval, s)
        safe_nx = tl.where(nx == -float("inf"), 0.0, nx)
        alpha = tl.math.exp2(mval - safe_nx)
        p = tl.where(tvalid, tl.math.exp2(s - safe_nx), 0.0)
        tv = tl.load(
            v_base + tslot[:, None] * sv_n + d_off[None, :],
            mask=tvalid[:, None],
            other=0.0,
        ).to(tl.float32)
        acc = acc * alpha[:, None] + p[:, None] * tv
        mnorm = mnorm * alpha + p
        mval = nx

    denom = tl.where(mnorm > 0.0, mnorm, 1.0)
    outv = acc / denom[:, None]
    tl.store(
        o_ptr + rows[:, None] * so_row + h_idx[:, None] * so_head + d_off[None, :],
        outv.to(o_ptr.dtype.element_ty),
        mask=row_ok[:, None],
    )


def sparse_gqa_union_paged_prefill_triton(
    q,
    k_cache,
    v_cache,
    req_to_token,
    req_indices,
    indices,
    kv_len: int,
    scale: float,
    *,
    bn: int = 32,
    num_warps: int = 2,
    num_stages: int = 1,
):
    """In-place R=2 tile-union QSA sparse prefill with pre-resolved KV-pool slots."""
    total_q, num_q_heads, head_dim = q.shape
    num_kv_heads = k_cache.shape[1]
    group_size = num_q_heads // num_kv_heads
    assert group_size == 8 and head_dim == 256 and indices.shape[1] == 2051
    out = torch.empty_like(q)
    if total_q == 0:
        return out
    r = 2
    even = (total_q // r) * r
    if even > 0:
        nt = even // r
        nb = 512
        cap = r * nb
        b0 = indices[:even, 0:2048:4].contiguous()
        blocks = torch.where(b0 >= 0, b0 >> 2, -1)
        u4 = torch.empty((nt, cap * 4), dtype=torch.int32, device=q.device)
        mt = torch.zeros((nt, r, cap * 4), dtype=torch.int8, device=q.device)
        cnt = torch.empty((nt,), dtype=torch.int32, device=q.device)
        _build_qsa_union_kernel[(nt,)](
            blocks,
            req_to_token,
            req_indices,
            u4,
            mt,
            cnt,
            kv_len,
            req_to_token.stride(0),
            CAP=cap,
            NB=nb,
            R=r,
            Q=4,
            num_warps=4,
            num_stages=1,
        )
        _sparse_gqa_union_paged_prefill_kernel[(nt, num_kv_heads)](
            q,
            k_cache,
            v_cache,
            req_to_token,
            req_indices,
            indices,
            u4,
            cnt,
            mt,
            out,
            scale,
            kv_len,
            q.stride(0),
            q.stride(1),
            out.stride(0),
            out.stride(1),
            k_cache.stride(0),
            k_cache.stride(1),
            v_cache.stride(0),
            v_cache.stride(1),
            req_to_token.stride(0),
            indices.stride(0),
            u4.stride(0),
            mt.stride(0),
            mt.stride(1),
            even,
            TOPK_TOKENS=2048,
            TAIL=3,
            R=r,
            BN=bn,
            G=group_size,
            MR=r * group_size,
            DIM=head_dim,
            num_warps=num_warps,
            num_stages=num_stages,
        )
    if total_q > even:
        cu_q_tail = torch.tensor([0, 1], dtype=torch.int32, device=q.device)
        kv_lens_t = torch.tensor([kv_len], dtype=torch.int32, device=q.device)
        out[even:] = sparse_gqa_paged_prefill_triton(
            q[even:].contiguous(),
            k_cache,
            v_cache,
            req_to_token,
            indices[even:].contiguous(),
            cu_q_tail,
            kv_lens_t,
            scale,
            max_q=1,
            req_indices=req_indices,
        )
    return out


@triton.jit
def _resolve_prefill_slots(
    indices,
    slots,
    cu_q,
    slot_table,
    req_indices,
    slot_rows,
    topk,
    si_m,
    ss_m,
    st_m,
    BLOCK: tl.constexpr,
    HAS_REQ_INDICES: tl.constexpr,
):
    """Resolve logical token positions to KV-pool slots in place."""
    entry = tl.program_id(1)
    q_start = tl.load(cu_q + entry)
    row = q_start + tl.program_id(0)
    if row >= tl.load(cu_q + entry + 1):
        return
    row = row.to(tl.int64)
    cols = tl.arange(0, BLOCK)
    in_bounds = cols < topk
    token = tl.load(indices + row * si_m + cols, mask=in_bounds, other=-1)
    valid = in_bounds & (token >= 0)
    if HAS_REQ_INDICES:
        req = tl.load(req_indices + entry).to(tl.int64)
    else:
        req = (entry % slot_rows).to(tl.int64)
    table_row = slot_table + req * st_m
    safe_tok = tl.where(valid, token, 0).to(tl.int64)
    slot = tl.load(table_row + safe_tok, mask=valid, other=-1)
    tl.store(slots + row * ss_m + cols, slot, mask=in_bounds)


def sparse_gqa_paged_prefill_triton(
    q,
    k_cache,
    v_cache,
    slot_table,
    indices,
    cu_q,
    kv_lens,
    scale,
    *,
    max_q,
    req_indices: Optional[torch.Tensor] = None,
):
    """Chunk-prefill sparse attention that reads K/V in place from the KV pool.

    Same entry geometry as ``sparse_gqa_fwd_interface_triton_ck`` (``cu_q`` and
    ``kv_lens`` per entry, ``indices`` are logical positions of the entry's
    request), but no packed copy of each request's context: entry ``e``'s
    position ``t`` is read from pool slot
    ``slot_table[e % slot_table.shape[0], t]``. Prefill CP passes two entries
    per request (zigzag prev blocks, then next blocks) over one table row per
    request. ``max_q`` is the longest entry's query count, from host lengths.
    The selected tokens, the current chunk's included, must already be in the
    pool.

    The slots are resolved in a pass of their own: looking them up inside the
    attention loop puts a second dependent load in front of every K/V load and
    made the kernel 1.5x slower."""
    total_q, num_q_heads, head_dim = q.shape
    num_kv_heads = k_cache.shape[1]
    group_size = num_q_heads // num_kv_heads
    num_entries = cu_q.shape[0] - 1
    out = torch.empty_like(q)
    if total_q == 0 or num_entries == 0:
        return out
    indices = indices[:total_q]
    topk = indices.shape[-1]
    assert indices.ndim == 2 and indices.stride(-1) == 1
    assert slot_table.stride(-1) == 1
    slots = torch.empty((total_q, topk), dtype=slot_table.dtype, device=indices.device)
    _resolve_prefill_slots[(max_q, num_entries)](
        indices,
        slots,
        cu_q,
        slot_table,
        req_indices if req_indices is not None else cu_q,
        slot_table.shape[0],
        topk,
        indices.stride(0),
        slots.stride(0),
        slot_table.stride(0),
        BLOCK=triton.next_power_of_2(topk),
        HAS_REQ_INDICES=req_indices is not None,
        num_warps=4,
    )
    block_m = max(16, triton.next_power_of_2(group_size))
    block_n, warps, stages = _get_best_config(total_q)
    _sparse_gqa_chunk_prefill[(max_q, num_entries * num_kv_heads)](
        q,
        k_cache,
        v_cache,
        out,
        slots,
        cu_q,
        cu_q,
        kv_lens,
        scale,
        topk,
        q.stride(0),
        q.stride(1),
        q.stride(2),
        k_cache.stride(0),
        k_cache.stride(1),
        k_cache.stride(2),
        v_cache.stride(0),
        v_cache.stride(1),
        v_cache.stride(2),
        out.stride(0),
        out.stride(1),
        out.stride(2),
        slots.stride(0),
        0,
        slots.stride(1),
        NUM_KV_HEADS=num_kv_heads,
        GROUP_SIZE=group_size,
        BLOCK_M=block_m,
        BLOCK_N=block_n,
        HEAD_DIM=head_dim,
        SLOT_INDICES=True,
        num_warps=warps,
        num_stages=stages,
    )
    return out


@triton.jit
def _fa2_valid_counts(
    seq_lens,
    indices,
    counts,
    topk: tl.constexpr,
    stride_i: tl.constexpr,
    BLOCK_TOPK: tl.constexpr,
):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK_TOPK)
    length = tl.load(seq_lens + row)
    positions = tl.load(
        indices + row * stride_i + cols,
        mask=cols < topk,
        other=-1,
    )
    valid = (positions >= 0) & (positions < length)
    tl.store(counts + row, tl.sum(valid.to(tl.int32), axis=0))


@triton.jit
def _fa2_prefix_sum(counts, cu_k, batch, BLOCK_B: tl.constexpr):
    rows = tl.arange(0, BLOCK_B)
    valid_rows = rows < batch
    row_counts = tl.load(counts + rows, mask=valid_rows, other=0)
    tl.store(cu_k, 0)
    tl.store(cu_k + rows + 1, tl.cumsum(row_counts, 0), mask=valid_rows)


def qwen_sparse_fa2_cu_seqlens_triton(
    seq_lens, indices, counts, cu_k, batch, topk, block_b: Optional[int] = None
):
    block_b = block_b or triton.next_power_of_2(batch)
    # One request per program: Triton caps a tile at 1M elements,
    # which [next_pow2(topk), next_pow2(batch)] exceeds at topk=2051, batch=512.
    _fa2_valid_counts[(batch,)](
        seq_lens,
        indices,
        counts,
        topk,
        indices.stride(0),
        BLOCK_TOPK=triton.next_power_of_2(topk),
        num_warps=8,
    )
    # Prefix sum is only over the batch dimension and remains a small 1-D
    # tensor, including during CUDA graph capture.
    _fa2_prefix_sum[(1,)](
        counts,
        cu_k,
        batch,
        BLOCK_B=block_b,
        num_warps=8,
    )


@triton.jit
def _compact_kv(
    k,
    v,
    req_to_token,
    req_indices,
    indices,
    seq_lens,
    cu_k,
    out_k,
    out_v,
    topk: tl.constexpr,
    heads: tl.constexpr,
    dim: tl.constexpr,
    req_stride: tl.constexpr,
    idx_stride: tl.constexpr,
    pad_cols,
    BLOCK_TOPK: tl.constexpr,
    BLOCK_D: tl.constexpr,
    ZERO_FILL: tl.constexpr,
):
    batch, head, block = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    cols = block * BLOCK_TOPK + tl.arange(0, BLOCK_TOPK)
    dims = tl.arange(0, BLOCK_D)
    length = tl.load(seq_lens + batch)
    req = tl.load(req_indices + batch)
    pack_start = tl.load(cu_k + batch)
    valid_count = tl.load(cu_k + batch + 1) - pack_start
    positions = tl.load(indices + batch * idx_stride + cols, mask=cols < topk, other=-1)
    valid = (cols < valid_count) & (positions >= 0) & (positions < length)
    slots = tl.load(
        req_to_token + req * req_stride + tl.where(valid, positions, 0),
        mask=valid,
        other=0,
    )
    # 64-bit element offsets: slot * heads * dim exceeds int32 once the pool holds
    # more than 2^31 / (heads * dim) tokens (~4.2M for 2 x 256), which an FP8 pool
    # on one GPU does reach.
    src = slots.to(tl.int64)[:, None] * heads * dim + head * dim + dims[None, :]
    dst = (
        (pack_start + cols).to(tl.int64)[:, None] * heads * dim
        + head * dim
        + dims[None, :]
    )
    load_mask = valid[:, None] & (dims[None, :] < dim)
    if ZERO_FILL:
        # Strided (page-aligned) packing: the paged decode kernel reads whole pages,
        # so every slot in [valid_count, pad_cols) must hold zeros, never stale bytes.
        # `valid_count` here is the row's page-aligned stride, not its valid count, so
        # the store covers the full region while the load stays limited to valid rows.
        store_mask = (cols < pad_cols)[:, None] & (dims[None, :] < dim)
    else:
        store_mask = load_mask
    # Dequantize while gathering: the scratch is allocated in the query dtype, so an
    # FP8 pool is read as fp8 and stored as bf16. The QSA backend writes the pool
    # without per-tensor k/v scales (see set_kv_buffer calls in
    # qwen_sparse_attn_backend.py), so no scale is applied here either.
    out_dtype = out_k.dtype.element_ty
    tl.store(
        out_k + dst,
        tl.load(k + src, mask=load_mask, other=0.0).to(out_dtype),
        mask=store_mask,
    )
    tl.store(
        out_v + dst,
        tl.load(v + src, mask=load_mask, other=0.0).to(out_dtype),
        mask=store_mask,
    )


def qwen_sparse_valid_counts_triton(seq_lens, indices, counts, batch, topk):
    """Valid-count pass alone, without the packed cu_seqlens prefix sum."""
    _fa2_valid_counts[(batch,)](
        seq_lens,
        indices,
        counts,
        topk,
        indices.stride(0),
        BLOCK_TOPK=triton.next_power_of_2(topk),
        num_warps=8,
    )


def qwen_sparse_kv_extraction_compact_triton(
    k,
    v,
    req_to_token,
    req_indices,
    indices,
    seq_lens,
    cu_k,
    out_k,
    out_v,
    batch,
    topk,
    zero_fill_cols: int = 0,
):
    """Gather the selected K/V rows into ``out_k``/``out_v``.

    ``zero_fill_cols`` > 0 selects the strided (page-aligned) layout used by the paged
    decode kernel: row ``b`` owns ``[cu_k[b], cu_k[b] + zero_fill_cols)`` and every slot
    past its valid rows is zero-filled. Paged kernels read whole pages and multiply the
    masked probabilities into V, so stale or uninitialized bytes there (NaN/Inf bit
    patterns) would otherwise leak into the output. ``0`` keeps the compact layout for
    the varlen fallback, whose rows are packed back-to-back.

    ``out_k``/``out_v`` may use a wider dtype than the pool (bf16 scratch for an FP8
    pool); rows are converted while gathering.

    Both layouts assume the valid entries of each ``indices`` row are contiguous at
    the front (``expand_qsa_block_indices`` sorts them that way): ``valid_count`` is a
    count, not a mask, so a ``-1`` in the middle of a row would shift the packing.
    """
    _, heads, dim = k.shape
    block_topk = 16
    zero_fill = zero_fill_cols > 0
    num_cols = zero_fill_cols if zero_fill else topk
    _compact_kv[(batch, heads, triton.cdiv(num_cols, block_topk))](
        k,
        v,
        req_to_token,
        req_indices,
        indices,
        seq_lens,
        cu_k,
        out_k,
        out_v,
        topk,
        heads,
        dim,
        req_to_token.stride(0),
        indices.stride(0),
        num_cols,
        BLOCK_TOPK=block_topk,
        BLOCK_D=triton.next_power_of_2(dim),
        ZERO_FILL=zero_fill,
        num_warps=8,
    )


__all__ = [
    "pack_qsa_prefill_kv",
    "qwen_sparse_fa2_cu_seqlens_triton",
    "qwen_sparse_valid_counts_triton",
    "qwen_sparse_kv_extraction_compact_triton",
    "sparse_gqa_decode_splitk_triton",
    "sparse_gqa_fwd_interface_triton",
    "sparse_gqa_fwd_interface_triton_ck",
    "sparse_gqa_packed_decode_triton",
    "sparse_gqa_paged_prefill_triton",
    "sparse_gqa_union_paged_prefill_triton",
]

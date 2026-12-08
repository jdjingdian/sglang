"""Pure-torch FP4 fake quantization for DeepSeek-V4.1.

Indexer values use per-32 UE8M0 scales; compressed KV uses per-16 E4M3 scales.
Both paths round to the E2M1 grid with ties to even.
"""

import torch

FP8_MAX = 448.0
FP4_MAX = 6.0
FP8_BLOCK_SIZE = 32
FP4_BLOCK_SIZE = 32
FP4_AMAX_FLOOR = 6 * 2.0**-126


def ceil_pow2(x: torch.Tensor) -> torch.Tensor:
    """2 ** ceil(log2(x)) for positive fp32 x, computed on the IEEE bits so the
    result is exact at powers of two."""
    bits = x.contiguous().view(torch.int32)
    exponent = ((bits >> 23) & 0xFF) - 127
    has_mantissa = (bits & 0x7FFFFF) != 0
    exponent = exponent + has_mantissa.to(torch.int32)
    return ((exponent + 127) << 23).view(torch.float32)


def block_scale(x: torch.Tensor, block_size: int, fmax: float, amax_floor: float):
    """Per-block ue8m0 scale, as fp32 powers of two, shape [..., N // block_size]."""
    amax = x.float().unflatten(-1, (-1, block_size)).abs().amax(dim=-1)
    amax = amax.clamp_min(amax_floor)
    # The kernel multiplies by the fp32 reciprocal rather than dividing. A Python
    # scalar keeps this free of host tensors, so it can run under CUDA graph capture.
    return ceil_pow2(amax * (1.0 / fmax))


def round_fp4(x: torch.Tensor) -> torch.Tensor:
    """Round fp32 values in [-6, 6] onto the e2m1 grid with round-to-nearest-even."""
    magnitude = x.abs()
    step = torch.where(magnitude < 2.0, 0.5, torch.where(magnitude < 4.0, 1.0, 2.0))
    return torch.round(magnitude / step) * step * torch.sign(x)


def fake_quant_fp4(x: torch.Tensor, block_size: int = FP4_BLOCK_SIZE) -> torch.Tensor:
    """Quantize to fp4 (per-block ue8m0 scale) and back, in x's dtype."""
    scale = block_scale(x, block_size, FP4_MAX, FP4_AMAX_FLOOR)
    scaled = x.float().unflatten(-1, (-1, block_size)) / scale.unsqueeze(-1)
    deq = round_fp4(scaled.clamp(-FP4_MAX, FP4_MAX)) * scale.unsqueeze(-1)
    return deq.flatten(-2).to(x.dtype)


def fake_quant_compressed_kv(x: torch.Tensor) -> torch.Tensor:
    """FP4 round-trip with one E4M3FN scale per 16 compressed-KV elements.

    Round amax / 6 to E4M3 with ties to even, clamping the scale to its
    positive finite range [2**-9, 448]. Zero blocks remain zero.
    """
    blocks = x.float().unflatten(-1, (-1, 16))
    amax = blocks.abs().amax(dim=-1, keepdim=True)
    scale = (amax * (1.0 / FP4_MAX)).clamp(min=2**-9, max=FP8_MAX)
    scale = scale.to(torch.float8_e4m3fn).float()
    scaled = (blocks / scale).clamp(-FP4_MAX, FP4_MAX)
    deq = round_fp4(scaled) * scale
    return deq.flatten(-2).to(x.dtype)


import triton
import triton.language as tl
from triton.language.extra import libdevice


@triton.jit
def _round_fp32_to_e4m3fn_pos_clamped(v):
    """Bit-exact IEEE E4M3FN round-to-nearest-even for v clamped to [2^-9, 448.0]."""
    sub_val = libdevice.rint(v * 512.0) * (1.0 / 512.0)
    bits = v.to(tl.int32, bitcast=True)
    round_bias = 0x7FFFF + ((bits >> 20) & 1)
    normal_bits = ((bits + round_bias) >> 20) << 20
    normal_val = normal_bits.to(tl.float32, bitcast=True)
    return tl.where(v < 0.015625, sub_val, normal_val)


@triton.jit
def _fake_quant_compressed_kv_row(v, D: tl.constexpr):
    vb = tl.reshape(v.to(tl.float32), (D // 16, 16))
    amax = tl.max(tl.abs(vb), axis=1)
    scale = tl.minimum(tl.maximum(amax * (1.0 / 6.0), 2.0**-9), 448.0)
    scale = _round_fp32_to_e4m3fn_pos_clamped(scale)
    scaled = tl.minimum(tl.maximum(tl.div_rn(vb, scale[:, None]), -6.0), 6.0)
    mag = tl.abs(scaled)
    step = tl.where(mag < 2.0, 0.5, tl.where(mag < 4.0, 1.0, 2.0))
    sgn = tl.where(scaled > 0.0, 1.0, tl.where(scaled < 0.0, -1.0, 0.0))
    deq = libdevice.rint(mag / step) * step * sgn * scale[:, None]
    return tl.reshape(deq, (D,))


@triton.jit
def _fake_quant_compressed_kv_kernel(
    x_ptr,
    out_ptr,
    total_rows,
    D: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    offs_d = tl.arange(0, D)
    base_row = pid * BLOCK_ROWS
    for r in tl.static_range(BLOCK_ROWS):
        row = base_row + r
        if row < total_rows:
            v = tl.load(x_ptr + row * D + offs_d)
            deq = _fake_quant_compressed_kv_row(v, D)
            tl.store(out_ptr + row * D + offs_d, deq.to(out_ptr.dtype.element_ty))


@triton.jit
def _fake_quant_compressed_kv_pair_kernel(
    k_ptr,
    v_ptr,
    out_k_ptr,
    out_v_ptr,
    total_rows,
    D: tl.constexpr,
    BLOCK_ROWS: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    is_v = tl.program_id(1)
    src_ptr = tl.where(is_v == 0, k_ptr, v_ptr)
    dst_ptr = tl.where(is_v == 0, out_k_ptr, out_v_ptr)
    offs_d = tl.arange(0, D)
    base_row = pid * BLOCK_ROWS
    for r in tl.static_range(BLOCK_ROWS):
        row = base_row + r
        if row < total_rows:
            v = tl.load(src_ptr + row * D + offs_d)
            deq = _fake_quant_compressed_kv_row(v, D)
            tl.store(dst_ptr + row * D + offs_d, deq.to(dst_ptr.dtype.element_ty))


def fake_quant_compressed_kv_triton(
    x: torch.Tensor, head_dim: int = 256
) -> torch.Tensor:
    """Bit-exact Triton FP4 fake-quant round-trip (per-16 E4M3FN scale) on any GPU."""
    assert x.is_cuda and x.is_contiguous()
    assert head_dim % 16 == 0 and (head_dim & (head_dim - 1)) == 0
    assert x.numel() % head_dim == 0
    out = torch.empty_like(x)
    total_rows = x.numel() // head_dim
    if total_rows == 0:
        return out
    block_rows = 4 if total_rows >= 256 else 1
    _fake_quant_compressed_kv_kernel[(triton.cdiv(total_rows, block_rows),)](
        x,
        out,
        total_rows,
        D=head_dim,
        BLOCK_ROWS=block_rows,
        num_warps=4 if head_dim >= 256 else 2,
    )
    return out


def fake_quant_compressed_kv_pair_triton(
    k: torch.Tensor, v: torch.Tensor, head_dim: int = 256
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-launch paired K+V bit-exact Triton FP4 fake-quant round-trip."""
    assert k.is_cuda and v.is_cuda and k.is_contiguous() and v.is_contiguous()
    assert k.shape == v.shape and k.dtype == v.dtype
    assert head_dim % 16 == 0 and (head_dim & (head_dim - 1)) == 0
    assert k.numel() % head_dim == 0
    out_k = torch.empty_like(k)
    out_v = torch.empty_like(v)
    total_rows = k.numel() // head_dim
    if total_rows == 0:
        return out_k, out_v
    block_rows = 4 if total_rows >= 256 else 1
    _fake_quant_compressed_kv_pair_kernel[(triton.cdiv(total_rows, block_rows), 2)](
        k,
        v,
        out_k,
        out_v,
        total_rows,
        D=head_dim,
        BLOCK_ROWS=block_rows,
        num_warps=4 if head_dim >= 256 else 2,
    )
    return out_k, out_v

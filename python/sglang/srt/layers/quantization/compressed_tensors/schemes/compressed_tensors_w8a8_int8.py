# Adapted from https://github.com/vllm-project/vllm/tree/main/vllm/model_executor/layers/quantization/compressed_tensors
# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

from typing import Callable, Optional

import torch
from compressed_tensors.quantization import QuantizationStrategy
from torch.nn import Parameter

from sglang.kernels.ops.gemm.int8_kernel import int8_scaled_mm_via_int_mm
from sglang.kernels.ops.quantization.int8_kernel import per_token_quant_int8
from sglang.srt.layers.amx_utils import _amx_process_weight_after_loading
from sglang.srt.layers.parameter import (
    ChannelQuantScaleParameter,
    ModelWeightParameter,
    PerTensorScaleParameter,
)
from sglang.srt.layers.quantization.compressed_tensors.schemes import (
    CompressedTensorsLinearScheme,
)
from sglang.srt.layers.quantization.utils import requantize_with_max_scale
import triton
import triton.language as tl
from sglang.srt.utils import is_cpu, is_cuda, is_hip

__all__ = [
    "CompressedTensorsW8A8Int8",
    "NPUCompressedTensorsW8A8Int8",
    "XPUCompressedTensorsW8A8Int8",
]

_is_cuda = is_cuda()
_is_cpu = is_cpu()
_is_hip = is_hip()


@triton.jit
def _hip_w8a16_dense_gemv_kernel(
    x_ptr,
    w_ptr,
    ws_ptr,
    y_ptr,
    N,
    K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    m = tl.program_id(1)
    pid = tl.program_id(0)
    n = pid * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = n < N
    offs_k = tl.arange(0, BLOCK_K)
    x_base = x_ptr + m.to(tl.int64) * K
    w_base = w_ptr + n[:, None].to(tl.int64) * K
    acc = tl.zeros((BLOCK_N, BLOCK_K), dtype=tl.float32)
    for k0 in tl.static_range(0, K, BLOCK_K):
        k = k0 + offs_k
        xk = tl.load(x_base + k).to(tl.float32)
        wk = tl.load(w_base + k[None, :], mask=mask_n[:, None], other=0).to(tl.float32)
        acc += wk * xk[None, :]
    ws = tl.load(ws_ptr + n, mask=mask_n, other=0.0).to(tl.float32)
    out = tl.sum(acc, axis=1) * ws
    tl.store(y_ptr + m.to(tl.int64) * N + n, out.to(y_ptr.dtype.element_ty), mask=mask_n)


@triton.jit
def _hip_w8a16_dense_smallm_bf16dot_kernel(
    x_ptr,
    w_ptr,
    ws_ptr,
    y_ptr,
    M,
    N,
    K: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_n = tl.program_id(0)
    offs_m = tl.arange(0, 16)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    mask_m = offs_m < M
    mask_n = offs_n < N
    x_ptrs = x_ptr + offs_m[:, None].to(tl.int64) * K + offs_k[None, :]
    w_ptrs = w_ptr + offs_n[None, :].to(tl.int64) * K + offs_k[:, None]
    acc = tl.zeros((16, BLOCK_N), dtype=tl.float32)
    for k0 in tl.static_range(0, K, BLOCK_K):
        x_blk = tl.load(x_ptrs, mask=mask_m[:, None], other=0.0)
        w_blk = tl.load(w_ptrs, mask=mask_n[None, :], other=0).to(tl.bfloat16)
        acc = tl.dot(x_blk, w_blk, acc=acc)
        x_ptrs += BLOCK_K
        w_ptrs += BLOCK_K
    ws = tl.load(ws_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    out = (acc * ws[None, :]).to(y_ptr.dtype.element_ty)
    tl.store(
        y_ptr + offs_m[:, None].to(tl.int64) * N + offs_n[None, :],
        out,
        mask=mask_m[:, None] & mask_n[None, :],
    )


@triton.jit
def _hip_w8a8_dense_gemm_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    as_ptr,
    bs_ptr,
    M,
    N,
    K,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
):
    pid = tl.program_id(0)
    num_m = tl.cdiv(M, BLOCK_M)
    num_n = tl.cdiv(N, BLOCK_N)
    num_in_g = GROUP_M * num_n
    gid = pid // num_in_g
    first_m = gid * GROUP_M
    gs_m = min(num_m - first_m, GROUP_M)
    pid_m = first_m + (pid % gs_m)
    pid_n = (pid % num_in_g) // gs_m

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    offs_k = tl.arange(0, BLOCK_K)
    mask_m = offs_m < M
    mask_n = offs_n < N

    a_ptrs = a_ptr + offs_m[:, None].to(tl.int64) * K + offs_k[None, :]
    b_ptrs = b_ptr + offs_n[None, :].to(tl.int64) * K + offs_k[:, None]
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.int32)
    for k0 in range(0, K, BLOCK_K):
        a = tl.load(a_ptrs, mask=mask_m[:, None] & (k0 + offs_k[None, :] < K), other=0)
        b = tl.load(b_ptrs, mask=mask_n[None, :] & (k0 + offs_k[:, None] < K), other=0)
        acc = tl.dot(a, b, acc=acc)
        a_ptrs += BLOCK_K
        b_ptrs += BLOCK_K
    a_s = tl.load(as_ptr + offs_m, mask=mask_m, other=0.0).to(tl.float32)
    b_s = tl.load(bs_ptr + offs_n, mask=mask_n, other=0.0).to(tl.float32)
    c = (acc.to(tl.float32) * (a_s[:, None] * b_s[None, :])).to(c_ptr.dtype.element_ty)
    tl.store(
        c_ptr + offs_m[:, None].to(tl.int64) * N + offs_n[None, :],
        c,
        mask=mask_m[:, None] & mask_n[None, :],
    )


def _hip_apply_w8a8_int8_dense(
    x: torch.Tensor,
    w_kn: torch.Tensor,
    w_scale: torch.Tensor,
    bias: Optional[torch.Tensor],
) -> torch.Tensor:
    orig_shape = x.shape
    x2 = x.reshape(-1, orig_shape[-1]).contiguous()
    M, K = x2.shape
    # w_kn is [K, N] transposed view of contiguous [N, K]
    w_nk = w_kn.t()
    if not w_nk.is_contiguous():
        w_nk = w_nk.contiguous()
    N = w_nk.shape[0]
    ws = w_scale.reshape(-1).contiguous()
    out = torch.empty((M, N), dtype=x.dtype, device=x.device)

    if (M == 1 or (M <= 8 and N < 4096)) and K % 256 == 0:
        if K >= 4096:
            bn, bk, nw = 4, 1024, 2
        elif N >= 10000:
            bn, bk, nw = 16, 256, 2
        elif N >= 4096:
            bn, bk, nw = 8, 256, 2
        elif K == 512:
            bn, bk, nw = 8, 256, 2
        else:
            bn, bk, nw = 4, min(1024, K), 4
        _hip_w8a16_dense_gemv_kernel[(triton.cdiv(N, bn), M)](
            x2, w_nk, ws, out, N, K=K, BLOCK_N=bn, BLOCK_K=bk, num_warps=nw, num_stages=1
        )
    elif M <= 16 and N >= 4096 and K % 128 == 0:
        _hip_w8a16_dense_smallm_bf16dot_kernel[(triton.cdiv(N, 64),)](
            x2,
            w_nk,
            ws,
            out,
            M,
            N,
            K=K,
            BLOCK_N=64,
            BLOCK_K=128,
            num_warps=4,
            num_stages=1,
            matrix_instr_nonkdim=16,
        )
    else:
        xq, xs = per_token_quant_int8(x2)
        bm = 128 if M >= 128 else (64 if M >= 32 else 16)
        bn = 128 if N >= 1024 else 64
        bk = 128
        nw = 8 if (bm >= 128 and bn >= 128) else 4
        grid = (triton.cdiv(M, bm) * triton.cdiv(N, bn),)
        _hip_w8a8_dense_gemm_kernel[grid](
            xq,
            w_nk,
            out,
            xs.reshape(-1),
            ws,
            M,
            N,
            K,
            BLOCK_M=bm,
            BLOCK_N=bn,
            BLOCK_K=bk,
            GROUP_M=8,
            num_warps=nw,
            num_stages=1,
            matrix_instr_nonkdim=16,
            kpack=2,
        )
    if bias is not None:
        out.add_(bias)
    return out.reshape(*orig_shape[:-1], N)
if _is_cuda:
    from sgl_kernel import int8_scaled_mm


def _requantize_int8_with_max_scale(
    weight: torch.Tensor, weight_scale: torch.Tensor, logical_widths: list[int]
) -> tuple[torch.Tensor, torch.Tensor]:
    max_w_scale = weight_scale.max()
    requantized_weight = weight.clone()

    unfused_module_in_checkpoint = (
        weight_scale[-1] > torch.finfo(torch.float8_e4m3fn).min
    )
    if unfused_module_in_checkpoint:
        int8_info = torch.iinfo(torch.int8)
        start = 0
        for idx, logical_width in enumerate(logical_widths):
            end = start + logical_width
            weight_dq = weight[start:end, :].float() * weight_scale[idx]
            requantized_weight[start:end, :] = torch.clamp(
                torch.round(weight_dq / max_w_scale),
                int8_info.min,
                int8_info.max,
            ).to(torch.int8)
            start = end

    max_w_scale_channelwise = max_w_scale.expand(weight.size(0)).clone()
    return requantized_weight, max_w_scale_channelwise


class CompressedTensorsW8A8Int8(CompressedTensorsLinearScheme):
    def __init__(
        self, strategy: str, is_static_input_scheme: bool, input_symmetric: bool
    ):
        self.strategy = strategy
        self.is_static_input_scheme = is_static_input_scheme
        self.input_symmetric = input_symmetric

    def create_weights(
        self,
        layer: torch.nn.Module,
        output_partition_sizes: list[int],
        input_size_per_partition: int,
        params_dtype: torch.dtype,
        weight_loader: Callable,
        **kwargs,
    ):
        output_size_per_partition = sum(output_partition_sizes)
        layer.logical_widths = output_partition_sizes

        # WEIGHT
        weight = ModelWeightParameter(
            data=torch.empty(
                output_size_per_partition, input_size_per_partition, dtype=torch.int8
            ),
            input_dim=1,
            output_dim=0,
            weight_loader=weight_loader,
        )

        layer.register_parameter("weight", weight)

        # WEIGHT SCALE
        if self.strategy == QuantizationStrategy.CHANNEL:
            weight_scale = ChannelQuantScaleParameter(
                data=torch.empty((sum(output_partition_sizes), 1), dtype=torch.float32),
                output_dim=0,
                weight_loader=weight_loader,
            )
        else:
            assert self.strategy == QuantizationStrategy.TENSOR
            weight_scale = PerTensorScaleParameter(
                data=torch.empty(len(output_partition_sizes), dtype=torch.float32),
                weight_loader=weight_loader,
            )
        layer.register_parameter("weight_scale", weight_scale)

        # INPUT SCALE
        if self.is_static_input_scheme:
            input_scale = PerTensorScaleParameter(
                data=torch.empty(1, dtype=torch.float32), weight_loader=weight_loader
            )
            layer.register_parameter("input_scale", input_scale)

            if not self.input_symmetric:
                # Note: compressed-tensors stores the zp using the same dtype
                # as the weights
                # AZP loaded as int8 but used as int32
                input_zero_point = PerTensorScaleParameter(
                    data=torch.empty(1, dtype=torch.int8), weight_loader=weight_loader
                )
                layer.register_parameter("input_zero_point", input_zero_point)

    @classmethod
    def get_min_capability(cls) -> int:
        # ampere and up
        return 80

    def process_weights_after_loading(self, layer) -> None:
        if _is_cpu:
            if self.is_static_input_scheme or not self.input_symmetric:
                raise NotImplementedError(
                    "CPU compressed-tensors W8A8 INT8 only supports dynamic symmetric activation quantization."
                )

            if self.strategy == QuantizationStrategy.TENSOR:
                weight, max_w_scale = _requantize_int8_with_max_scale(
                    weight=layer.weight,
                    weight_scale=layer.weight_scale,
                    logical_widths=layer.logical_widths,
                )
                layer.weight = Parameter(weight, requires_grad=False)
                layer.weight_scale = Parameter(max_w_scale, requires_grad=False)
            elif self.strategy == QuantizationStrategy.CHANNEL:
                layer.weight = Parameter(layer.weight.data, requires_grad=False)
                layer.weight_scale = Parameter(
                    layer.weight_scale.data, requires_grad=False
                )
            else:
                raise ValueError(f"Unknown quantization strategy {self.strategy}")

            _amx_process_weight_after_loading(layer, ["weight"])
            layer.input_scale = None
            layer.input_zero_point = None
            layer.azp_adj = None
            return

        # If per tensor, when we have a fused module (e.g. QKV) with per
        # tensor scales (thus N scales being passed to the kernel),
        # requantize so we can always run per channel
        if self.strategy == QuantizationStrategy.TENSOR:
            max_w_scale, weight = requantize_with_max_scale(
                weight=layer.weight,
                weight_scale=layer.weight_scale,
                logical_widths=layer.logical_widths,
            )

            layer.weight = Parameter(weight.t(), requires_grad=False)
            layer.weight_scale = Parameter(max_w_scale, requires_grad=False)

        # If channelwise, scales are already lined up, so just transpose.
        elif self.strategy == QuantizationStrategy.CHANNEL:
            weight = layer.weight
            weight_scale = layer.weight_scale.data

            layer.weight = Parameter(weight.t(), requires_grad=False)
            # required by torch.compile to be torch.nn.Parameter
            layer.weight_scale = Parameter(weight_scale, requires_grad=False)

        else:
            raise ValueError(f"Unknown quantization strategy {self.strategy}")

        # INPUT SCALE
        if self.is_static_input_scheme and hasattr(layer, "input_scale"):
            if self.input_symmetric:
                layer.input_scale = Parameter(
                    layer.input_scale.max(), requires_grad=False
                )
            else:
                input_scale = layer.input_scale
                input_zero_point = layer.input_zero_point

                # reconstruct the ranges
                int8_traits = torch.iinfo(torch.int8)
                azps = input_zero_point.to(dtype=torch.int32)
                range_max = (input_scale * (int8_traits.max - azps)).max()
                range_min = (input_scale * (int8_traits.min - azps)).min()

                scale = (range_max - range_min) / (int8_traits.max - int8_traits.min)

                # AZP loaded as int8 but used as int32
                azp = (int8_traits.min - range_min / scale).to(dtype=torch.int32)

                layer.input_scale = Parameter(scale, requires_grad=False)
                layer.input_zero_point = Parameter(azp, requires_grad=False)
        else:
            layer.input_scale = None
            layer.input_zero_point = None

        # azp_adj is the AZP adjustment term, used to account for weights.
        # It does not depend on scales or azp, so it is the same for
        # static and dynamic quantization.
        # For more details, see csrc/quantization/cutlass_w8a8/Epilogues.md
        # https://github.com/vllm-project/vllm/blob/8d59dbb00044a588cab96bcdc028006ed922eb06/csrc/quantization/cutlass_w8a8/Epilogues.md
        if not self.input_symmetric:
            weight = layer.weight
            azp_adj = weight.sum(dim=0, keepdim=True, dtype=torch.int32)
            if self.is_static_input_scheme:
                # cutlass_w8a8 requires azp to be folded into azp_adj
                # in the per-tensor case
                azp_adj = layer.input_zero_point * azp_adj
            layer.azp_adj = Parameter(azp_adj, requires_grad=False)
        else:
            layer.azp_adj = None

    def apply_weights(
        self, layer: torch.nn.Module, x: torch.Tensor, bias: Optional[torch.Tensor]
    ) -> torch.Tensor:
        # TODO: add cutlass_scaled_mm_azp support
        if _is_cpu:
            if not layer.use_intel_amx_backend:
                raise NotImplementedError(
                    "CPU compressed-tensors W8A8 INT8 requires AMX-packed weights."
                )
            return torch.ops.sgl_kernel.int8_scaled_mm_with_quant(
                x,
                layer.weight,
                layer.weight_scale,
                bias,
                x.dtype,
                True,
            )

        if _is_hip and x.is_cuda:
            return _hip_apply_w8a8_int8_dense(x, layer.weight, layer.weight_scale, bias)

        x_q, x_scale = per_token_quant_int8(x)

        return int8_scaled_mm(
            x_q, layer.weight, x_scale, layer.weight_scale, out_dtype=x.dtype, bias=bias
        )


class NPUCompressedTensorsW8A8Int8(CompressedTensorsW8A8Int8):
    def __init__(
        self, strategy: str, is_static_input_scheme: bool, input_symmetric: bool
    ):
        super().__init__(strategy, is_static_input_scheme, input_symmetric)
        # TODO: Currently, NPU kernel for static quant requires quant_bias field,
        # which can't be replicated in compressed-tensors.
        if self.is_static_input_scheme:
            raise NotImplementedError(
                "Static compressed-tensors scheme is not yet supported on NPU."
            )
        from sglang.srt.hardware_backend.npu.quantization.linear_method_npu import (
            NPUW8A8Int8DynamicLinearMethod,
        )

        self.kernel = NPUW8A8Int8DynamicLinearMethod()

    @classmethod
    def get_min_capability(cls) -> int:
        return NotImplementedError

    def process_weights_after_loading(self, layer):
        return self.kernel.process_weights_after_loading(layer)

    def apply_weights(self, layer, x, bias):
        return self.kernel.apply(layer, x, bias)


class XPUCompressedTensorsW8A8Int8(CompressedTensorsW8A8Int8):
    """W8A8 int8 linear on XPU: per-channel int8 weights and dynamic symmetric per-token
    int8 activations.

    sgl-kernel-xpu has no ``int8_scaled_mm``, so the GEMM runs through
    ``int8_scaled_mm_via_int_mm``: ``torch._int_mm`` plus one fused Triton epilogue for
    the scales, bias and output cast. ``layer.weight`` is the [K, N] transposed view that
    ``process_weights_after_loading`` already produces.
    """

    def __init__(
        self, strategy: str, is_static_input_scheme: bool, input_symmetric: bool
    ):
        super().__init__(strategy, is_static_input_scheme, input_symmetric)
        if strategy != QuantizationStrategy.CHANNEL:
            # Per-tensor weights would go through requantize_with_max_scale, which
            # requantizes the int8 weights through FP8 (scaled_fp8_quant).
            raise NotImplementedError(
                "XPU W8A8 int8 supports only per-channel weight scales, "
                f"got strategy={strategy!r}."
            )
        if is_static_input_scheme or not input_symmetric:
            raise NotImplementedError(
                "XPU W8A8 int8 supports only dynamic symmetric per-token activations."
            )

    @classmethod
    def get_min_capability(cls) -> int:
        # TODO: torch.xpu.get_device_capability
        return 20

    def apply_weights(
        self, layer: torch.nn.Module, x: torch.Tensor, bias: Optional[torch.Tensor]
    ) -> torch.Tensor:
        x_q, x_scale = per_token_quant_int8(x.reshape(-1, x.shape[-1]).contiguous())
        out = int8_scaled_mm_via_int_mm(
            x_q, layer.weight, x_scale, layer.weight_scale, x.dtype, bias
        )
        return out.reshape(*x.shape[:-1], out.shape[-1])

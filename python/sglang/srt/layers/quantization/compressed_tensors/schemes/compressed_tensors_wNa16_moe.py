from __future__ import annotations

import enum
import logging
import os
from enum import Enum
from typing import TYPE_CHECKING, Optional

import torch
from compressed_tensors import CompressionFormat

from sglang.srt.hardware_backend.gpu.quantization.gptq_kernels import (
    gptq_marlin_moe_repack,
)
from sglang.srt.hardware_backend.npu.quantization.moe_methods import (
    NPUWNA16Int4MoEMethod,
)
from sglang.srt.layers.moe.moe_runner import MoeRunner, MoeRunnerConfig
from sglang.srt.layers.moe.utils import MoeRunnerBackend, get_moe_runner_backend
from sglang.srt.layers.quantization.compressed_tensors.schemes import (
    WNA16_SUPPORTED_BITS,
    CompressedTensorsMoEScheme,
)
from sglang.srt.layers.quantization.marlin_utils import (
    marlin_make_workspace,
    marlin_moe_permute_scales,
    moe_awq_to_marlin_zero_points,
)
from sglang.srt.layers.quantization.utils import replace_parameter
from sglang.srt.layers.utils.common import set_weight_attrs
from sglang.srt.utils.aiter import use_aiter

if TYPE_CHECKING:
    from compressed_tensors.quantization import QuantizationArgs

    from sglang.srt.layers.moe.token_dispatcher import (
        CombineInput,
        StandardDispatchOutput,
    )
    from sglang.srt.layers.quantization.compressed_tensors.compressed_tensors import (
        CompressedTensorsConfig,
    )

__all__ = [
    "CompressedTensorsWNA16MoE",
    "CompressedTensorsWNA16TritonMoE",
    "CompressedTensorsWNA16DeepGemmMoE",
    "NPUCompressedTensorsW4A16Int4DynamicMoE",
]


_use_aiter = use_aiter()

if _use_aiter:
    pass


logger = logging.getLogger(__name__)

# --- s01 experiment knobs (exp/moe4-v1.2-kernels) -----------------------------
# SGLANG_HIP_MEGA_MOE_INT4_MAX_M: largest M for which the W4A16 OpenCode verify
# shapes are sent to the true-G128 SWAR sdot4 kernel instead of the 256-expert
# INT4->INT8 unpack + per-row INT8 Triton path. Default 8 keeps production.
# SGLANG_HIP_MEGA_MOE_INT4_TRUE_G128_PREFILL=1 additionally sends every larger M
# (prefill) through the same kernel in <=64-row tiles, bypassing the unpack path.
_MEGA_MOE_INT4_NATIVE_M = 64


def _mega_moe_int4_max_m() -> int:
    try:
        return int(os.environ.get("SGLANG_HIP_MEGA_MOE_INT4_MAX_M", "8"))
    except ValueError:
        return 8


def _mega_moe_int4_true_g128_prefill() -> bool:
    return os.environ.get("SGLANG_HIP_MEGA_MOE_INT4_TRUE_G128_PREFILL", "0") == "1"


def _mega_moe_int4_grouped() -> bool:
    """s02: route 9 <= M <= MAX_M through the grouped-active-expert kernel."""
    return os.environ.get("SGLANG_HIP_MEGA_MOE_INT4_GROUPED", "1") == "1"


def _mega_moe_int4_fused_w4a8() -> bool:
    """s03: route M > 64 prefill through the zero-scratch W4A8 MFMA kernel.

    ``"1"`` (default) uses the on-chip INT4->INT8 unpack MFMA path with true
    per-group activation+weight scales; ``"0"`` falls back to the legacy
    unpack-to-768-MiB-scratch + per-token Triton W8A8 path for A/B.
    """
    return os.environ.get("SGLANG_HIP_MEGA_MOE_INT4_FUSED_W4A8_PREFILL", "1") == "1"


# compressed-tensors keeps the actorder string as written, so its alias-aware
# enum equality never runs here; map the aliases to the forms compared below.
_ACTORDER_ALIASES = {"weight": "static", "dynamic": "group"}


def _normalize_actorder(actorder: str | None) -> str | None:
    if actorder is None:
        return None
    return _ACTORDER_ALIASES.get(actorder, actorder)


class GPTQMarlinState(Enum):
    REPACK = enum.auto()
    READY = enum.auto()


class CompressedTensorsWNA16MoE(CompressedTensorsMoEScheme):
    def __init__(
        self,
        quant_config: CompressedTensorsConfig,
        weight_quant: QuantizationArgs,
        num_gpu_experts: int = -1,
        scheme_format: Optional[str] = None,
    ):
        self.quant_config = quant_config
        # Per-layer scheme already resolved by get_moe_scheme(); reuse it directly
        # (mixed-precision MoE has no "Linear" config group to fall back on).
        config = weight_quant
        self.num_bits = config.num_bits
        self.packed_factor = 32 // config.num_bits
        self.strategy = config.strategy
        self.group_size = config.group_size
        self.actorder = _normalize_actorder(config.actorder)
        self.sym = config.symmetric

        effective_format = scheme_format or self.quant_config.quant_format
        if not (
            effective_format == CompressionFormat.pack_quantized.value
            and self.num_bits in WNA16_SUPPORTED_BITS
        ):
            raise ValueError(
                "For Fused MoE layers, only "
                f"{CompressionFormat.pack_quantized.value} "
                "is supported for the following bits: "
                f"{WNA16_SUPPORTED_BITS}"
            )
        self.num_gpu_experts = num_gpu_experts

    @classmethod
    def get_min_capability(cls) -> int:
        # ampere and up
        return 80

    def create_weights(
        self,
        layer: torch.nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ):
        # Will transpose the loaded weight along the
        # intermediate and hidden dim sizes. Will
        # shard for TP along the transposed dims
        extra_weight_attrs.update(
            {"is_transposed": True, "quant_method": self.strategy}
        )
        w13_weight = torch.nn.Parameter(
            torch.empty(
                num_experts,
                hidden_size // self.packed_factor,
                2 * intermediate_size_per_partition,
                dtype=torch.int32,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w13_weight_packed", w13_weight)
        set_weight_attrs(w13_weight, extra_weight_attrs)

        w2_weight = torch.nn.Parameter(
            torch.empty(
                num_experts,
                intermediate_size_per_partition // self.packed_factor,
                hidden_size,
                dtype=torch.int32,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w2_weight_packed", w2_weight)
        set_weight_attrs(w2_weight, extra_weight_attrs)

        # In the case where we have actorder/g_idx,
        # we do not partition the w2 scales
        load_full_w2 = (
            self.actorder is not None
            and self.actorder != "static"
            and self.group_size != -1
        )

        if load_full_w2:
            w2_scales_size = intermediate_size_per_partition * layer.moe_tp_size
        else:
            w2_scales_size = intermediate_size_per_partition

        self.is_k_full = (not self.actorder) or layer.moe_tp_size == 1

        if self.strategy == "channel":
            num_groups_w2 = num_groups_w13 = 1
            self.group_size = -1
        else:
            if (
                not load_full_w2
                and intermediate_size_per_partition % self.group_size != 0
            ):
                # Each rank narrows whole scale groups, so a shard that starts
                # or ends mid-group would pair its K range with the wrong scales.
                raise ValueError(
                    "Compressed-tensors WNA16 MoE needs the per-rank intermediate "
                    f"size ({intermediate_size_per_partition}) to be divisible by "
                    f"group_size ({self.group_size}). Use a tensor parallel size "
                    "that keeps whole groups per rank, or enable expert parallelism."
                )
            num_groups_w2 = w2_scales_size // self.group_size
            num_groups_w13 = hidden_size // self.group_size

        w13_scale = torch.nn.Parameter(
            torch.ones(
                num_experts,
                num_groups_w13,
                2 * intermediate_size_per_partition,
                dtype=params_dtype,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w13_weight_scale", w13_scale)
        set_weight_attrs(w13_scale, extra_weight_attrs)

        w2_scale = torch.nn.Parameter(
            torch.ones(num_experts, num_groups_w2, hidden_size, dtype=params_dtype),
            requires_grad=False,
        )
        layer.register_parameter("w2_weight_scale", w2_scale)
        set_weight_attrs(w2_scale, extra_weight_attrs)
        set_weight_attrs(w2_scale, {"load_full_w2": load_full_w2})

        w2_weight_shape = torch.nn.Parameter(
            torch.empty(num_experts, 2), requires_grad=False
        )
        layer.register_parameter("w2_weight_shape", w2_weight_shape)
        set_weight_attrs(w2_weight_shape, extra_weight_attrs)
        w13_weight_shape = torch.nn.Parameter(
            torch.empty(num_experts, 2), requires_grad=False
        )

        layer.register_parameter("w13_weight_shape", w13_weight_shape)
        set_weight_attrs(w13_weight_shape, extra_weight_attrs)

        # add zero param
        if not self.sym:
            w13_qzeros = torch.nn.Parameter(
                torch.empty(
                    num_experts,
                    num_groups_w13,
                    2 * intermediate_size_per_partition // self.packed_factor,
                    dtype=torch.int32,
                ),
                requires_grad=False,
            )
            layer.register_parameter("w13_weight_zero_point", w13_qzeros)
            set_weight_attrs(w13_qzeros, extra_weight_attrs)

            w2_qzeros = torch.nn.Parameter(
                torch.empty(
                    num_experts,
                    num_groups_w2,
                    hidden_size // self.packed_factor,
                    dtype=torch.int32,
                ),
                requires_grad=False,
            )
            layer.register_parameter("w2_weight_zero_point", w2_qzeros)
            set_weight_attrs(w2_qzeros, extra_weight_attrs)
            set_weight_attrs(w2_qzeros, {"load_full_w2": load_full_w2})

        w13_g_idx = torch.nn.Parameter(
            torch.empty(
                num_experts,
                hidden_size,
                dtype=torch.int32,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w13_weight_g_idx", w13_g_idx)
        set_weight_attrs(w13_g_idx, extra_weight_attrs)

        w2_g_idx = torch.nn.Parameter(
            torch.empty(
                num_experts,
                intermediate_size_per_partition,
                dtype=torch.int32,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w2_weight_g_idx", w2_g_idx)
        set_weight_attrs(w2_g_idx, extra_weight_attrs)

        w13_g_idx_sort_indices = torch.nn.Parameter(
            torch.empty(
                num_experts,
                hidden_size,
                dtype=torch.int32,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w13_g_idx_sort_indices", w13_g_idx_sort_indices)
        set_weight_attrs(w13_g_idx_sort_indices, extra_weight_attrs)

        w2_g_idx_sort_indices = torch.nn.Parameter(
            torch.empty(
                num_experts,
                intermediate_size_per_partition,
                dtype=torch.int32,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w2_g_idx_sort_indices", w2_g_idx_sort_indices)
        set_weight_attrs(w2_g_idx_sort_indices, extra_weight_attrs)

        layer.a13_scale = None
        layer.a2_scale = None
        layer.marlin_state = GPTQMarlinState.REPACK

        if not hasattr(layer, "_original_shapes"):
            layer._original_shapes = {}

        # Force record: these are the target GPTQ shapes for rollback.
        layer._original_shapes["w13_weight_packed"] = tuple(w13_weight.shape)
        layer._original_shapes["w2_weight_packed"] = tuple(w2_weight.shape)

        # Also record the shapes of the scales.
        layer._original_shapes["w2_weight_scale"] = tuple(w2_scale.shape)
        layer._original_shapes["w13_weight_scale"] = tuple(w13_scale.shape)

        if not self.sym:
            layer._original_shapes["w13_weight_zero_point"] = w13_qzeros.shape
            layer._original_shapes["w2_weight_zero_point"] = tuple(w2_qzeros.shape)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:

        # Skip if the layer is already converted to Marlin format to prevent double-packing.
        if getattr(layer, "is_marlin_converted", False):
            return

        if not hasattr(layer, "_original_shapes"):
            layer._original_shapes = {}

        def replace_tensor(name, new_t):
            target_attr = getattr(layer, name)

            # Only save if the key doesn't exist to prevent overwriting with Marlin shapes.
            if name not in layer._original_shapes:
                # This is a safety check; `create_weights` usually handles this already.
                layer._original_shapes[name] = tuple(target_attr.shape)

            # It is important to use resize_() here since it ensures
            # the same buffer is reused
            target_attr.resize_(new_t.shape)
            target_attr.copy_(new_t)
            del new_t

        num_experts = layer.w13_weight_g_idx.shape[0]
        device = layer.w13_weight_g_idx.device

        # when running models with grouped act order,
        # resort to g_idx values provided in checkpoint
        if self.actorder == "group":
            w13_g_idx_sort_indices = torch.empty_like(layer.w13_weight_g_idx)
            w2_g_idx_sort_indices = torch.empty_like(layer.w2_weight_g_idx)
            w13_sorted_g_idx = torch.empty_like(layer.w13_weight_g_idx)
            w2_sorted_g_idx = torch.empty_like(layer.w2_weight_g_idx)

            for e in range(num_experts):
                w13_g_idx_sort_indices[e] = torch.argsort(layer.w13_weight_g_idx[e]).to(
                    torch.int32
                )
                w2_g_idx_sort_indices[e] = torch.argsort(layer.w2_weight_g_idx[e]).to(
                    torch.int32
                )
                w13_sorted_g_idx[e] = layer.w13_weight_g_idx[e][
                    w13_g_idx_sort_indices[e]
                ]
                w2_sorted_g_idx[e] = layer.w2_weight_g_idx[e][w2_g_idx_sort_indices[e]]

            replace_parameter(layer, "w13_weight_g_idx", w13_sorted_g_idx)
            replace_parameter(layer, "w2_weight_g_idx", w2_sorted_g_idx)
            replace_parameter(layer, "w13_g_idx_sort_indices", w13_g_idx_sort_indices)
            replace_parameter(layer, "w2_g_idx_sort_indices", w2_g_idx_sort_indices)

        else:
            layer.w13_weight_g_idx = torch.nn.Parameter(
                torch.empty((num_experts, 0), dtype=torch.int32, device=device),
                requires_grad=False,
            )
            layer.w2_weight_g_idx = torch.nn.Parameter(
                torch.empty((num_experts, 0), dtype=torch.int32, device=device),
                requires_grad=False,
            )
            layer.w13_g_idx_sort_indices = torch.nn.Parameter(
                torch.empty((num_experts, 0), dtype=torch.int32, device=device),
                requires_grad=False,
            )
            layer.w2_g_idx_sort_indices = torch.nn.Parameter(
                torch.empty((num_experts, 0), dtype=torch.int32, device=device),
                requires_grad=False,
            )

        marlin_w13_qweight = gptq_marlin_moe_repack(
            layer.w13_weight_packed,
            layer.w13_g_idx_sort_indices,
            layer.w13_weight_packed.shape[1] * self.packed_factor,
            layer.w13_weight_packed.shape[2],
            self.num_bits,
        )
        replace_tensor("w13_weight_packed", marlin_w13_qweight)
        marlin_w2_qweight = gptq_marlin_moe_repack(
            layer.w2_weight_packed,
            layer.w2_g_idx_sort_indices,
            layer.w2_weight_packed.shape[1] * self.packed_factor,
            layer.w2_weight_packed.shape[2],
            self.num_bits,
        )
        replace_tensor("w2_weight_packed", marlin_w2_qweight)
        # Repack scales
        marlin_w13_scales = marlin_moe_permute_scales(
            layer.w13_weight_scale,
            layer.w13_weight_packed.shape[2],
            layer.w13_weight_scale.shape[2],
            self.group_size,
        )
        replace_tensor("w13_weight_scale", marlin_w13_scales)

        marlin_w2_scales = marlin_moe_permute_scales(
            layer.w2_weight_scale,
            layer.w2_weight_scale.shape[1]
            * (self.group_size if self.group_size != -1 else self.packed_factor),
            layer.w2_weight_scale.shape[2],
            self.group_size,
        )
        replace_tensor("w2_weight_scale", marlin_w2_scales)

        # Repack zero
        if not self.sym:
            marlin_w13_zp = moe_awq_to_marlin_zero_points(
                layer.w13_weight_zero_point,
                size_k=layer.w13_weight_zero_point.shape[1],
                size_n=layer.w13_weight_zero_point.shape[2] * self.packed_factor,
                num_bits=self.num_bits,
            )
            replace_tensor("w13_weight_zero_point", marlin_w13_zp)

            marlin_w2_zp = moe_awq_to_marlin_zero_points(
                layer.w2_weight_zero_point,
                size_k=layer.w2_weight_zero_point.shape[1],
                size_n=layer.w2_weight_zero_point.shape[2] * self.packed_factor,
                num_bits=self.num_bits,
            )
            replace_tensor("w2_weight_zero_point", marlin_w2_zp)

        layer.workspace = marlin_make_workspace(layer.w13_weight_packed.device, 4)
        layer.is_marlin_converted = True

    def restore_weights_before_loading(self, layer: torch.nn.Module):
        """Forcibly resize parameters back to their original shapes (e.g., GPTQ format) before loading weights."""

        if not hasattr(layer, "_original_shapes"):
            return

        for name, orig_shape in layer._original_shapes.items():
            param = getattr(layer, name, None)

            if param is not None and param.shape != orig_shape:
                param.resize_(orig_shape)

        layer.is_marlin_converted = False

    def create_moe_runner(
        self, layer: torch.nn.Module, moe_runner_config: MoeRunnerConfig
    ):
        self.moe_runner_config = moe_runner_config
        self.runner = MoeRunner(MoeRunnerBackend.MARLIN, moe_runner_config)

    def get_marlin_quant_info(self, layer):
        from sglang.srt.layers.moe.moe_runner.marlin import MarlinMoeQuantInfo

        return MarlinMoeQuantInfo(
            w13_qweight=layer.w13_weight_packed,
            w2_qweight=layer.w2_weight_packed,
            w13_scales=layer.w13_weight_scale,
            w2_scales=layer.w2_weight_scale,
            w13_g_idx_sort_indices=getattr(layer, "w13_g_idx_sort_indices", None),
            w2_g_idx_sort_indices=getattr(layer, "w2_g_idx_sort_indices", None),
            weight_bits=self.num_bits,
            w13_g_idx=getattr(layer, "w13_weight_g_idx", None),
            w2_g_idx=getattr(layer, "w2_weight_g_idx", None),
            is_k_full=self.is_k_full,
            w13_qzeros=layer.w13_weight_zero_point if not self.sym else None,
            w2_qzeros=layer.w2_weight_zero_point if not self.sym else None,
        )

    def apply_weights(
        self,
        layer: torch.nn.Module,
        dispatch_output: StandardDispatchOutput,
    ) -> CombineInput:
        from sglang.srt.layers.moe.fused_moe_triton.fused_marlin_moe import (
            fused_marlin_moe,
        )
        from sglang.srt.layers.moe.token_dispatcher import StandardCombineInput

        activation = self.moe_runner_config.activation
        assert self.moe_runner_config.is_gated and activation in (
            "silu",
            "gelu",
            "gelu_tanh",
        ), f"Only gated SiLU and GELU activations are supported, got {activation}."

        x = dispatch_output.hidden_states
        topk_output = dispatch_output.topk_output

        topk_weights, topk_ids, router_logits = topk_output

        # Get expert_map for EP support
        expert_map = None
        global_num_experts = -1
        if hasattr(layer, "dispatcher") and hasattr(
            layer.dispatcher, "local_expert_mapping"
        ):
            expert_map = layer.dispatcher.local_expert_mapping
            if expert_map is not None:
                global_num_experts = self.moe_runner_config.num_experts

        output = fused_marlin_moe(
            x,
            layer.w13_weight_packed,
            layer.w2_weight_packed,
            layer.w13_weight_scale,
            layer.w2_weight_scale,
            router_logits,
            topk_weights,
            topk_ids,
            global_num_experts=global_num_experts,
            expert_map=expert_map,
            g_idx1=layer.w13_weight_g_idx,
            g_idx2=layer.w2_weight_g_idx,
            sort_indices1=layer.w13_g_idx_sort_indices,
            sort_indices2=layer.w2_g_idx_sort_indices,
            w1_zeros=layer.w13_weight_zero_point if not self.sym else None,
            w2_zeros=layer.w2_weight_zero_point if not self.sym else None,
            num_bits=self.num_bits,
            is_k_full=self.is_k_full,
            routed_scaling_factor=self.moe_runner_config.routed_scaling_factor,
            clamp_limit=self.moe_runner_config.swiglu_limit,
            activation=activation,
            workspace=layer.workspace,
            apply_router_weight_on_input=(
                self.moe_runner_config.apply_router_weight_on_input
            ),
        )
        return StandardCombineInput(hidden_states=output)


class CompressedTensorsWNA16TritonMoE(CompressedTensorsWNA16MoE):
    """W4A16 MoE method using Triton kernels instead of Marlin.

    Inherits weight creation from CompressedTensorsWNA16MoE but converts
    weights to the uint8-packed format expected by the Triton fused MoE kernel
    instead of the Marlin-specific format.
    """

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        if getattr(layer, "is_triton_converted", False):
            return

        # Convert w13 weights: [E, K//8, N] int32 -> [E, N, K//2] uint8
        w13 = layer.w13_weight_packed.data
        w13 = w13.transpose(1, 2).contiguous().view(torch.uint8)
        layer.w13_weight_packed = torch.nn.Parameter(w13, requires_grad=False)

        # Convert w2 weights: [E, K//8, N] int32 -> [E, N, K//2] uint8
        w2 = layer.w2_weight_packed.data
        w2 = w2.transpose(1, 2).contiguous().view(torch.uint8)
        layer.w2_weight_packed = torch.nn.Parameter(w2, requires_grad=False)

        # Convert w13 scales: [E, K//group_size, N] -> [E, N, K//group_size]
        w13_scale = layer.w13_weight_scale.data
        w13_scale = w13_scale.transpose(1, 2).contiguous()
        layer.w13_weight_scale = torch.nn.Parameter(w13_scale, requires_grad=False)

        # Convert w2 scales: [E, K//group_size, N] -> [E, N, K//group_size]
        w2_scale = layer.w2_weight_scale.data
        w2_scale = w2_scale.transpose(1, 2).contiguous()
        layer.w2_weight_scale = torch.nn.Parameter(w2_scale, requires_grad=False)

        layer.is_triton_converted = True

    def create_moe_runner(
        self, layer: torch.nn.Module, moe_runner_config: MoeRunnerConfig
    ):
        self.moe_runner_config = moe_runner_config
        self.runner = MoeRunner(MoeRunnerBackend.TRITON, moe_runner_config)

    def get_triton_quant_info(self, layer):
        from sglang.srt.layers.moe.moe_runner.triton import TritonMoeQuantInfo

        return TritonMoeQuantInfo(
            w13_weight=layer.w13_weight_packed,
            w2_weight=layer.w2_weight_packed,
            use_int4_w4a16=True,
            w13_scale=layer.w13_weight_scale,
            w2_scale=layer.w2_weight_scale,
            block_shape=[0, self.group_size],
        )

    def apply_weights(
        self,
        layer: torch.nn.Module,
        dispatch_output: StandardDispatchOutput,
    ) -> CombineInput:
        assert self.moe_runner_config.activation == "silu", (
            "Only SiLU activation is supported."
        )
        from sglang.srt.environ import envs
        from sglang.srt.utils import is_hip

        cfg = self.moe_runner_config
        x = dispatch_output.hidden_states
        topk_out = dispatch_output.topk_output
        if (
            is_hip()
            and envs.SGLANG_HIP_MEGA_MOE_INT4.get()
            and self.sym
            and self.group_size in (128, 64, 32)
            and x.is_cuda
            and x.dtype == torch.bfloat16
            and x.dim() == 2
            and x.shape[0] >= 1
            and x.is_contiguous()
            and x.shape[1] == 2048
            and layer.w2_weight_packed.shape[2] == 256
            and cfg.is_gated
            and not cfg.no_combine
            and not cfg.apply_router_weight_on_input
            and (cfg.routed_scaling_factor is None or cfg.routed_scaling_factor == 1.0)
            and cfg.num_experts is not None
            and cfg.num_experts == cfg.num_local_experts
            and cfg.gemm1_alpha is None
            and cfg.gemm1_clamp_limit is None
            and cfg.swiglu_limit is None
        ):
            from sglang.kernels.ops.moe.mega_moe_hip import (
                hip_grouped_moe_int4_forward,
                hip_mega_moe_int4_forward,
                hip_unpack_int4_g128_to_i8_scratch,
                w4a8_prefill_moe_forward,
            )
            from sglang.srt.layers.moe.token_dispatcher.standard import (
                StandardCombineInput,
            )

            # s02: grouped-active-expert kernel for 9..min(64, MAX_M) rows (and M<=64 for GS=64/32).
            _grouped_cap = min(64, max(8, _mega_moe_int4_max_m()))
            if (
                (_mega_moe_int4_grouped() and 8 < x.shape[0] <= _grouped_cap)
                or (self.group_size != 128 and x.shape[0] <= _grouped_cap)
            ):
                out = hip_grouped_moe_int4_forward(
                    x,
                    layer.w13_weight_packed,
                    layer.w13_weight_scale,
                    layer.w2_weight_packed,
                    layer.w2_weight_scale,
                    topk_out.topk_ids.contiguous(),
                    topk_out.topk_weights.contiguous(),
                    self.group_size,
                    inplace=cfg.inplace,
                )
                return StandardCombineInput(hidden_states=out)

            if self.group_size == 128 and x.shape[0] <= max(8, _mega_moe_int4_max_m()):
                out = hip_mega_moe_int4_forward(
                    x,
                    layer.w13_weight_packed,
                    layer.w13_weight_scale,
                    layer.w2_weight_packed,
                    layer.w2_weight_scale,
                    topk_out.topk_ids.contiguous(),
                    topk_out.topk_weights.contiguous(),
                    inplace=cfg.inplace,
                )
                return StandardCombineInput(hidden_states=out)

            # s01: true-G128 prefill (rows are independent, so >=64-row tiles are
            # bit-identical to one call) instead of the per-row INT8 collapse.
            if _mega_moe_int4_true_g128_prefill():
                step = _MEGA_MOE_INT4_NATIVE_M
                pieces = []
                for s0 in range(0, x.shape[0], step):
                    if _mega_moe_int4_grouped() or self.group_size != 128:
                        pieces.append(
                            hip_grouped_moe_int4_forward(
                                x[s0 : s0 + step],
                                layer.w13_weight_packed,
                                layer.w13_weight_scale,
                                layer.w2_weight_packed,
                                layer.w2_weight_scale,
                                topk_out.topk_ids[s0 : s0 + step].contiguous(),
                                topk_out.topk_weights[s0 : s0 + step].contiguous(),
                                self.group_size,
                                inplace=False,
                            )
                        )
                        continue
                    pieces.append(
                        hip_mega_moe_int4_forward(
                            x[s0 : s0 + step],
                            layer.w13_weight_packed,
                            layer.w13_weight_scale,
                            layer.w2_weight_packed,
                            layer.w2_weight_scale,
                            topk_out.topk_ids[s0 : s0 + step].contiguous(),
                            topk_out.topk_weights[s0 : s0 + step].contiguous(),
                            inplace=False,
                        )
                    )
                out = pieces[0] if len(pieces) == 1 else torch.cat(pieces, dim=0)
                return StandardCombineInput(hidden_states=out)

            # s03: zero-scratch W4A8 on-chip unpack + INT8 MFMA for M > 64 prefill,
            # keeping true per-group activation AND weight scales (the `-41%` PPL win
            # from s01) while never materialising the 768 MiB unpack scratch.
            if _mega_moe_int4_fused_w4a8():
                out = w4a8_prefill_moe_forward(
                    x,
                    layer.w13_weight_packed,
                    layer.w13_weight_scale,
                    layer.w2_weight_packed,
                    layer.w2_weight_scale,
                    topk_out.topk_ids.contiguous(),
                    topk_out.topk_weights.contiguous(),
                    self.group_size,
                    inplace=cfg.inplace,
                )
                return StandardCombineInput(hidden_states=out)

            # Prefill (M > 8): unpack G128 INT4 -> per-channel INT8 into shared 512MB scratch
            # and run our tuned R2 tl.int32 AGPR 181-TOPS INT8 MFMA MoE (2.5x faster than W4A16)!
            from sglang.srt.layers.moe.moe_runner.triton import TritonMoeQuantInfo

            # Note: unpack w1 & w2 into separate scratch slices (w1=512MB, w2=256MB -> 768MB total shared across all 40 layers!)
            assert self.group_size == 128, "INT4->INT8 unpack path is G128-only"
            w1_i8, w1_rs = hip_unpack_int4_g128_to_i8_scratch(
                layer.w13_weight_packed, layer.w13_weight_scale, "w1_prefill"
            )
            w2_i8, w2_rs = hip_unpack_int4_g128_to_i8_scratch(
                layer.w2_weight_packed, layer.w2_weight_scale, "w2_prefill"
            )
            quant_info = TritonMoeQuantInfo(
                w13_weight=w1_i8,
                w2_weight=w2_i8,
                use_int8_w8a8=True,
                per_channel_quant=True,
                w13_scale=w1_rs,
                w2_scale=w2_rs,
            )
            return self.runner.run(dispatch_output, quant_info)

        quant_info = self.get_triton_quant_info(layer)
        return self.runner.run(dispatch_output, quant_info)


class CompressedTensorsWNA16DeepGemmMoE(CompressedTensorsWNA16MoE):
    """W4A16 MoE implementation backed by SAIL DeepGEMM kernels."""

    def __init__(
        self,
        quant_config: CompressedTensorsConfig,
        weight_quant: QuantizationArgs,
        num_gpu_experts: int = -1,
    ):
        super().__init__(quant_config, weight_quant, num_gpu_experts)
        # ``get_deep_gemm_quant_info`` forwards only the packed weights and
        # scales -- no zero points, g_idx or sort indices -- so anything but a
        # symmetric, non-act-order checkpoint would quietly compute the wrong
        # product. The scheme selector already filters these out; this is the
        # backstop for a direct construction.
        if not self.sym or self.actorder:
            raise ValueError(
                "SAIL DeepGEMM W4A16 MoE only supports symmetric INT4 with no "
                "act-order."
            )

    def create_moe_runner(
        self, layer: torch.nn.Module, moe_runner_config: MoeRunnerConfig
    ):
        self.moe_runner_config = moe_runner_config
        self.runner = MoeRunner(MoeRunnerBackend.DEEP_GEMM, moe_runner_config)

    def get_deep_gemm_quant_info(self, layer):
        from sglang.srt.layers.moe.moe_runner.deep_gemm import DeepGemmMoeQuantInfo

        return DeepGemmMoeQuantInfo(
            w13_weight=layer.w13_weight_packed,
            w2_weight=layer.w2_weight_packed,
            use_int4_w4a16=True,
            w13_scale=layer.w13_weight_scale,
            w2_scale=layer.w2_weight_scale,
            block_shape=[0, self.group_size],
        )

    def apply_weights(
        self,
        layer: torch.nn.Module,
        dispatch_output: StandardDispatchOutput,
    ) -> CombineInput:
        assert self.moe_runner_config.activation in (
            "silu",
            "situ",
        ), "SAIL W4A16 DeepGEMM MoE only supports SiLU and SiTU."

        quant_info = self.get_deep_gemm_quant_info(layer)
        return self.runner.run(dispatch_output, quant_info)


class NPUCompressedTensorsW4A16Int4DynamicMoE(CompressedTensorsMoEScheme):
    def __init__(self, quantization_config) -> None:
        self.pack_factor = 8  # weight dtype is int4,  but use int32 to create
        target = (
            "MoEGMM" if "MoEGMM" in quantization_config.target_scheme_map else "Linear"
        )
        if target in quantization_config.target_scheme_map:
            self.group_size = quantization_config.target_scheme_map[target][
                "weights"
            ].group_size
        else:
            self.group_size = 128

        self.w13_kernel = NPUWNA16Int4MoEMethod()
        self.w2_kernel = NPUWNA16Int4MoEMethod()

    # TODO: See if we can merge this method's logic
    # with CompressedTensorsWNA16MoE. Need more models and tests.
    # @OrangeRedeng @TamirBaydasov
    def create_weights(
        self,
        layer: torch.nn.Module,
        num_experts: int,
        hidden_size: int,
        intermediate_size_per_partition: int,
        params_dtype: torch.dtype,
        **extra_weight_attrs,
    ) -> None:
        from sglang.srt.layers.moe.fused_moe_triton import FusedMoeWeightScaleSupported

        self.num_experts = num_experts
        if (
            extra_weight_attrs.get(
                "moe_intermediate_size", intermediate_size_per_partition
            )
            // intermediate_size_per_partition
            > 1
        ):
            quant_method = FusedMoeWeightScaleSupported.GROUP.value
        else:
            quant_method = FusedMoeWeightScaleSupported.CHANNEL.value
        extra_weight_attrs.update({"quant_method": quant_method})
        # weight
        w13_weight = torch.nn.Parameter(
            torch.empty(
                num_experts,
                2 * intermediate_size_per_partition,
                hidden_size // self.pack_factor,
                dtype=torch.int32,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w13_weight", w13_weight)
        set_weight_attrs(w13_weight, extra_weight_attrs)
        w2_weight = torch.nn.Parameter(
            torch.empty(
                num_experts,
                hidden_size,
                intermediate_size_per_partition // self.pack_factor,
                dtype=torch.int32,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w2_weight", w2_weight)
        set_weight_attrs(w2_weight, extra_weight_attrs)

        # scale
        weight_scale_dtype = torch.bfloat16
        w13_weight_scale = torch.nn.Parameter(
            torch.empty(
                num_experts,
                2 * intermediate_size_per_partition,
                hidden_size // self.group_size,
                dtype=weight_scale_dtype,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w13_weight_scale", w13_weight_scale)
        set_weight_attrs(w13_weight_scale, extra_weight_attrs)
        w2_weight_scale = torch.nn.Parameter(
            torch.empty(
                num_experts,
                hidden_size,
                intermediate_size_per_partition // self.group_size,
                dtype=weight_scale_dtype,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w2_weight_scale", w2_weight_scale)
        set_weight_attrs(w2_weight_scale, extra_weight_attrs)

        # offset
        w13_weight_offset = torch.nn.Parameter(
            torch.zeros(
                num_experts,
                2 * intermediate_size_per_partition,
                hidden_size // self.group_size,
                dtype=weight_scale_dtype,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w13_weight_offset", w13_weight_offset)
        set_weight_attrs(w13_weight_offset, extra_weight_attrs)

        w2_weight_offset = torch.nn.Parameter(
            torch.zeros(
                num_experts,
                hidden_size,
                intermediate_size_per_partition // self.group_size,
                dtype=weight_scale_dtype,
            ),
            requires_grad=False,
        )
        layer.register_parameter("w2_weight_offset", w2_weight_offset)
        set_weight_attrs(w2_weight_offset, extra_weight_attrs)

        w13_weight_shape = torch.nn.Parameter(
            torch.empty(num_experts, 2), requires_grad=False
        )
        layer.register_parameter("w13_weight_shape", w13_weight_shape)
        set_weight_attrs(w13_weight_shape, extra_weight_attrs)

        w2_weight_shape = torch.nn.Parameter(
            torch.empty(num_experts, 2), requires_grad=False
        )
        layer.register_parameter("w2_weight_shape", w2_weight_shape)
        set_weight_attrs(w2_weight_shape, extra_weight_attrs)

    def process_weights_after_loading(self, layer: torch.nn.Module) -> None:
        self.w13_kernel.process_weights_after_loading(layer, "w13")
        self.w2_kernel.process_weights_after_loading(layer, "w2")

    def create_moe_runner(
        self, layer: torch.nn.Module, moe_runner_config: MoeRunnerConfig
    ):
        layer.w13_kernel = self.w13_kernel
        layer.w2_kernel = self.w2_kernel
        moe_runner_config.layer = layer
        self.moe_runner_config = moe_runner_config
        backend = get_moe_runner_backend()
        if backend.is_auto():
            backend = MoeRunnerBackend.ASCEND
        self.runner = MoeRunner(backend, moe_runner_config)

    def apply_weights(
        self,
        layer: torch.nn.Module,
        dispatch_output: StandardDispatchOutput,
    ) -> CombineInput:
        from sglang.srt.layers.moe.moe_runner.ascend import AscendQuantInfo

        quant_info = AscendQuantInfo(
            w13_weight=layer.w13_weight,
            w2_weight=layer.w2_weight,
            w13_weight_scale=layer.w13_weight_scale,
            w2_weight_scale=layer.w2_weight_scale,
            w13_weight_offset=layer.w13_weight_offset,
            w2_weight_offset=layer.w2_weight_offset,
            w13_weight_bias=getattr(layer, "w13_weight_bias", None),
            w2_weight_bias=getattr(layer, "w2_weight_bias", None),
            w13_scale_bias=getattr(layer, "w13_scale_bias", None),
            w2_scale_bias=getattr(layer, "w2_scale_bias", None),
        )
        return self.runner.run(dispatch_output, quant_info)

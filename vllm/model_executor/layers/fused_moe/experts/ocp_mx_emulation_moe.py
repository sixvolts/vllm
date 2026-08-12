# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""
OCP MX quantization emulation for MoE.

This file implements OCP MX (MXFP4/MXFP6) emulation for MoE in case the
hardware used does not natively support OCP MX MoE.

Weights are dequantized on the fly during each forward, we fall back to calling
`TritonExperts` using BF16, and fake OCP MX quantize-dequantize
is applied on activations via `moe_kernel_quantize_input`.
"""

import os

import torch

import vllm.model_executor.layers.fused_moe.modular_kernel as mk
from vllm.logger import init_logger
from vllm.model_executor.layers.fused_moe.activation import MoEActivation
from vllm.model_executor.layers.fused_moe.config import (
    FusedMoEConfig,
    FusedMoEQuantConfig,
)
from vllm.model_executor.layers.fused_moe.experts.triton_moe import TritonExperts
from vllm.model_executor.layers.quantization.utils.mxfp4_utils import dequant_mxfp4
from vllm.model_executor.layers.quantization.utils.mxfp6_utils import dequant_mxfp6
from vllm.model_executor.layers.quantization.utils.ocp_mx_utils import (
    OCP_MX_Scheme,
)
from vllm.platforms import current_platform

logger = init_logger(__name__)


class OCP_MXQuantizationEmulationTritonExperts(TritonExperts):
    """
    Extension of TritonExperts to support emulated OCP MX MoE experts.

    It may be used for OCP MX (MXFP4/MXFP6) models when the device does not
    have native support for these dtypes.
    """

    def __init__(
        self,
        moe_config: FusedMoEConfig,
        quant_config: FusedMoEQuantConfig,
    ):
        super().__init__(moe_config, quant_config)
        logger.warning_once(
            "Using OCP_MXQuantizationEmulationTritonExperts MOE backend. This"
            " will dequantize weights on the fly and may be slower than native"
            " quantized MOE. Consider using a device with native OCP MX"
            " quantization support for better performance."
        )

        self.ocp_mx_scheme = quant_config.ocp_mx_scheme
        assert self.ocp_mx_scheme is not None, (
            "ocp_mx_scheme must be set in quant_config for"
            " OCP_MXQuantizationEmulationTritonExperts"
        )

        # `TritonExperts.apply` expects pre-dequantized weights,
        # which we handle in `apply` below.
        self.w1_scale_val = self.quant_config.w1_scale
        self.w2_scale_val = self.quant_config.w2_scale

        self.quant_config._w1.scale = None
        self.quant_config._w2.scale = None

        self.quantization_emulation = True

        # gfx908: prefer the fused MXFP4 kernel (reads 4-bit weights directly,
        # in-register dequant) over the emulation's dequant-to-bf16 path.
        from vllm.platforms.rocm import on_gfx908

        self._use_fused_gfx9 = (
            on_gfx908() and os.getenv("INKLING_FUSED_MOE", "1") == "1"
        )
        self._fused_logged = False

        if self.ocp_mx_scheme in {
            OCP_MX_Scheme.w_mxfp4_a_mxfp4,
        }:
            # Weight has to be dequantized for mxfp4 emulation.
            self._quant_dtype = "mxfp4"
        elif self.ocp_mx_scheme in [
            OCP_MX_Scheme.w_mxfp4_a_mxfp6_e3m2,
            OCP_MX_Scheme.w_mxfp4_a_mxfp6_e2m3,
            OCP_MX_Scheme.w_mxfp6_e3m2_a_mxfp6_e3m2,
            OCP_MX_Scheme.w_mxfp6_e2m3_a_mxfp6_e2m3,
        ]:
            self._quant_dtype = "mxfp6"
        elif self.ocp_mx_scheme in [
            OCP_MX_Scheme.w_mxfp4_a_fp8,
            OCP_MX_Scheme.w_mxfp6_e3m2_a_fp8,
        ]:
            self._quant_dtype = current_platform.fp8_dtype()

    @property
    def quant_dtype(self) -> torch.dtype | str | None:
        return self._quant_dtype

    @property
    def expects_unquantized_inputs(self) -> bool:
        return True

    @staticmethod
    def _supports_quant_scheme(
        weight_key,
        activation_key,
    ) -> bool:
        # This class is used for emulation only - the oracle selects it
        # directly rather than via quant scheme matching.
        return True

    def _dequantize_weights(
        self,
        w: torch.Tensor,
        w_scale: torch.Tensor,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Dequantize weights based on the OCP MX scheme."""
        if self.ocp_mx_scheme.startswith("w_mxfp4"):  # type: ignore[union-attr]
            return dequant_mxfp4(w, w_scale, dtype)
        elif self.ocp_mx_scheme.startswith("w_mxfp6_e3m2"):  # type: ignore[union-attr]
            return dequant_mxfp6(w, w_scale, quant_dtype="fp6_e3m2", float_dtype=dtype)
        elif self.ocp_mx_scheme.startswith("w_mxfp6_e2m3"):  # type: ignore[union-attr]
            return dequant_mxfp6(w, w_scale, quant_dtype="fp6_e2m3", float_dtype=dtype)
        else:
            raise NotImplementedError(f"Unsupported ocp_mx_scheme={self.ocp_mx_scheme}")

    def _dequantize_active(
        self,
        w: torch.Tensor,
        w_scale: torch.Tensor,
        topk_ids: torch.Tensor,
        expert_map: torch.Tensor | None,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Dequantize only the experts routed this forward.

        Decode routes only a few of the (often 256) experts, but dequantizing
        every expert to bf16 in HBM each forward is the dominant decode cost
        (~32x waste for top-8-of-256). We dequant only the active experts into a
        full-size buffer; inactive rows are never read by the fused MoE kernel,
        so routing (topk_ids/expert_map/metadata) is untouched and results are
        numerically identical. Prefill activates ~all experts, so it naturally
        falls back to the full dequant.
        """
        num_experts = w.shape[0]
        # Prefill/large batches route through ~all experts; the gather+unique
        # would just add overhead. Only take the active path when there are
        # fewer routing slots than experts (decode / small batches).
        if topk_ids.numel() >= num_experts:
            return self._dequantize_weights(w, w_scale, dtype)
        local_ids = topk_ids if expert_map is None else expert_map[topk_ids]
        active = torch.unique(local_ids)
        active = active[(active >= 0) & (active < num_experts)]
        if active.numel() == 0 or active.numel() >= num_experts:
            return self._dequantize_weights(w, w_scale, dtype)
        dq = self._dequantize_weights(
            w[active],
            w_scale[active] if w_scale is not None else w_scale,
            dtype,
        )
        full = dq.new_empty((num_experts, *dq.shape[1:]))
        full[active] = dq
        return full

    def apply(
        self,
        output: torch.Tensor,
        hidden_states: torch.Tensor,
        w1: torch.Tensor,
        w2: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        activation: MoEActivation,
        global_num_experts: int,
        expert_map: torch.Tensor | None,
        a1q_scale: torch.Tensor | None,
        a2_scale: torch.Tensor | None,
        workspace13: torch.Tensor,
        workspace2: torch.Tensor,
        expert_tokens_meta: mk.ExpertTokensMetadata | None,
        apply_router_weight_on_input: bool,
    ):
        """
        Apply emulated quantized MoE computation.

        This dequantizes the weights on the fly and calls TritonExperts.apply
        with activation quantization support.
        """
        assert w1.dtype == torch.uint8
        assert w2.dtype == torch.uint8

        # gfx908 fast path: fused MXFP4 grouped MoE (reads 4-bit weights
        # directly). Falls back to the emulation dequant path on any mismatch
        # so correctness is never at risk.
        # The fused kernel re-dequantizes weights per token-block: a big win for
        # decode (small M, memory-bound) but wasteful at prefill (large M), where
        # the emulation's dequant-once + bf16 GEMM amortizes better. Gate on M.
        _fused_max_m = int(os.getenv("INKLING_FUSED_MOE_MAX_M", "64"))
        if (
            self._use_fused_gfx9
            and hidden_states.shape[0] <= _fused_max_m
            and expert_map is None
            and not apply_router_weight_on_input
            and activation == MoEActivation.SILU
            and self.ocp_mx_scheme is not None
            and str(self.ocp_mx_scheme).startswith("w_mxfp4")
        ):
            try:
                from vllm.model_executor.layers.fused_moe.experts.inkling_mxfp4_moe import (  # noqa: E501
                    fused_mxfp4_moe,
                )

                fused_mxfp4_moe(
                    hidden_states,
                    w1,
                    self.w1_scale_val,
                    w2,
                    self.w2_scale_val,
                    topk_ids,
                    topk_weights,
                    output,
                )
                if not self._fused_logged:
                    logger.info(
                        "Inkling gfx908 fused MXFP4 MoE kernel active "
                        "(w13 %s scale %s, w2 %s scale %s).",
                        tuple(w1.shape), tuple(self.w1_scale_val.shape),
                        tuple(w2.shape), tuple(self.w2_scale_val.shape),
                    )
                    self._fused_logged = True
                return
            except Exception as exc:  # noqa: BLE001
                if not self._fused_logged:
                    logger.warning(
                        "Fused MXFP4 MoE unavailable (%s); using emulation.",
                        exc,
                    )
                    self._fused_logged = True

        # Dequantize w1 and w2 from packed OCP MX format to bf16/fp16.
        # Only the experts routed this forward are dequantized (the rest are
        # never read), which removes the dominant decode-time dequant cost.
        w1_dequant = self._dequantize_active(
            w1, self.w1_scale_val, topk_ids, expert_map, hidden_states.dtype
        )
        w2_dequant = self._dequantize_active(
            w2, self.w2_scale_val, topk_ids, expert_map, hidden_states.dtype
        )

        # Activation quantization/dequantization is deferred to
        # `moe_kernel_quantize_input` in TritonExperts.apply.
        super().apply(
            output=output,
            hidden_states=hidden_states,
            w1=w1_dequant,
            w2=w2_dequant,
            topk_weights=topk_weights,
            topk_ids=topk_ids,
            activation=activation,
            global_num_experts=global_num_experts,
            expert_map=expert_map,
            a1q_scale=None,
            a2_scale=None,
            workspace13=workspace13,
            workspace2=workspace2,
            expert_tokens_meta=expert_tokens_meta,
            apply_router_weight_on_input=apply_router_weight_on_input,
        )

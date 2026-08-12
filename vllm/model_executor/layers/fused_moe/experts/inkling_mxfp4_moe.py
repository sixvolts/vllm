# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Fused MXFP4-weight / bf16-activation grouped MoE for AMD gfx908 (CDNA1).

gfx908 has no native FP4/FP8; the OCP emulation path dequantizes every expert
to bf16 in HBM each forward, which dominates decode. This kernel instead reads
the packed 4-bit expert weights directly, unpacks e2m1 + applies the e8m0
group scale (group 32) in-register, and runs the grouped GEMM with bf16 MFMA
(BLOCK_M>=16). Only routed experts are touched. Validated numerically against a
torch dequant reference (max_rel_err ~1e-3, bf16).
"""
from __future__ import annotations

import torch

from vllm.model_executor.layers.fused_moe.moe_align_block_size import (
    moe_align_block_size,
)
from vllm.triton_utils import tl, triton

_BM = 16  # fixed: matches moe_align padding + MFMA min M; only BN/BK autotuned


def _cfgs():
    out = []
    for bn, bk, w, s in [
        (64, 64, 4, 2), (64, 128, 4, 2), (64, 256, 4, 2),
        (128, 64, 4, 2), (128, 128, 8, 2), (128, 256, 8, 2),
        (256, 64, 8, 2), (256, 128, 8, 2), (256, 128, 8, 3),
    ]:
        out.append(
            triton.Config(
                {"BM": _BM, "BN": bn, "BK": bk}, num_warps=w, num_stages=s
            )
        )
    return out


@triton.autotune(configs=_cfgs(), key=["N", "K"])
@triton.jit
def _moe_mxfp4_kernel(
    a_ptr, bp_ptr, bs_ptr, c_ptr, tw_ptr,
    sorted_ids_ptr, expert_ids_ptr, num_valid_ptr,
    N, K, EM, n_valid_tok,
    sa_m, sa_k, sbe, sbn, sbk, sse, ssn, ssk, sc_m, sc_n,
    ROW_DIV: tl.constexpr, MUL_W: tl.constexpr, SILU: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    if pid_m * BM >= tl.load(num_valid_ptr):
        return
    offm = pid_m * BM + tl.arange(0, BM)
    tok = tl.load(sorted_ids_ptr + offm, mask=offm < EM, other=n_valid_tok)
    tmask = tok < n_valid_tok
    e = tl.load(expert_ids_ptr + pid_m)
    offn = pid_n * BN + tl.arange(0, BN)   # gate cols (SILU) or output cols
    offk = tl.arange(0, BK)
    arow = tok // ROW_DIV
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    acc_up = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        kk = k0 + offk
        a = tl.load(
            a_ptr + arow[:, None] * sa_m + kk[None, :] * sa_k,
            mask=tmask[:, None] & (kk[None, :] < K), other=0.0,
        ).to(tl.bfloat16)
        b = _load_w(bp_ptr, bs_ptr, e, offn, kk, sbe, sbn, sbk, sse, ssn, ssk, N, K)
        acc += tl.dot(a, tl.trans(b))
        if SILU:
            # up weights are the second half of the fused gate|up stack: rows N..2N
            bu = _load_w(bp_ptr, bs_ptr, e, offn + N, kk, sbe, sbn, sbk,
                         sse, ssn, ssk, 2 * N, K)
            acc_up += tl.dot(a, tl.trans(bu))
    if SILU:
        acc = (acc * tl.sigmoid(acc)) * acc_up      # silu(gate) * up
    if MUL_W:
        acc = acc * tl.load(tw_ptr + tok, mask=tmask, other=0.0)[:, None]
    tl.store(
        c_ptr + tok[:, None] * sc_m + offn[None, :] * sc_n, acc,
        mask=tmask[:, None] & (offn[None, :] < N),
    )


@triton.jit
def _load_w(bp_ptr, bs_ptr, e, rows, kk, sbe, sbn, sbk, sse, ssn, ssk, N, K):
    """Load + in-register dequant of packed mxfp4 weight rows -> [BN, BK] f32."""
    byte = tl.load(
        bp_ptr + e * sbe + rows[:, None] * sbn + (kk[None, :] // 2) * sbk,
        mask=(rows[:, None] < N) & (kk[None, :] < K), other=0,
    ).to(tl.int32)
    nib = tl.where((kk % 2)[None, :] == 1, (byte >> 4) & 0xF, byte & 0xF)
    mag = nib & 7
    sign = (nib >> 3) & 1
    val = (0x3F000000 + (mag << 22)).to(tl.float32, bitcast=True)
    val = tl.where(mag == 0, 0.0, val)
    val = tl.where(mag == 1, 0.5, val)
    val = tl.where(sign == 1, -val, val)
    gs = tl.load(
        bs_ptr + e * sse + rows[:, None] * ssn + (kk[None, :] // 32) * ssk,
        mask=(rows[:, None] < N) & (kk[None, :] < K), other=127,
    ).to(tl.float32)
    return (val * tl.exp2(gs - 127.0)).to(tl.bfloat16)


def _grouped(a, bp, bs, sids, eids, nvp, N, K, EM, n_valid_tok, row_div, tw, out,
             silu=False):
    grid = lambda META: (triton.cdiv(EM, META["BM"]), triton.cdiv(N, META["BN"]))
    _moe_mxfp4_kernel[grid](
        a, bp, bs, out, tw if tw is not None else a,
        sids, eids, nvp, N, K, EM, n_valid_tok,
        a.stride(0), a.stride(1), bp.stride(0), bp.stride(1), bp.stride(2),
        bs.stride(0), bs.stride(1), bs.stride(2), out.stride(0), out.stride(1),
        ROW_DIV=row_div, MUL_W=tw is not None, SILU=silu,
    )


def fused_mxfp4_moe(
    hidden_states: torch.Tensor,   # [M, H] bf16
    w13p: torch.Tensor,            # [E, 2I, H//2] uint8
    w13s: torch.Tensor,            # [E, 2I, H//32] uint8 (e8m0)
    w2p: torch.Tensor,             # [E, H, I//2] uint8
    w2s: torch.Tensor,             # [E, H, I//32] uint8
    topk_ids: torch.Tensor,        # [M, top_k] int
    topk_weights: torch.Tensor,    # [M, top_k] float
    output: torch.Tensor,          # [M, H]
) -> None:
    M, H = hidden_states.shape
    E, two_i, _ = w13p.shape
    inter = two_i // 2
    top_k = topk_ids.shape[1]
    dev = hidden_states.device

    sids, eids, nvp = moe_align_block_size(topk_ids, _BM, E)
    EM = sids.numel()
    n_valid = M * top_k

    # GEMM1 (+fused SILU): gate|up stack -> silu(gate)*up, output I cols directly
    # in the [M*top_k] expanded (sorted) layout. No eager silu / 2I buffer.
    interm = torch.empty(M * top_k, inter, device=dev, dtype=torch.bfloat16)
    _grouped(hidden_states, w13p, w13s, sids, eids, nvp,
             inter, H, EM, n_valid, top_k, None, interm, silu=True)

    # GEMM2: same routing; read intermediate rows directly (ROW_DIV=1), weight
    # by topk weight, accumulate per (token,expert) then sum over top_k.
    out2 = torch.zeros(M * top_k, H, device=dev, dtype=torch.float32)
    _grouped(interm, w2p, w2s, sids, eids, nvp,
             H, inter, EM, n_valid, 1, topk_weights.reshape(-1), out2)
    output.copy_(out2.view(M, top_k, H).sum(1).to(output.dtype))

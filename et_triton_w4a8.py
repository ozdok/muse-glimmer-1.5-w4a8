# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of the upstream pytorch/executorch tree
# (reproduced verbatim in THIRD_PARTY_NOTICES.md).
# SPDX-License-Identifier: BSD-3-Clause
#
# Ported from Meta's pytorch/executorch (BSD-3-Clause):
#   backends/cuda/triton/kernels/q4_zpf16_a8_quantized_gemm.py
#   backends/cuda/triton/kernels/int8_act_quant.py
#   backends/cuda/triton/kernels/q4_zpf16_a8_prefill_gemm.py
#   backends/cuda/triton/kernels/q4_zpf16_a8_gated_gemm.py
#
# Adapted for standalone vLLM use (no executorch dependency), supporting FP16/BF16
# activations and outputs, group_size=256 (Muse Glimmer 1.5 INT4 fractional_q4).
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

Q4_ZPF16_K_BLOCK = 256
_INV_127 = tl.constexpr(torch.tensor(1.0 / 127.0, dtype=torch.float32).item())


def pack_q4_zpf16_linear(qdata: torch.Tensor) -> torch.Tensor:
    """Canonical uint8 [N, K/2] (low nibble = even col) -> linear kernel layout:
    within each 256-col block, byte j holds code j (low) and code j+128 (high)."""
    if qdata.dtype != torch.uint8 or qdata.dim() != 2:
        raise ValueError("q4_zpf16 qdata must be a 2-D uint8 tensor")
    n, half_k = qdata.shape
    half = Q4_ZPF16_K_BLOCK // 2
    if half_k % half:
        raise ValueError(f"K = {half_k * 2} is not a multiple of {Q4_ZPF16_K_BLOCK}")
    codes = torch.stack((qdata & 15, qdata >> 4), -1).reshape(n, -1, Q4_ZPF16_K_BLOCK)
    return (codes[..., :half] | (codes[..., half:] << 4)).reshape(n, half_k).contiguous()


def pack_q4_zpf16_from_int32(weight_i32: torch.Tensor) -> torch.Tensor:
    """Convert humming int32 [N, K/8] (same byte order as canonical uint8 [N, K/2]) to linear layout."""
    return pack_q4_zpf16_linear(weight_i32.contiguous().view(torch.uint8))


@triton.jit
def _max_nan(a, b):
    return tl.maximum(a, b, propagate_nan=tl.PropagateNan.ALL)


@triton.jit
def _int8_act_quant_kernel(
    X, Q, S, GS, AMAX,
    stride_x,
    K: tl.constexpr,
    GROUP: tl.constexpr,
    BK: tl.constexpr,
    HAS_AMAX: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    x_row = X + row * stride_x
    if HAS_AMAX:
        amax = tl.load(AMAX + row)
    else:
        amax = tl.zeros((), tl.float32)
        for k0 in tl.static_range(0, K, BK):
            k = k0 + tl.arange(0, BK)
            x = tl.load(x_row + k, k < K, 0).to(tl.float32)
            amax = _max_nan(amax, tl.reduce(tl.abs(x), 0, _max_nan))
    scale16 = _max_nan(libdevice.mul_rn(amax, _INV_127), 5.9604644775390625e-08).to(tl.float16)
    tl.store(S + row, scale16)
    scale = scale16.to(tl.float32)
    inv_scale = 1.0 / scale
    for k0 in tl.static_range(0, K, BK):
        k = k0 + tl.arange(0, BK)
        x = tl.load(x_row + k, k < K, 0).to(tl.float32)
        q = libdevice.rint(x * inv_scale)
        r = 2.0 * (x - q * scale)
        odd = libdevice.rint(0.5 * q) != 0.5 * q
        q += ((r > scale) | ((r == scale) & odd)).to(tl.float32)
        q -= ((r < -scale) | ((r == -scale) & odd)).to(tl.float32)
        q = tl.where(q == q, q, 0.0)
        q = tl.clamp(q, -127.0, 127.0)
        tl.store(Q + row * K + k, q.to(tl.int8), k < K)
        g = (k0 // GROUP) + tl.arange(0, BK // GROUP)
        group_sum = tl.sum(tl.reshape(q.to(tl.int32), (BK // GROUP, GROUP)), 1)
        tl.store(GS + row * (K // GROUP) + g, group_sum, g < (K // GROUP))


def int8_act_quant(x: torch.Tensor, group_size: int = 256, amax: torch.Tensor | None = None):
    """[M, K] fp16/bf16 -> (codes int8 [M, K], scale fp16 [M], group_sum int32 [M, K // gs])."""
    m, k = x.shape
    if x.stride(1) != 1:
        x = x.contiguous()
    codes = torch.empty((m, k), device=x.device, dtype=torch.int8)
    scale = torch.empty((m,), device=x.device, dtype=torch.float16)
    group_sum = torch.empty((m, k // group_size), device=x.device, dtype=torch.int32)
    if m:
        bk = max(group_size, min(4096, triton.next_power_of_2(k)))
        _int8_act_quant_kernel[(m,)](
            x, codes, scale, group_sum, amax if amax is not None else scale,
            x.stride(0), K=k, GROUP=group_size, BK=bk, HAS_AMAX=amax is not None,
            num_warps=16,
        )
    return codes, scale, group_sum


@triton.jit
def _prefill_tile_ids(M, n_tiles, BLOCK_M: tl.constexpr):
    GROUP_M: tl.constexpr = 8
    pid = tl.program_id(0)
    blocks_m = tl.cdiv(M, BLOCK_M)
    width = GROUP_M * n_tiles
    first = (pid // width) * GROUP_M
    rows = tl.minimum(blocks_m - first, GROUP_M)
    m = ((first + (pid % width) % rows) * BLOCK_M + tl.arange(0, BLOCK_M)).to(tl.int64)
    return m, (pid % width) // rows


@triton.jit
def _centered_nibbles(packed):
    """uint8 bytes -> (16 * (low nibble - 8), 16 * (high nibble - 8)) as INT8."""
    return tl.inline_asm_elementwise(
        "{ .reg .b32 t; "
        "shf.l.wrap.b32 t, $2, $2, 4; "
        "lop3.b32 $0, t, 0xF0F0F0F0, 0x80808080, 0x6A; "
        "lop3.b32 $1, $2, 0xF0F0F0F0, 0x80808080, 0x6A; }",
        "=r,=r,r",
        [packed],
        dtype=(tl.int8, tl.int8),
        is_pure=True,
        pack=4,
    )


@triton.jit
def _q4_zpf16_a8_prefill_tile(
    A, AS, AG, B, WS, WO,
    m, n, M,
    N: tl.constexpr,
    K: tl.constexpr,
    GROUP_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    PIPELINE_STAGES: tl.constexpr,
):
    G: tl.constexpr = K // GROUP_SIZE
    m_mask = m < M
    n_mask = n < N
    acc = tl.zeros((BLOCK_M, BLOCK_N), tl.float32)

    for g0 in tl.static_range(0, G, 16):
        g = g0 + tl.arange(0, 16)
        asum = tl.load(AG + m[:, None] * G + g[None, :], m_mask[:, None] & (g < G)[None, :], 0)
        meta = n[None, :] * G + g[:, None]
        meta_mask = n_mask[None, :] & (g < G)[:, None]
        group_scale = tl.load(WS + meta, meta_mask, 0).to(tl.float32)
        offset = tl.load(WO + meta, meta_mask, 0).to(tl.float32)
        centered = group_scale * tl.fma(offset, 16.0, 128.0)
        acc = tl.dot(asum.to(tl.float32), centered, acc, input_precision="tf32x3")

    for group in tl.range(0, G, num_stages=PIPELINE_STAGES):
        dot = tl.zeros((BLOCK_M, BLOCK_N), tl.int32)
        for part in tl.static_range(0, 128, BLOCK_K):
            k = group * 256 + part + tl.arange(0, BLOCK_K)
            a_lo = tl.load(A + m[:, None] * K + k[None, :], m_mask[:, None], 0)
            a_hi = tl.load(A + m[:, None] * K + (k + 128)[None, :], m_mask[:, None], 0)
            packed = tl.load(
                B + n[:, None] * (K // 2) + (group * 128 + part + tl.arange(0, BLOCK_K))[None, :],
                n_mask[:, None], 0,
            )
            lo, hi = _centered_nibbles(packed)
            dot = tl.dot(a_lo, tl.trans(lo), dot, out_dtype=tl.int32)
            dot = tl.dot(a_hi, tl.trans(hi), dot, out_dtype=tl.int32)
        scale = tl.load(WS + n * G + group, n_mask, 0).to(tl.float32)
        exact = (dot + 0x4B400000).to(tl.float32, bitcast=True) - 12582912.0
        acc += exact * scale[None, :]

    return acc * (tl.load(AS + m, m_mask, 0).to(tl.float32) * 0.0625)[:, None]


_TILE_SPACE = (
    (64, 128, 128, 4, 3),
    (64, 128, 128, 4, 2),
    (64, 128, 64, 4, 3),
    (32, 128, 128, 4, 3),
    (64, 256, 128, 8, 3),
    (64, 128, 128, 8, 4),
    (128, 128, 128, 8, 3),
    (128, 128, 64, 8, 3),
)


def _configs():
    return [
        triton.Config(
            {"BLOCK_M": bm, "BLOCK_N": bn, "BLOCK_K": bk, "PIPELINE_STAGES": st},
            num_warps=w,
            num_stages=st,
        )
        for bm, bn, bk, w, st in _TILE_SPACE
    ]


@triton.autotune(configs=_configs(), key=["M_BUCKET", "N", "K", "GROUP_SIZE"])
@triton.jit
def _q4_zpf16_a8_gemm_prefill_kernel(
    A, AS, AG, B, WS, WO, Y, M, M_BUCKET,
    N: tl.constexpr, K: tl.constexpr, GROUP_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    PIPELINE_STAGES: tl.constexpr,
):
    m, tile = _prefill_tile_ids(M, tl.cdiv(N, BLOCK_N), BLOCK_M)
    n = (tile * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
    acc = _q4_zpf16_a8_prefill_tile(
        A, AS, AG, B, WS, WO, m, n, M, N, K, GROUP_SIZE, BLOCK_M, BLOCK_N, BLOCK_K, PIPELINE_STAGES,
    )
    tl.store(
        Y + m[:, None] * N + n[None, :],
        acc.to(Y.dtype.element_ty),
        (m < M)[:, None] & (n < N)[None, :],
    )


@triton.jit
def _q4_zpf16_a8_gemm_prefill_fixed_kernel(
    A, AS, AG, B, WS, WO, Y, M,
    N: tl.constexpr, K: tl.constexpr, GROUP_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    PIPELINE_STAGES: tl.constexpr,
):
    m, tile = _prefill_tile_ids(M, tl.cdiv(N, BLOCK_N), BLOCK_M)
    n = (tile * BLOCK_N + tl.arange(0, BLOCK_N)).to(tl.int64)
    acc = _q4_zpf16_a8_prefill_tile(
        A, AS, AG, B, WS, WO, m, n, M, N, K, GROUP_SIZE, BLOCK_M, BLOCK_N, BLOCK_K, PIPELINE_STAGES,
    )
    tl.store(
        Y + m[:, None] * N + n[None, :],
        acc.to(Y.dtype.element_ty),
        (m < M)[:, None] & (n < N)[None, :],
    )


@triton.jit
def _gate_up_rows(tile, BN: tl.constexpr, N: tl.constexpr):
    lane = tl.arange(0, BN)
    column = tile * (BN // 2) + lane % (BN // 2)
    return column, (column + (lane // (BN // 2)) * (N // 2)).to(tl.int64)


@triton.jit
def _silu_mul(gate, up, DTYPE: tl.constexpr, SWIGLU_FP32: tl.constexpr):
    gate = gate.to(DTYPE).to(tl.float32)
    up = up.to(DTYPE).to(tl.float32)
    if SWIGLU_FP32:
        activated = gate * tl.div_rn(1.0, 1.0 + libdevice.exp(-gate))
    else:
        activated = (gate / (1.0 + libdevice.exp(-gate))).to(DTYPE).to(tl.float32)
    return activated * up


@triton.autotune(configs=_configs(), key=["M_BUCKET", "N", "K", "GROUP_SIZE", "SWIGLU_FP32"])
@triton.jit
def _q4_zpf16_a8_gate_up_prefill_kernel(
    A, AS, AG, B, WS, WO, Y, M, M_BUCKET,
    N: tl.constexpr, K: tl.constexpr, GROUP_SIZE: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
    PIPELINE_STAGES: tl.constexpr, SWIGLU_FP32: tl.constexpr,
):
    m, tile = _prefill_tile_ids(M, tl.cdiv(N // 2, BLOCK_N // 2), BLOCK_M)
    column, n = _gate_up_rows(tile, BLOCK_N, N)
    acc = _q4_zpf16_a8_prefill_tile(
        A, AS, AG, B, WS, WO, m, n, M, N, K, GROUP_SIZE, BLOCK_M, BLOCK_N, BLOCK_K, PIPELINE_STAGES,
    )
    gate, up = tl.split(tl.reshape(acc, (BLOCK_M, 2, BLOCK_N // 2)).trans(0, 2, 1))
    output = tile * (BLOCK_N // 2) + tl.arange(0, BLOCK_N // 2)
    tl.store(
        Y + m[:, None] * (N // 2) + output[None, :],
        _silu_mul(gate, up, Y.dtype.element_ty, SWIGLU_FP32),
        (m < M)[:, None] & (output < N // 2)[None, :],
    )


def _m_bucket(m: int) -> int:
    if m <= 640:
        return 640
    if m <= 768:
        return 768
    if m <= 1280:
        return 1024
    if m <= 2560:
        return 2048
    return 4096


def gemm_prefill(codes, a_scale, group_sum, qdata, scale, offset, out_dtype=torch.float16, cfg=None):
    m, k = codes.shape
    n = qdata.shape[0]
    out = torch.empty((m, n), device=codes.device, dtype=out_dtype)
    if m == 0:
        return out
    if cfg is not None:
        bm, bn, bk, warps, st = cfg
        grid = (triton.cdiv(m, bm) * triton.cdiv(n, bn),)
        _q4_zpf16_a8_gemm_prefill_fixed_kernel[grid](
            codes, a_scale, group_sum, qdata, scale, offset, out, m,
            N=n, K=k, GROUP_SIZE=256, BLOCK_M=bm, BLOCK_N=bn, BLOCK_K=bk,
            PIPELINE_STAGES=st, num_warps=warps, num_stages=st,
        )
    else:
        grid = lambda meta: (triton.cdiv(m, meta["BLOCK_M"]) * triton.cdiv(n, meta["BLOCK_N"]),)
        _q4_zpf16_a8_gemm_prefill_kernel[grid](
            codes, a_scale, group_sum, qdata, scale, offset, out, m, _m_bucket(m),
            N=n, K=k, GROUP_SIZE=256,
        )
    return out


def gate_up_prefill(codes, a_scale, group_sum, qdata, scale, offset, out_dtype=torch.float16, swiglu_fp32=True):
    m, k = codes.shape
    n = qdata.shape[0]
    out = torch.empty((m, n // 2), device=codes.device, dtype=out_dtype)
    if m == 0:
        return out
    grid = lambda meta: (triton.cdiv(m, meta["BLOCK_M"]) * triton.cdiv(n // 2, meta["BLOCK_N"] // 2),)
    _q4_zpf16_a8_gate_up_prefill_kernel[grid](
        codes, a_scale, group_sum, qdata, scale, offset, out, m, _m_bucket(m),
        N=n, K=k, GROUP_SIZE=256, SWIGLU_FP32=swiglu_fp32,
    )
    return out

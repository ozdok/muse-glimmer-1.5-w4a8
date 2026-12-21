# SPDX-License-Identifier: Apache-2.0
# Derived from lulakien/muse-glimmer-1.5-30b-rtx3090 (commit e3e26fd8eae6a920f77ea10eb5de5157c9ed8edf).
# Modified to add fused W4A8 gate_up+SwiGLU dispatch (et backend) and INT8 gs=16/32/64 AR wire compression.
"""[pov] Prefill all-reduce overlap for Muse Glimmer on TP2 without P2P (patches/pov, MUSE_PREFILL_OVERLAP=1).

Installed by muse_pov_hook (muse_pov.pth) when vLLM imports vllm.model_executor.models.muse_glimmer: install()
wraps MuseGlimmerForCausalLM.forward; the model file itself is not replaced, so its torch.compile cache key and
the compiled decode graphs stay exactly those of the stock (or other-overlay) model.

For eager prefill-sized batches (>= MUSE_POV_MIN_TOKENS tokens, no CUDA graph for the step, model already
compiled once) the wrapper bypasses the compiled MuseGlimmerModel and runs _pov_forward: the rows are split into
MUSE_POV_SPLITS parts; o_proj and down_proj produce per-part partial sums whose TP all-reduce runs on the copy
engines (hostar_ce's CopyEngineAllReduce.start/finish_parts, patches/pov/cear.py) while the next part computes.
Each part's MLP starts as soon as its o_proj all-reduce lands, the next layer's input norm + qkv/gate projections
as soon as its down_proj all-reduce lands, and (MUSE_POV_ATTN_SPLIT=1) on the sliding-window FlashAttention
layers also that part's attention + o_proj, so the transfers overlap the attention boundary too. Norms,
qk-norm+rope and the sigmoid gate run as small Triton kernels (fp32 math, the stock fp16 rounding points); the
all-reduce's final add is fused into the following norm kernel (bit-identical). Anything smaller (decode, spec
verify, CUDA graph capture/replay) takes the original forward, untouched.
"""
import functools
import os as _os
from itertools import islice

import torch
import triton
import triton.language as tl
from torch import nn

from vllm.distributed import get_pp_group
from vllm.logger import init_logger

logger = init_logger("vllm.muse_pov")

_POV = _os.environ.get("MUSE_PREFILL_OVERLAP", "0") == "1"
_POV_MIN_TOKENS = int(_os.environ.get("MUSE_POV_MIN_TOKENS", "1024"))
_POV_SPLITS = max(1, int(_os.environ.get("MUSE_POV_SPLITS", "2")))
# optional relative part sizes, e.g. "1/3/3/1" ("," also accepted; overrides MUSE_POV_SPLITS): small first/last
# parts shorten the exposed o_proj all-reduce after attention and the last down_proj all-reduce before the next
# attention
_POV_PARTS = [float(w) for w in _os.environ.get("MUSE_POV_PARTS", "").replace("/", ",").split(",") if w.strip()]
_POV_ALIGN = max(1, int(_os.environ.get("MUSE_POV_ALIGN", "128")))
_CE_I8 = _os.environ.get("MUSE_CE_AR_INT8", "0") == "1"
_CE_I8_GS = int(_os.environ.get("MUSE_CE_AR_INT8_GS", "16"))
_POV_LOGGED: set = set()


@triton.jit
def _pack_i8_gs_kernel(
    x_ptr, out_ptr, M, H: tl.constexpr, G: tl.constexpr, ROW_BYTES: tl.constexpr,
    GS: tl.constexpr, GBLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    pid_g = tl.program_id(1)
    g = pid_g * GBLOCK + tl.arange(0, GBLOCK)
    gm = g < G
    offs_k = tl.arange(0, GS)
    cols = g[:, None] * GS + offs_k[None, :]
    x = tl.load(x_ptr + row * H + cols, mask=gm[:, None], other=0.0).to(tl.float32)
    amax = tl.max(tl.abs(x), axis=1)
    sc16 = tl.maximum(amax * (1.0 / 127.0), 5.9604644775390625e-08).to(tl.float16)
    sc = sc16.to(tl.float32)[:, None]
    q = tl.extra.cuda.libdevice.rint(tl.math.div_rn(x, sc))
    q = tl.minimum(tl.maximum(q, -127.0), 127.0).to(tl.int8)
    base = out_ptr + row * ROW_BYTES
    tl.store(base.to(tl.pointer_type(tl.int8)) + cols, q, mask=gm[:, None])
    tl.store((base + H).to(tl.pointer_type(tl.float16)) + g, sc16, mask=gm)


@triton.jit
def _pov_sandwich_i8_kernel(
    p1_ptr, p2_ptr, res_ptr, w1_ptr, w2_ptr, res_out_ptr, out_ptr,
    N: tl.constexpr, G: tl.constexpr, ROW_BYTES: tl.constexpr, GS: tl.constexpr,
    eps1, eps2, HAS_SECOND: tl.constexpr, BLOCK: tl.constexpr,
):
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    m = cols < N
    g = cols // GS
    b1 = p1_ptr + row * ROW_BYTES
    b2 = p2_ptr + row * ROW_BYTES
    q1 = tl.load(b1.to(tl.pointer_type(tl.int8)) + cols, mask=m, other=0).to(tl.float32)
    s1 = tl.load((b1 + N).to(tl.pointer_type(tl.float16)) + g, mask=m, other=0.0).to(tl.float32)
    q2 = tl.load(b2.to(tl.pointer_type(tl.int8)) + cols, mask=m, other=0).to(tl.float32)
    s2 = tl.load((b2 + N).to(tl.pointer_type(tl.float16)) + g, mask=m, other=0.0).to(tl.float32)
    # Commutative FP32 add rounded once to activation dtype -> bit-identical across TP ranks.
    x = (q1 * s1 + q2 * s2).to(res_out_ptr.dtype.element_ty).to(tl.float32)
    var = tl.sum(x * x, axis=0) / N
    h = (x * tl.rsqrt(var + eps1) * tl.load(w1_ptr + cols, mask=m, other=0.0)).to(
        res_out_ptr.dtype.element_ty)
    res = tl.load(res_ptr + row * N + cols, mask=m, other=0.0)
    r = (h.to(tl.float32) + res.to(tl.float32)).to(res_out_ptr.dtype.element_ty)
    tl.store(res_out_ptr + row * N + cols, r, mask=m)
    if HAS_SECOND:
        rf = r.to(tl.float32)
        var2 = tl.sum(rf * rf, axis=0) / N
        y = rf * tl.rsqrt(var2 + eps2) * tl.load(w2_ptr + cols, mask=m, other=0.0)
        tl.store(out_ptr + row * N + cols, y.to(out_ptr.dtype.element_ty), mask=m)


def _pack_i8_gs(x: torch.Tensor, gs: int) -> torch.Tensor:
    assert x.is_contiguous() and x.dim() == 2
    m, h = x.shape
    assert h % gs == 0
    g = h // gs
    row_bytes = h + 2 * g
    assert row_bytes % 16 == 0, f"row_bytes={row_bytes} must be 16-byte aligned for ceAR"
    out = torch.empty((m, row_bytes), dtype=torch.uint8, device=x.device)
    gblock = 32 if gs <= 16 else (16 if gs == 32 else 8)
    _pack_i8_gs_kernel[(m, triton.cdiv(g, gblock))](
        x, out, m, H=h, G=g, ROW_BYTES=row_bytes, GS=gs, GBLOCK=gblock, num_warps=4,
    )
    return out

@triton.jit
def _pov_norm_kernel(x_ptr, w_ptr, out_ptr, N, eps, BLOCK: tl.constexpr):
    # out = rms_norm(x) * w   (w = fp32 1 + weight; fp32 math, one rounding)
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    m = cols < N
    x = tl.load(x_ptr + row * N + cols, mask=m, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=0) / N
    y = x * tl.rsqrt(var + eps) * tl.load(w_ptr + cols, mask=m, other=0.0)
    tl.store(out_ptr + row * N + cols, y.to(out_ptr.dtype.element_ty), mask=m)

@triton.jit
def _pov_sandwich_kernel(x_ptr, x2_ptr, res_ptr, w1_ptr, w2_ptr, res_out_ptr, out_ptr, N, eps1, eps2,
                         HAS_X2: tl.constexpr, HAS_SECOND: tl.constexpr, BLOCK: tl.constexpr):
    # [x = x + x2 (the two TP partial sums, rounded once: the all-reduce's own add)]
    # res_out = res + rms_norm(x) * w1 ; out = rms_norm(res_out) * w2
    # (the norm output and the sum are rounded to the activation dtype, like the stock ops)
    row = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, BLOCK)
    m = cols < N
    x = tl.load(x_ptr + row * N + cols, mask=m, other=0.0)
    if HAS_X2:
        x = (x.to(tl.float32) + tl.load(x2_ptr + row * N + cols, mask=m, other=0.0).to(tl.float32)).to(
            res_out_ptr.dtype.element_ty)
    x = x.to(tl.float32)
    var = tl.sum(x * x, axis=0) / N
    h = (x * tl.rsqrt(var + eps1) * tl.load(w1_ptr + cols, mask=m, other=0.0)).to(
        res_out_ptr.dtype.element_ty)
    res = tl.load(res_ptr + row * N + cols, mask=m, other=0.0)
    r = (h.to(tl.float32) + res.to(tl.float32)).to(res_out_ptr.dtype.element_ty)
    tl.store(res_out_ptr + row * N + cols, r, mask=m)
    if HAS_SECOND:
        rf = r.to(tl.float32)
        var2 = tl.sum(rf * rf, axis=0) / N
        y = rf * tl.rsqrt(var2 + eps2) * tl.load(w2_ptr + cols, mask=m, other=0.0)
        tl.store(out_ptr + row * N + cols, y.to(out_ptr.dtype.element_ty), mask=m)

@triton.jit
def _pov_qk_kernel(qkv_ptr, pos_ptr, cs_ptr, q_ptr, k_ptr, stride_qkv, stride_cs, q_scale, eps,
                   NQ: tl.constexpr, NK: tl.constexpr, D: tl.constexpr, ROT: tl.constexpr,
                   USE_ROPE: tl.constexpr):
    # weightless per-head rms_norm (rounded), q *= q_scale (rounded), then NeoX rope on the first ROT
    # channels (fp32 math with the activation-dtype cos/sin cache, one rounding)
    row = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1)
    offs = tl.arange(0, D)
    base = qkv_ptr + row * stride_qkv + h * D
    x = tl.load(base + offs).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, axis=0) / D + eps)
    scale = tl.where(h < NQ, q_scale, 1.0)
    dt = q_ptr.dtype.element_ty
    y = ((x * inv).to(dt).to(tl.float32) * scale).to(dt).to(tl.float32)
    if USE_ROPE:
        HALF: tl.constexpr = ROT // 2
        rot = offs < ROT
        partner = tl.where(offs < HALF, offs + HALF, offs - HALF)
        xp = tl.load(base + partner, mask=rot, other=0.0).to(tl.float32)
        yp = ((xp * inv).to(dt).to(tl.float32) * scale).to(dt).to(tl.float32)
        pos = tl.load(pos_ptr + row).to(tl.int64)
        ci = offs % HALF
        cos = tl.load(cs_ptr + pos * stride_cs + ci, mask=rot, other=1.0).to(tl.float32)
        sin = tl.load(cs_ptr + pos * stride_cs + HALF + ci, mask=rot, other=0.0).to(tl.float32)
        sign = tl.where(offs < HALF, -1.0, 1.0)
        y = tl.where(rot, y * cos + sign * yp * sin, y)
    out = y.to(dt)
    is_q = h < NQ
    tl.store(q_ptr + row * (NQ * D) + h * D + offs, out, mask=is_q & (offs < D))
    tl.store(k_ptr + row * (NK * D) + (h - NQ) * D + offs, out, mask=(h >= NQ) & (offs < D))


@triton.jit
def _pov_gate_kernel(g_ptr, a_ptr, out_ptr, numel, BLOCK: tl.constexpr):
    # out = sigmoid(gate) * attn  (sigmoid rounded to the activation dtype first, as the stock fp16 ops)
    offs = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    m = offs < numel
    g = tl.load(g_ptr + offs, mask=m, other=0.0).to(tl.float32)
    dt = out_ptr.dtype.element_ty
    sg = (1.0 / (1.0 + tl.exp(-g))).to(dt).to(tl.float32)
    a = tl.load(a_ptr + offs, mask=m, other=0.0).to(tl.float32)
    tl.store(out_ptr + offs, (sg * a).to(dt), mask=m)


def _pov_gate_mul(gate: torch.Tensor, attn: torch.Tensor) -> torch.Tensor:
    assert gate.is_contiguous() and attn.is_contiguous() and gate.shape == attn.shape
    out = torch.empty_like(attn)
    numel = attn.numel()
    _pov_gate_kernel[(triton.cdiv(numel, 4096),)](gate, attn, out, numel, BLOCK=4096, num_warps=8)
    return out


def _pov_bounds(n: int) -> list[tuple[int, int]]:
    """Row ranges of the parts (boundaries on the MUSE_POV_ALIGN grid); a function of n only."""
    weights = _POV_PARTS or [1.0] * _POV_SPLITS
    total, acc, cuts = sum(weights), 0.0, [0]
    for w in weights[:-1]:
        acc += w
        c = int(round(n * acc / total / _POV_ALIGN)) * _POV_ALIGN
        if cuts[-1] < c < n:
            cuts.append(c)
    cuts.append(n)
    return list(zip(cuts[:-1], cuts[1:]))


def _pov_use(model: nn.Module, positions: torch.Tensor) -> bool:
    """Same answer on every TP rank (a function of the batch size and of state set in lockstep)."""
    if positions.dim() != 1 or positions.shape[0] < _POV_MIN_TOKENS:
        return False
    if torch.compiler.is_compiling() or torch.cuda.is_current_stream_capturing():
        return False
    # let the first (profile-run) call compile the model exactly as without pov
    if not (getattr(model, "do_not_compile", False) or getattr(model, "compiled", False)
            or getattr(model, "aot_compiled_fn", None) is not None):
        return False
    from vllm.config import CUDAGraphMode
    from vllm.forward_context import get_forward_context, is_forward_context_available

    if is_forward_context_available() and (
            get_forward_context().cudagraph_runtime_mode != CUDAGraphMode.NONE):
        return False
    pp = get_pp_group()
    return pp.is_first_rank and pp.is_last_rank


def _pov_w(norm: nn.Module) -> torch.Tensor:
    w = getattr(norm, "_pov_w", None)
    if w is None:
        w = (norm.weight.detach().float() + 1.0).contiguous()  # GemmaRMSNorm: x * (1 + w)
        norm._pov_w = w
    return w


def _pov_norm(x: torch.Tensor, norm: nn.Module) -> torch.Tensor:
    assert x.is_contiguous()
    out = torch.empty_like(x)
    n_rows, width = x.shape
    _pov_norm_kernel[(n_rows,)](x, _pov_w(norm), out, width, norm.variance_epsilon,
                                BLOCK=triton.next_power_of_2(width), num_warps=8)
    return out


def _pov_sandwich(x, res, norm1, norm2):
    """(res + norm1(x), norm2(res + norm1(x))); the second is None when norm2 is None.
    x may be a (peer, own) pair of TP partial sums (cear finish_parts): summed in the kernel."""
    x, x2 = x if isinstance(x, tuple) else (x, None)
    assert x.is_contiguous() and res.is_contiguous()
    if x2 is not None and x.dtype == torch.uint8:
        assert x2.is_contiguous() and x2.dtype == torch.uint8 and x2.shape == x.shape
        n_rows, width = res.shape
        gs = _CE_I8_GS
        g = width // gs
        row_bytes = x.shape[1]
        assert row_bytes == width + 2 * g
        r = torch.empty_like(res)
        out = torch.empty_like(res) if norm2 is not None else r
        w1 = _pov_w(norm1)
        _pov_sandwich_i8_kernel[(n_rows,)](
            x, x2, res, w1, _pov_w(norm2) if norm2 is not None else w1, r, out,
            N=width, G=g, ROW_BYTES=row_bytes, GS=gs,
            eps1=norm1.variance_epsilon, eps2=norm2.variance_epsilon if norm2 is not None else 0.0,
            HAS_SECOND=norm2 is not None, BLOCK=triton.next_power_of_2(width), num_warps=8,
        )
        return r, (out if norm2 is not None else None)
    assert x.shape == res.shape
    assert x2 is None or (x2.is_contiguous() and x2.shape == x.shape)
    n_rows, width = x.shape
    r = torch.empty_like(x)
    out = torch.empty_like(x) if norm2 is not None else r
    w1 = _pov_w(norm1)
    _pov_sandwich_kernel[(n_rows,)](
        x, x2 if x2 is not None else x, res, w1, _pov_w(norm2) if norm2 is not None else w1, r, out,
        width, norm1.variance_epsilon, norm2.variance_epsilon if norm2 is not None else 0.0,
        HAS_X2=x2 is not None, HAS_SECOND=norm2 is not None, BLOCK=triton.next_power_of_2(width),
        num_warps=8)
    return r, (out if norm2 is not None else None)


def _pov_proj(at: nn.Module, h: torch.Tensor):
    """The layer-input projections of one part (column parallel: no communication)."""
    return at.qkv_proj(h)[0], at.output_gate_proj(h)[0]


def _pov_qkv(at: nn.Module, qkv: torch.Tensor, positions: torch.Tensor):
    """qk-norm + q scale + rope (fused kernel) -> contiguous q, k and the v view, as the stock forward."""
    n = qkv.shape[0]
    d = at.head_dim
    q = torch.empty((n, at.q_size), dtype=qkv.dtype, device=qkv.device)
    k = torch.empty((n, at.kv_size), dtype=qkv.dtype, device=qkv.device)
    rope = at.rotary_emb
    if rope is not None:
        assert rope.is_neox_style and rope.head_size == d
        cs = rope._match_cos_sin_cache_dtype(qkv)
        assert cs.dim() == 2 and cs.is_contiguous()
        rot, stride_cs = cs.shape[-1], cs.stride(0)
    else:
        cs, rot, stride_cs = qkv, d, 0
    _pov_qk_kernel[(n, at.num_heads + at.num_kv_heads)](
        qkv, positions, cs, q, k, qkv.stride(0), stride_cs, float(at.scale_query_by),
        at.qk_norm.variance_epsilon, NQ=at.num_heads, NK=at.num_kv_heads, D=d, ROT=rot,
        USE_ROPE=rope is not None, num_warps=1)
    return q, k, qkv[:, at.q_size + at.kv_size:]


def _pov_attn_core(at: nn.Module, qkv: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
    return at.attn(*_pov_qkv(at, qkv, positions))


# [pov-attn] MUSE_POV_ATTN_SPLIT=1: the attention runs per part as well: part i's queries only need the KV of
# earlier tokens, so as soon as part i's projections are done its KV is written to the cache and its attention +
# o_proj run and its o_proj all-reduce starts, overlapping the previous layer's remaining down_proj transfers (the
# two bubbles around the attention core). Each backend keeps its own kernel on its own cache, with per-part
# query / KV lengths (bottom-right causal alignment keeps the mask exact):
#   - FlashAttention (39 sliding-window layers): FA2 with per-part query_start_loc / seq_lens (device arithmetic);
#   - FlashInfer (13 global layers), opt-in MUSE_POV_ATTN_SPLIT_FI=1: one extra BatchPrefillWithPagedKVCacheWrapper
#     per part, planned once per forward with the full plan's parameters on the same pages and float workspace.
#     Off by default: it removes the wait before the global attention, but the copy engines are the limit there
#     and the wait moves to the next sandwich; the per-part FlashInfer runs (+ split-KV merges) cost about what
#     is saved (16K/64K cold TTFT -0.4% / -0.1%, noise; notes/pov.md), and the per-part plans change the global
#     attention's rounding.
# Only a batch that is exactly one prefill request takes it; anything else runs the attention on all rows.
_POV_ATTN_SPLIT = _os.environ.get("MUSE_POV_ATTN_SPLIT", "0") == "1"
_POV_ATTN_SPLIT_FI = _POV_ATTN_SPLIT and _os.environ.get("MUSE_POV_ATTN_SPLIT_FI", "0") == "1"
_POV_FI_POOL: list = []  # per-part FlashInfer prefill wrappers, reused across forwards


def _pov_split_ctx(at: nn.Module, n: int):
    """(kind, metadata, layer, kv_cache, slot_mapping) when `at` can run its attention per part, else None."""
    if not _POV_ATTN_SPLIT:
        return None
    from vllm.model_executor.layers.attention.attention import get_attention_context
    from vllm.v1.attention.backends.flash_attn import FlashAttentionImpl, FlashAttentionMetadata

    attn = at.attn
    md, layer, kv_cache, slot = get_attention_context(attn.layer_name)
    impl = layer.impl
    if (md is None or slot is None or slot.shape[0] != n or attn.kv_sharing_target_layer_name is not None
            or attn.attn_backend.forward_includes_kv_cache_update or attn.query_quant is not None
            or impl.dcp_world_size > 1 or impl.kv_cache_dtype != "auto"):
        return None
    if isinstance(impl, FlashAttentionImpl) and isinstance(md, FlashAttentionMetadata):
        if (md.query_start_loc.shape[0] != 2 or md.num_actual_tokens != n or md.max_query_len != n
                or md.causal is not True or md.mm_prefix_query_range_tensor is not None
                or md.rswa_prefix_lens is not None or md.dcp_context_kv_lens is not None):
            return None
        return "fa", md, layer, kv_cache, slot
    if not _POV_ATTN_SPLIT_FI:
        return None
    from flashinfer import BatchPrefillWithPagedKVCacheWrapper
    from vllm.v1.attention.backends.flashinfer import FIPrefill, FlashInferImpl, FlashInferMetadata

    if not (isinstance(impl, FlashInferImpl) and isinstance(md, FlashInferMetadata)):
        return None
    pre = md.prefill
    w = pre.wrapper if isinstance(pre, FIPrefill) else None
    if (type(w) is not BatchPrefillWithPagedKVCacheWrapper or md.num_decodes != 0 or md.num_prefills != 1
            or md.num_prefill_tokens != n or md.num_actual_tokens != n or md.causal is not True
            or md.mm_prefix_query_range_tensor is not None
            or md.q_data_type_prefill not in (torch.float16, torch.bfloat16)):  # no fp8 query quant
        return None
    if (impl.is_kvcache_nvfp4 or getattr(impl, "sinks", None) is not None or w._backend != "fa2"
            or w._batch_size != 1 or w._max_q_len != n or not w._causal or w.is_cuda_graph_enabled
            or w._custom_mask_buf is not None or w._pos_encoding_mode != "NONE"
            or getattr(w, "_jit_module", None) is not None):
        return None
    return "fi", md, layer, kv_cache, slot


def _pov_fi_part_wrapper(md, layer, kv_cache, a: int, b: int, n: int, mds: dict, page_size: int):
    """A FlashInfer prefill wrapper planned for query rows [a, b): same parameters as the full plan, KV length
    context + b (a prefix of the same pages). Planned once per (metadata, part) per forward."""
    key = ("fi", id(md), a, b)
    w = mds.get(key)
    if w is not None:
        return w
    from flashinfer import BatchPrefillWithPagedKVCacheWrapper

    full = md.prefill.wrapper
    idx = mds.setdefault("fi_next", 0)
    mds["fi_next"] = idx + 1
    if idx >= len(_POV_FI_POOL):
        _POV_FI_POOL.append(BatchPrefillWithPagedKVCacheWrapper(full._float_workspace_buffer, full._kv_layout,
                                                                backend=full._backend))
    w = _POV_FI_POOL[idx]
    kv_len = full._max_kv_len - (n - b)  # single request: context + b
    npages = -(-kv_len // page_size)
    i32 = dict(dtype=torch.int32, device="cpu", pin_memory=True)
    w.plan(
        qo_indptr=torch.tensor([0, b - a], **i32),
        paged_kv_indptr=torch.tensor([0, npages], **i32),
        paged_kv_indices=full._paged_kv_indices_buf,
        paged_kv_last_page_len=torch.tensor([kv_len - (npages - 1) * page_size], **i32),
        seq_lens=torch.tensor([kv_len], **i32),
        num_qo_heads=full._num_qo_heads, num_kv_heads=full._num_kv_heads, head_dim_qk=full._head_dim_qk,
        head_dim_vo=full._head_dim_vo, page_size=page_size, causal=True, sm_scale=full._sm_scale,
        window_left=full._window_left, logits_soft_cap=full._logits_soft_cap,
        q_data_type=full._cached_q_data_type, kv_data_type=full._cached_kv_data_type,
        o_data_type=full._cached_o_data_type, use_fp16_qk_reduction=full._use_fp16_qk_reduction,
        fixed_split_size=-1, disable_split_kv=False)  # vLLM's FlashInfer builder defaults (non batch-invariant)
    mds[key] = w
    return w


def _pov_attn_part(at: nn.Module, ctx, qkv_i: torch.Tensor, positions: torch.Tensor, a: int, b: int,
                   n: int, mds: dict) -> torch.Tensor:
    """Attention output of query rows [a, b) of a single-request prefill batch of n rows (writes their KV)."""
    import dataclasses

    kind, md, layer, kv_cache, slot = ctx
    impl = layer.impl
    q, k, v = _pov_qkv(at, qkv_i, positions[a:b])
    nh, nkv, d = at.num_heads, at.num_kv_heads, at.head_dim
    k3, v3 = k.view(-1, nkv, d), v.view(-1, nkv, d)
    impl.do_kv_cache_update(layer, k3, v3, kv_cache, slot[a:b])
    out = torch.empty((b - a, at.q_size), dtype=qkv_i.dtype, device=qkv_i.device)
    if kind == "fa":
        key = (id(md), a, b)
        m = mds.get(key)
        if m is None:  # device-side arithmetic only (no host sync)
            m = mds[key] = dataclasses.replace(
                md, num_actual_tokens=b - a, max_query_len=b - a,
                query_start_loc=md.query_start_loc.clamp(max=b - a),
                seq_lens=md.seq_lens - (n - b), max_seq_len=md.max_seq_len - (n - b),
                scheduler_metadata=None)
        impl.forward(layer, q.view(-1, nh, d), k3, v3, kv_cache, m, output=out.view(-1, nh, d))
        return out
    # FlashInfer: the forward's own cache view (HND/NHD permute, size-1 stride fix, K/V split), then run()
    from vllm.utils.torch_utils import canonicalize_singleton_dim_strides

    kvp = canonicalize_singleton_dim_strides(kv_cache.permute(*md.kv_cache_layout.layer_view_order))
    page_size = kvp.shape[2] if md.prefill.wrapper._kv_layout == "HND" else kvp.shape[1]
    w = _pov_fi_part_wrapper(md, layer, kv_cache, a, b, n, mds, page_size)
    w.run(q.view(-1, nh, d), kvp.split(impl.head_size, dim=-1), q_scale=impl.get_q_scale(layer, q.dtype),
          k_scale=layer._k_scale_float, v_scale=layer._v_scale_float, out=out.view(-1, nh, d), kv_cache_sf=None)
    return out


def _pov_forward(model: nn.Module, input_ids, positions, inputs_embeds):
    from vllm.distributed import tensor_model_parallel_all_reduce
    from vllm.distributed.parallel_state import get_tp_group

    hs = inputs_embeds if inputs_embeds is not None else model.embed_input_ids(input_ids)
    aux = model._maybe_add_hidden_state([], model.start_layer, hs, None)
    hs = hs.contiguous()
    n = hs.shape[0]
    positions = positions[:n]
    bounds = _pov_bounds(n)
    tp = get_tp_group()
    ce = getattr(tp.device_communicator, "ce_ar", None) if tp.world_size > 1 else None
    # o_proj / down_proj part outputs have the shape of the hidden-state parts
    if ce is not None and not all(getattr(ce, "fits", ce.eligible)(hs[a:b]) for a, b in bounds):
        ce = None
    if tp.world_size == 1:
        start = finish = lambda t: t
    elif ce is None:
        start, finish = tensor_model_parallel_all_reduce, (lambda t: t)
    elif _CE_I8 and (hs.shape[-1] % _CE_I8_GS == 0) and ((hs.shape[-1] + 2 * (hs.shape[-1] // _CE_I8_GS)) % 16 == 0):
        start = lambda t: ce.start(_pack_i8_gs(t, _CE_I8_GS))
        finish = ce.finish_parts
    else:
        # the all-reduce's final add (peer + own partial) is fused into the next sandwich kernel
        start, finish = ce.start, ce.finish_parts

    layers = list(islice(model.layers, model.start_layer, model.end_layer))
    aux_layers = getattr(model, "aux_hidden_state_layers", ())
    # per layer: split-attention context (FlashAttention layer, one prefill request) or None
    ctxs = [_pov_split_ctx(l.self_attn, n) if len(bounds) > 1 else None for l in layers]
    mds: dict = {}
    use_i8 = (ce is not None and _CE_I8 and (hs.shape[-1] % _CE_I8_GS == 0)
              and ((hs.shape[-1] + 2 * (hs.shape[-1] // _CE_I8_GS)) % 16 == 0))
    key = (len(bounds), ce is not None, use_i8, _CE_I8_GS if use_i8 else 0,
           sum(c is not None and c[0] == "fa" for c in ctxs),
           sum(c is not None and c[0] == "fi" for c in ctxs))
    if key not in _POV_LOGGED:
        _POV_LOGGED.add(key)
        logger.info("[pov] prefill overlap: n=%d parts=%s copy-engine=%s ce-i8=%s(gs=%d) split-attention layers: "
                    "%d FlashAttention + %d FlashInfer of %d", n, bounds, ce is not None, use_i8,
                    _CE_I8_GS if use_i8 else 0, key[4], key[5], len(layers))

    def gated_o(at, gate, attn_part):  # o_proj partial sum of sigmoid(gate) * attn_output
        return at.o_proj.quant_method.apply(at.o_proj, _pov_gate_mul(gate, attn_part))

    def head(li, i, h):
        """Layer li's input projections for part i; with split attention also its attention, o_proj and the
        start of its o_proj all-reduce (returns the handle), else (qkv, gate) for the unsplit core."""
        at = layers[li].self_attn
        qkv_i, gate_i = _pov_proj(at, h)
        if ctxs[li] is None:
            return qkv_i, gate_i
        a, b = bounds[i]
        return start(gated_o(at, gate_i, _pov_attn_part(at, ctxs[li], qkv_i, positions, a, b, n, mds)))

    # Start order on both ranks: o_proj parts of a layer (each after the previous layer's down_proj part
    # with the same index was finished), then down_proj part i once o_proj part i is finished; every part
    # finished before the next layer's o_proj part with the same index starts -- see cear.SLOTS.
    xs = [hs[a:b] for a, b in bounds]  # residual stream, per part
    pend = [head(0, i, _pov_norm(x, layers[0].input_layernorm)) for i, x in enumerate(xs)]
    for li, layer in enumerate(layers):
        at = layer.self_attn
        if ctxs[li] is None:
            qkv = pend[0][0] if len(pend) == 1 else torch.cat([p[0] for p in pend])
            attn_out = _pov_attn_core(at, qkv, positions)
            del qkv
            oh = [start(gated_o(at, pend[i][1], attn_out[a:b])) for i, (a, b) in enumerate(bounds)]
            del attn_out
        else:
            oh = pend
        del pend
        mlp = layer.mlp
        ys, mh = [], []
        for i in range(len(bounds)):
            y, h2 = _pov_sandwich(finish(oh[i]), xs[i], layer.post_attention_layernorm,
                                  layer.pre_feedforward_layernorm)
            _w4a8_gu = getattr(getattr(mlp.gate_up_proj, "quant_method", None), "w4a8", None)
            if (_w4a8_gu is not None and getattr(_w4a8_gu, "has_fused_gate_up", False)
                    and h2.shape[0] >= _w4a8_gu.min_m):
                act = _w4a8_gu.forward_gate_up(mlp.gate_up_proj, h2)
            else:
                act = mlp.act_fn.forward_cuda(mlp.gate_up_proj(h2)[0])
            mh.append(start(mlp.down_proj.quant_method.apply(mlp.down_proj, act)))
            ys.append(y)
        del oh, h2, act
        nxt = li + 1 if li + 1 < len(layers) else None
        xs, pend = [], []
        for i in range(len(bounds)):
            x, h = _pov_sandwich(finish(mh[i]), ys[i], layer.post_feedforward_layernorm,
                                 layers[nxt].input_layernorm if nxt is not None else None)
            if nxt is not None:
                pend.append(head(nxt, i, h))
            xs.append(x)
        del mh, ys
        idx = model.start_layer + li + 1
        if idx >= model._aux_first_local_layer and idx in aux_layers:
            aux.append(torch.cat(xs) if len(xs) > 1 else xs[0].clone())
    hs = torch.cat(xs) if len(xs) > 1 else xs[0]
    hs = model.norm(hs)
    if len(aux) > 0:
        return hs, aux
    return hs


def install(module) -> None:
    """Wrap MuseGlimmerForCausalLM.forward of the freshly imported model module (the model file itself stays as
    shipped, or as another overlay left it, so its torch.compile cache key and decode graphs are unchanged)."""
    cls = module.MuseGlimmerForCausalLM
    if getattr(cls.forward, "_muse_pov", False):
        return
    orig = cls.forward

    @functools.wraps(orig)
    def forward(self, input_ids, positions, intermediate_tensors=None, inputs_embeds=None, **kwargs):
        if intermediate_tensors is None and _pov_use(self.model, positions):
            return _pov_forward(self.model, input_ids, positions, inputs_embeds)
        return orig(self, input_ids, positions, intermediate_tensors, inputs_embeds, **kwargs)

    forward._muse_pov = True
    cls.forward = forward
    logger.info("[pov] prefill all-reduce overlap installed on %s.MuseGlimmerForCausalLM (parts=%s, attn split=%s, "
                "min tokens=%d)", module.__name__, _POV_PARTS or _POV_SPLITS, _POV_ATTN_SPLIT, _POV_MIN_TOKENS)

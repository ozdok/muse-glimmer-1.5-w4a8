#!/usr/bin/env python3
"""Head-to-head W4A8 prefill benchmark on inference_machine (RTX 3090 / sm_86).

Compares on the exact Muse Glimmer 1.5 TP2 shapes:
  fp16     humming W4A16 (repo default)
  v8_ctf   patches/w4a8 as shipped (use_f16_weight_layout=True + correct_tf_())
  v8_c     use_f16_weight_layout=True + precomputed fp32 correct_()
  i8_c     humming native int8 layout + precomputed fp32 correct_()
  et_tri   ported ExecuTorch Triton q4_zpf16_a8_prefill_gemm (fused, single kernel)
  et_gu    ported ExecuTorch Triton q4_zpf16_a8_gate_up_prefill (fused SwiGLU) vs unfused
"""
import argparse
import sys
import torch
import torch.nn.functional as F

import humming.transform as HT
from humming import dtypes
from humming.forward import humming_forward
from humming.schema import HummingInputSchema, HummingWeightSchema
from humming.transform import prepare_and_transform_humming_tensors
from humming.tune import get_heuristics_config

sys.path.insert(0, "/work")
import muse_w4a8 as W
import et_triton_w4a8 as ET

GS = 256
DEV = "cuda"
SHAPES = [(2304, 6656), (2048, 6656), (6656, 2048), (19968, 6656), (6656, 9984)]


def meta_quant(w):
    n, k = w.shape
    g = w.float().view(n, k // GS, GS)
    lo, hi = g.amin(-1), g.amax(-1)
    span = torch.where(hi - lo > 0, hi - lo, hi.abs())
    s = (span / 15.0).clamp_min(2 ** -24).half()
    off = (lo / s.float()).half()
    q = torch.round(g / s.float()[..., None] - off.float()[..., None]).clamp(0, 15).to(torch.uint8).view(n, k)
    return q, s, off


def dequant(q, s, off):
    n, k = q.shape
    return ((q.float().view(n, k // GS, GS) + off.float()[..., None]) * s.float()[..., None]).view(n, k)


def pack_u8(q):
    return (q[:, 0::2] | (q[:, 1::2] << 4)).contiguous()


def pack_int_zp(zp):
    n, g = zp.shape
    z = zp.to(torch.int32).t().contiguous().view(g, n // 8, 8)
    out = torch.zeros(g, n // 8, dtype=torch.int32, device=zp.device)
    for i in range(8):
        out |= (z[..., i] & 0xF) << (4 * i)
    return out.t().contiguous()


def _prepare(t, n, k, ws, ins, int_scale):
    orig = HT.LayerConfig
    def patched(**kw):
        kw.setdefault("use_int_weight_scale", int_scale)
        return orig(**kw)
    HT.LayerConfig = patched
    try:
        return prepare_and_transform_humming_tensors(
            t, n, k, ws, ins, pad_n_to_multiple=256, pad_k_to_multiple=128,
            torch_dtype=torch.float16, device=DEV,
        )
    finally:
        HT.LayerConfig = orig


def rel(a, b):
    return ((a.float() - b.float()).pow(2).mean().sqrt() / b.float().pow(2).mean().sqrt()).item()


def timeit(fn, budget_ms=250.0):
    fn()
    torch.cuda.synchronize()
    st, en = torch.cuda.Event(True), torch.cuda.Event(True)
    st.record(); fn(); en.record()
    torch.cuda.synchronize()
    one = st.elapsed_time(en)
    n = max(5, min(100, int(budget_ms / max(one, 1e-3))))
    for _ in range(3):
        fn()
    st.record()
    for _ in range(n):
        fn()
    en.record()
    torch.cuda.synchronize()
    return st.elapsed_time(en) / n * 1000.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ms", default="640,768,1024,2048")
    a = ap.parse_args()
    ms = [int(x) for x in a.ms.split(",")]
    print(f"GPU: {torch.cuda.get_device_name(0)} sm={torch.cuda.get_device_capability(0)}")
    print(f"PyTorch: {torch.__version__} Triton: {__import__('triton').__version__}")

    # Accuracy check once on 19968x6656 M=640
    n, k = 19968, 6656
    g = torch.Generator(device=DEV).manual_seed(0)
    w = torch.randn(n, k, device=DEV, generator=g) * 0.02
    w[:, ::97] *= 6
    q, s, off = meta_quant(w)
    gx = torch.Generator(device=DEV).manual_seed(1)
    x = torch.randn(640, k, device=DEV, generator=gx)
    x[:, ::131] *= 20
    x = x.half()
    sc_ref = (x.float().abs().amax(-1, keepdim=True) / 127.0).clamp_min(2 ** -24).half().float()
    ref_b = torch.round(x.float() / sc_ref).clamp(-127, 127) * sc_ref @ dequant(q, s, off).t()
    qd_et = ET.pack_q4_zpf16_linear(pack_u8(q))
    c_et, s_et, gs_et = ET.int8_act_quant(x, GS)
    y_et = ET.gemm_prefill(c_et, s_et, gs_et, qd_et, s, off, out_dtype=torch.float16)
    print(f"ET triton accuracy vs exact W4A8 ref (19968x6656 M=640): rel={rel(y_et, ref_b):.3e}")
    y_gu = ET.gate_up_prefill(c_et, s_et, gs_et, qd_et, s, off, out_dtype=torch.float16, swiglu_fp32=True)
    y_gu_ref = (y_et[:, :n//2].float() * torch.sigmoid(y_et[:, :n//2].float()) * y_et[:, n//2:].float()).half()
    print(f"ET gated vs unfused silu_mul_fp32: rel={rel(y_gu, y_gu_ref):.3e}")
    del w, q, s, off, x, ref_b, qd_et, y_et, y_gu, y_gu_ref

    print("\n== SPEED (us; CUDA events; end-to-end incl. quant + correction where applicable) ==")
    print(f"{'shape':>11s} {'M':>5s} {'fp16':>8s} {'v8_ctf':>8s} {'v8_c':>8s} {'i8_c':>8s} {'et_tri':>8s} | {'ctf':>6s} {'v8_g':>6s} {'i8_g':>6s} {'et_g':>6s} {'wq':>5s} {'eq':>5s}")

    totals = {m: dict(fp16=0.0, v8_ctf=0.0, v8_c=0.0, i8_c=0.0, et_tri=0.0) for m in ms}
    for n, k in SHAPES:
        g = torch.Generator(device=DEV).manual_seed(0)
        w = torch.randn(n, k, device=DEV, generator=g) * 0.02
        w[:, ::97] *= 6
        q, s, off = meta_quant(w)
        zp_f = (-off.float()).half()
        pk_u8 = pack_u8(q)
        pk_i32 = pk_u8.view(torch.int32)
        locks = torch.zeros(2048, dtype=torch.int32, device=DEV)

        # fp16 base
        ws16 = HummingWeightSchema(b_dtype=dtypes.uint4, bs_dtype=dtypes.float16,
                                   weight_scale_group_size=GS, has_zero_point=True, is_fp_zero_point=True)
        fcfg, ft = _prepare({"weight": pk_i32, "weight_scale": s, "zero_point": zp_f},
                            n, k, ws16, HummingInputSchema(a_dtype=dtypes.float16), None)

        # v8 (shares ft)
        v8_cfg = W.make_int8_config(fcfg, True)
        zi, v8_zp = W.int_zero_point(zp_f)
        v8_w = ft["weight"].view(fcfg.shape_k // 32, fcfg.shape_n * 4)
        v8_corr = ((zi.float() - zp_f.float()) * s.float()).t().contiguous()
        v8_tune = W.tuning_for(v8_cfg)

        # i8 (native int8 layout)
        ws8 = HummingWeightSchema(b_dtype=dtypes.uint4, bs_dtype=dtypes.float16,
                                  weight_scale_group_size=GS, has_zero_point=True, is_fp_zero_point=False)
        i8_cfg, i8_t = _prepare({"weight": pk_i32, "weight_scale": s, "zero_point": pack_int_zp(zi)},
                                n, k, ws8, HummingInputSchema(a_dtype=dtypes.int8), False)
        i8_tune = W.tuning_for(i8_cfg)

        # ET triton
        qd_et = ET.pack_q4_zpf16_linear(pk_u8)

        for m in ms:
            gx = torch.Generator(device=DEV).manual_seed(1)
            x = torch.randn(m, k, device=DEV, generator=gx).half()
            qw, gsw, sw = W.quant_rows(x, True)
            qi, gsi, si = W.quant_rows(x, False)
            ce, se, gse = ET.int8_act_quant(x, GS)

            t_fp16 = timeit(lambda: humming_forward(fcfg, inputs=x, weight=ft["weight"],
                                                    weight_scale=ft["weight_scale"], zero_point=ft["zero_point"],
                                                    locks=locks))
            t_wq = timeit(lambda: W.quant_rows(x, True))
            t_eq = timeit(lambda: ET.int8_act_quant(x, GS))
            t_v8g = timeit(lambda: humming_forward(v8_cfg, inputs=qw, weight=v8_w,
                                                   weight_scale=ft["weight_scale"], zero_point=v8_zp,
                                                   input_scale=sw.view(-1, 1), locks=locks, tuning_config=v8_tune))
            y_tmp = torch.empty((m, n), dtype=torch.float16, device=DEV)
            t_ctf = timeit(lambda: W.correct_tf_(y_tmp, gsw, ft["weight_scale"], ft["zero_point"], True))
            t_c = timeit(lambda: W.correct_(y_tmp, gsw, v8_corr))
            t_i8g = timeit(lambda: humming_forward(i8_cfg, inputs=qi, weight=i8_t["weight"],
                                                   weight_scale=i8_t["weight_scale"], zero_point=i8_t["zero_point"],
                                                   input_scale=si.view(-1, 1), locks=locks, tuning_config=i8_tune))
            # warmup autotune for ET
            _ = ET.gemm_prefill(ce, se, gse, qd_et, s, off, out_dtype=torch.float16)
            t_etg = timeit(lambda: ET.gemm_prefill(ce, se, gse, qd_et, s, off, out_dtype=torch.float16))

            t_v8_ctf = t_wq + t_v8g + t_ctf
            t_v8_c = t_wq + t_v8g + t_c
            t_i8_c = t_wq + t_i8g + t_c
            t_et_tri = t_eq + t_etg

            for kname, val in (("fp16", t_fp16), ("v8_ctf", t_v8_ctf), ("v8_c", t_v8_c),
                               ("i8_c", t_i8_c), ("et_tri", t_et_tri)):
                totals[m][kname] += val

            print(f"{n}x{k:>4d} {m:5d} {t_fp16:8.1f} {t_v8_ctf:8.1f} {t_v8_c:8.1f} {t_i8_c:8.1f} {t_et_tri:8.1f} | "
                  f"{t_ctf:6.1f} {t_v8g:6.1f} {t_i8g:6.1f} {t_etg:6.1f} {t_wq:5.1f} {t_eq:5.1f}", flush=True)

            if n == 19968:
                # Also measure silu_mul vs fused gate_up
                y_u = ET.gemm_prefill(ce, se, gse, qd_et, s, off, out_dtype=torch.float16)
                t_silu = timeit(lambda: F.silu(y_u[:, :n//2]) * y_u[:, n//2:])
                _ = ET.gate_up_prefill(ce, se, gse, qd_et, s, off, out_dtype=torch.float16, swiglu_fp32=True)
                t_gu = timeit(lambda: ET.gate_up_prefill(ce, se, gse, qd_et, s, off, out_dtype=torch.float16, swiglu_fp32=True))
                print(f"  [fused gate_up M={m}] et_tri+silu={t_etg+t_silu:.1f} (silu={t_silu:.1f}) vs et_gu={t_gu:.1f} (+eq={t_eq+t_gu:.1f})", flush=True)

        del w, q, s, off, ft, i8_t, qd_et, v8_zp, v8_corr
        torch.cuda.empty_cache()

    print("\n== SUM PER LAYER-PART (all 5 projections, us) ==")
    for m in ms:
        d = totals[m]
        fp = d["fp16"]
        print(f"M={m:4d}: fp16={fp:7.1f} | v8_ctf={d['v8_ctf']:7.1f} ({fp/d['v8_ctf']:.2f}x) | "
              f"v8_c={d['v8_c']:7.1f} ({fp/d['v8_c']:.2f}x) | i8_c={d['i8_c']:7.1f} ({fp/d['i8_c']:.2f}x) | "
              f"et_tri={d['et_tri']:7.1f} ({fp/d['et_tri']:.2f}x)")


if __name__ == "__main__":
    main()

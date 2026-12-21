# Quick lossless compressibility / uniqueness probe on TP2 o_proj + down_proj FP16 partials.
# Appended onto muse_pov_probe copy for one-shot run.
import json as _j, zlib as _zl, numpy as _np

def _uniq_stats(p0, p1, kind, li):
    t = p0.contiguous()  # [M, 6656] float16
    raw = t.view(torch.uint16).cpu().numpy()
    total = raw.size
    uniq = int(_np.unique(raw).size)
    # exact zeros (both +0.0 = 0x0000 and -0.0 = 0x8000)
    z_exact = float(((raw & 0x7FFF) == 0).mean())
    # byte-plane uniqueness (high byte = sign+exp+2 mant, low byte = 8 mant)
    b = raw.view(_np.uint8).reshape(-1, 2)
    hi_uniq = int(_np.unique(b[:, 1]).size)
    lo_uniq = int(_np.unique(b[:, 0]).size)
    # top-16 / top-256 value coverage
    _, counts = _np.unique(raw, return_counts=True)
    counts.sort()
    top16 = float(counts[-16:].sum() / total)
    top256 = float(counts[-256:].sum() / total)
    # zlib fast (level 1) on raw vs byte-shuffled (hi plane then lo plane)
    raw_bytes = raw.tobytes()
    shuf_bytes = _np.ascontiguousarray(b[:, 1]).tobytes() + _np.ascontiguousarray(b[:, 0]).tobytes()
    z_raw = len(_zl.compress(raw_bytes, 1)) / len(raw_bytes)
    z_shuf = len(_zl.compress(shuf_bytes, 1)) / len(shuf_bytes)
    # INT8 gs=32 quantized byte entropy check
    tf = t.float()
    tg = tf.view(tf.shape[0], -1, 32)
    sc = (tg.abs().amax(-1, keepdim=True) / 127.0).clamp_min(2 ** -24).half().float()
    q8 = torch.round(tg / sc).clamp(-127, 127).to(torch.int8).cpu().numpy()
    q8_uniq = int(_np.unique(q8).size)
    q8_bytes = q8.tobytes()
    z_q8 = len(_zl.compress(q8_bytes, 1)) / len(q8_bytes)
    return {
        "layer": li, "kind": kind,
        "total": total, "uniq": uniq, "uniq_frac": uniq / total,
        "zero_frac": z_exact,
        "hi_uniq": hi_uniq, "lo_uniq": lo_uniq,
        "top16": top16, "top256": top256,
        "zlib_raw": z_raw, "zlib_shuf": z_shuf,
        "q8_uniq": q8_uniq, "zlib_q8": z_q8,
    }

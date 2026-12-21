# TP2 All-Reduce Partial-Sum Wire-Compression Probe Summary

Captured on `inference_machine` (`TP2`, `n=2048` chunk, `part 0`, rank 0, real 5,391-token mixed prose+code+math prompt from `lulakien/muse-glimmer-1.5-30b-rtx3090` `bench/texts.py`) across all **52 layers × 2 projections (`o_proj` + `down_proj`) = 104 tensors**.

Hook script: `../scripts/muse_pov_probe.py` (latest variant). Latest raw JSON: `ar_probe_latest.json`.

## Activation characteristics (Round 1)

| Metric | `o_proj` (52) | `down_proj` (52) | All (104) |
|---|---:|---:|---:|
| `crest_p50` (`amax / rms`, median / max) | 36.25 / 60.12 | 29.23 / 64.16 | 32.34 / 64.16 |
| `crest_max` (`amax / rms`, median / max) | 41.81 / 63.27 | 46.68 / 79.77 | 44.38 / 79.77 |
| TP cancellation `(\|p0\|+\|p1\|)/\|p0+p1\|` (median / max) | 1.335 / 1.438 | 1.316 / 1.372 | 1.324 / 1.438 |

Worst outlier layers: `L09 down_proj` (`crest_p50=64.2`), `L08 o_proj` (`60.1`), `L04 down_proj` (`crest_max=79.8`), `L02 o_proj` (`54.7`).

## Complete grid across all 4 probe rounds (all 104 tensors, rel RMS vs exact FP16 `p0 + p1`)

| Format | Bytes/elem | vs FP16 | 64K TX / GPU | Median | p95 | Max | Round |
|---|---:|---:|---:|---:|---:|---:|---|
| FP16 (baseline) | 2.000 | 1.000× | 90.7 GB | 0.00% | 0.00% | 0.00% | — |
| **INT8 gs=16** (+fp16 scale) | 1.125 | **0.563×** | 51.0 GB | **0.60%** | **0.71%** | **0.74%** | 3, 4 |
| **INT8 gs=8** (+E8M0 scale) | 1.125 | **0.563×** | 51.0 GB | **0.66%** | **0.80%** | **0.82%** | 4 |
| **INT8 gs=32** (+fp16 scale) | 1.063 | **0.531×** | 48.2 GB | **0.84%** | **1.01%** | **1.04%** | 3, 4 |
| **INT8 gs=16** (+E8M0 scale) | 1.063 | **0.531×** | 48.2 GB | **0.90%** | **1.09%** | **1.11%** | 4 |
| **INT8 gs=64** (+fp16 scale) | 1.031 | **0.516×** | 46.8 GB | **1.17%** | **1.39%** | **1.47%** | 1, 2, 3 |
| INT8 gs=16 (+E4M3 + fp16 macro*) | 1.063 | 0.531× | 48.2 GB | 1.28% | 1.58% | 1.77% | 4 |
| INT8 gs=8 (+E4M3 + fp16 macro*) | 1.125 | 0.563× | 51.0 GB | 1.31% | 1.56% | 1.75% | 4 |
| FP8 E4M3 gs=16 (+fp16 scale) | 1.125 | 0.563× | 51.0 GB | 1.51% | 1.81% | 1.91% | 3 |
| INT8 gs=128 (+fp16 scale) | 1.016 | 0.508× | 46.1 GB | 1.60% | 1.93% | 2.08% | 1, 2 |
| FP8 E4M3 gs=32 (+fp16 scale) | 1.063 | 0.531× | 48.2 GB | 1.64% | 1.95% | 2.08% | 3 |
| FP8 E4M3 gs=64 (+fp16 scale) | 1.031 | 0.516× | 46.8 GB | 1.71% | 2.04% | 2.20% | 2, 3 |
| FP8 E4M3 gs=128 (+fp16 scale) | 1.016 | 0.508× | 46.1 GB | 1.79% | 2.12% | 2.28% | 1, 2 |
| FP8 E4M3 per-token | 1.000 | 0.500× | 45.3 GB | 2.19% | 2.47% | 2.57% | 1, 2 |
| INT4 gs=4 asym (+fp16 s, min) | 1.500 | 0.750× | 68.0 GB | 2.63% | 2.94% | 3.01% | 4 (INT4) |
| INT6 gs=32 (+fp16 scale) | 0.813 | 0.406× | 36.8 GB | 3.07% | 4.03% | 4.22% | 2 |
| INT8 gs=8 (+raw E4M3 scale) | 1.125 | 0.563× | 51.0 GB | 3.60% | 7.16% | 8.38% | 4 |
| INT4 gs=8 asym (+fp16 s, min) | 1.000 | 0.500× | 45.3 GB | 4.39% | 4.99% | 5.15% | 4 (INT4) |
| INT4 gs=4 sym (+fp16 scale) | 1.000 | 0.500× | 45.3 GB | 4.82% | 5.34% | 6.05% | 4 (INT4) |
| INT4 gs=4 sym (+fp8 scale) | 0.750 | 0.375× | 34.0 GB | 5.53% | 7.86% | 13.05% | 4 (INT4) |
| INT4 gs=16 asym (+fp16 s, min) | 0.750 | 0.375× | 34.0 GB | 6.09% | 7.29% | 7.80% | 2, 2b |
| INT8 per-token (+fp16 scale) | 1.000 | 0.500× | 45.3 GB | 6.22% | 9.32% | 10.97% | 1 |
| INT4 gs=8 sym (+fp16 scale) | 0.750 | 0.375× | 34.0 GB | 6.53% | 7.18% | 8.70% | 4 (INT4) |
| INT4 gs=8 sym (+fp8 scale) | 0.625 | 0.313× | 28.3 GB | 6.99% | 8.32% | 12.28% | 4 (INT4) |
| FP4 E2M1 gs=16 (+fp16 scale) | 0.625 | 0.313× | 28.3 GB | 7.88% | 8.54% | 9.38% | 2b |
| FP4 E2M1 gs=16 (+fp8 scale) | 0.563 | 0.281× | 25.5 GB | 8.11% | 9.11% | 10.56% | 2b |
| INT4 gs=16 sym (+fp16 scale) | 0.625 | 0.313× | 28.3 GB | 8.33% | 9.64% | 11.59% | 2 |
| INT4 gs=32 asym (+fp16 s, min) | 0.625 | 0.313× | 28.3 GB | 8.39% | 10.30% | 11.52% | 2 |
| FP4 E2M1 gs=32 (+fp16 scale) | 0.563 | 0.281× | 25.5 GB | 9.30% | 10.22% | 11.13% | 2b |
| INT4 gs=32 sym (+fp16 scale) | 0.563 | 0.281× | 25.5 GB | 10.63% | 12.53% | 15.39% | 2 |

*\*Note: dividing the FP16 macro-scale by `127 × 448` pushed smaller rows into subnormal FP16, reducing effective precision in `f8m`.*

## Conclusion

- **INT8 gs=32 (+fp16 scale)** (`0.84%` median, `1.04%` max, `0.531×` bytes) and **INT8 gs=16 (+fp16 scale)** (`0.60%` median, `0.74%` max, `0.563×` bytes) dominate the entire frontier.
- **FP8 E4M3** hits a ~1.5% 3-bit mantissa floor across group sizes (only beats INT8 at per-token, where outliers crush uniform INT8).
- **E8M0** power-of-2 exponent scales fix raw E4M3 underflow and nearly tie `fp16` scales at equal bytes (`INT8 gs=8 + E8M0` = `0.66%` vs `INT8 gs=16 + fp16` = `0.60%` at `0.563×`).
- **4-bit formats (INT4/FP4)** are either too noisy (4.4–10.6%) or dominated by scale overhead (`INT4 gs=4 asym` = `0.750×` bytes at `2.63%` error).

---

## Round 5: Value Uniqueness, Sparsity & Codebook / Lossless Compressibility

Script: `../scripts/uniq_helper.py` + `../scripts/muse_pov_uniq.py`. Raw JSON: `ar_uniq_probe.json`.

Sampled 16 tensors (`L00, L08, L16, L24, L32, L40, L48, L51`, both `o_proj` and `down_proj`; each `640 × 6,656 = 4,259,840` FP16 values):

| Metric | Median across 16 tensors | Range / note |
|---|---:|---|
| Unique FP16 bit patterns | **29,263** (`0.69%`) | `21,959–33,134` (~45% of all 65,536 FP16 values appear) |
| Exact zeros (`±0.0`) | **0.00%** | No sparsity |
| Top 16 values share | **0.36%** | `0.33–0.38%` |
| Top 256 values share | **5.35%** | `4.80–5.59%` |
| Low byte (mantissa) unique | **256 / 256** | Effectively uniform noise |
| High byte (sign+exp+2 mant) unique | **136 / 256** | `94–167` (modest exponent concentration) |
| `zlib -1` on raw FP16 | **0.927×** | Only **7.3%** saved |
| `zlib -1` on byte-shuffled FP16 | **0.873×** | Only **12.7%** saved (exponent plane only) |
| `zlib -1` on `INT8 gs=32` | **0.963×** | Only **3.7%** left (near max entropy) |

### Codebook-index approach — **non-starter**

Considered sending compact **codebook indices** instead of raw numeric values on the wire (exact-value dictionary mapping frequent FP16 bit patterns to short indices). The measurements kill that idea for lossless compression:
- A 256-entry (8-bit index) exact-value codebook covers only **5.35%** of the elements; a 16-entry (4-bit) codebook covers **0.36%**.
- Mantissa low bytes are completely uniform (`256/256`), and even byte-shuffled `zlib -1` only reaches `0.873×` (12.7% saved) — far below the complexity/compute cost.
- Once quantized to `INT8 gs=32`, entropy coding barely moves it (`0.963×`), meaning uniform grouped INT8 is already near-optimal packing. (A *lossy* non-uniform / k-means codebook would just reinvent scalar VQ with lookup overhead and still wouldn't beat `INT8 gs=32`'s `0.84%` error and trivial arithmetic.)


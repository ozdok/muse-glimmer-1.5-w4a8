# Muse Glimmer 1.5 30B — W4A8 Prefill Fix & INT8 Wire-Compressed TP2 All-Reduce

Fixes a prefill regression in `lulakien/muse-glimmer-1.5-30b-rtx3090`'s W4A8 overlay (`correct_tf_()`), adds a standalone BSD-3-Clause port of Meta ExecuTorch's Triton `q4_zpf16_a8` kernels, and adds `INT8 gs=16` wire compression for TP2 copy-engine all-reduces on PCIe-limited setups — benchmarked on `inference_machine` (`RTX 3090` on **PCIe Gen4 x4** + `RTX 3090 Ti` on **PCIe Gen4 x8**, TP2, no NVLink/P2P, `gpu_unlock` loaded).

**Bottom line:** On `inference_machine`, combining the W4A8 fix with `INT8 gs=16` AR wire compression cuts 64K cold TTFT from **24.6 s → 15.1–15.9 s** (`1.54–1.63×` faster than `fp16_base` W4A16, and **33% lower TTFT** than a 2× Gen4 x8 reference box at `5.22 / 22.5 s`) while matching `fp16_base` at `NLL = 0.9408` and passing 3/3 needles + tool-call parity.

- **Date:** 2026-12-19
- **Upstream base repo (required, untouched):** [`lulakien/muse-glimmer-1.5-30b-rtx3090`](https://github.com/lulakien/muse-glimmer-1.5-30b-rtx3090) @ commit `e3e26fd8eae6a920f77ea10eb5de5157c9ed8edf` (Apache-2.0)
- **ExecuTorch kernel source:** [`pytorch/executorch`](https://github.com/pytorch/executorch) (BSD-3-Clause; see `THIRD_PARTY_NOTICES.md`)
- **Pinned image:** `vllm/vllm-openai@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286` (vLLM `0.1.dev26393+gf247de72b`)
- **`inference_machine` hardware:**
  - GPU 0: RTX 3090 (370 W cap, **PCIe Gen4 x4**)
  - GPU 1: RTX 3090 Ti (450 W cap, **PCIe Gen4 x8**)
  - Driver `595.112.07`, CUDA `13.2`, `gpu_unlock` kernel module loaded, 62 GiB host RAM

### Quickstart

**Prerequisites:** A 2-GPU TP2 host (tested on 24 GB RTX 3090 / 3090 Ti) with Docker + NVIDIA Container Toolkit, and Meta's INT4 checkpoints downloaded under `${MODELS_DIR:-$HOME/models}`:
- `meta-models/Muse-Glimmer-1.5-30B-INT4` (upstream tested @ `a40eef9`) → `$MODELS_DIR/Muse-Glimmer-1.5-30B-INT4`
- `meta-models/Muse-Glimmer-1.5-30B-INT4-assistant` (upstream tested @ `1966a87`) → `$MODELS_DIR/Muse-Glimmer-1.5-30B-INT4-assistant`

```bash
git clone https://github.com/lulakien/muse-glimmer-1.5-30b-rtx3090 ../muse-glimmer-1.5-30b-rtx3090
git -C ../muse-glimmer-1.5-30b-rtx3090 checkout e3e26fd8eae6a920f77ea10eb5de5157c9ed8edf

# One-time conversion of Meta's INT4 checkpoints into humming format (0 mismatches in results/convert.log)
./scripts/convert.sh
# (accepts BASE_REPO_DIR=... and MODELS_DIR=... overrides)

# Default: W4A8 v8 + INT8 gs=16 AR (1.47M KV pool, 4.5K / 4.1K tok/s prefill)
docker compose up -d
# Optional overrides:
# BASE_REPO_DIR=/path/to/muse-glimmer-1.5-30b-rtx3090 MODELS_DIR=/path/to/models MODEL_CACHE_DIR=/path/to/cache docker compose up -d
# MUSE_W4A8_BACKEND=et docker compose up -d          # ExecuTorch Triton + INT8 gs=16 AR (606K KV, 4.8K / 4.3K t/s)
# MUSE_CE_AR_INT8=0 docker compose up -d             # bit-exact FP16 all-reduces
# MUSE_W4A8_PREFILL=0 docker compose up -d           # pure W4A16/FP16 compute
# MUSE_W4A8_ROWPAR_SCALE=global docker compose up -d # exact Meta global per-token scale on o_proj/down_proj
docker compose down
```

- API: `http://127.0.0.1:8030/v1` (override bind interface with `BIND_ADDR=0.0.0.0`), model `muse-glimmer-1.5-30b`, parsers `muse_glimmer`.
- Prefill batching: vLLM defaults `--max-num-batched-tokens` to `2048` with DFlash-2; `pov` splits any eager chunk `≥ MUSE_POV_MIN_TOKENS` (`1024`) into `MUSE_POV_SPLITS=3` parts (`640 / 768 / 640`). Each part enters W4A8 when rows `≥ MUSE_W4A8_MIN_M` (`512`).
- Model prep: `scripts/convert.sh` converts Meta's INT4 checkpoints into `muse-glimmer-1.5-30b-w4a16`, `muse-glimmer-1.5-30b-w4a16-lmh4-emb4` (hard-linked), and `muse-glimmer-1.5-30b-dflash2-w4a16` under `${MODELS_DIR:-$HOME/models}` (verified 0 mismatches in `results/convert.log`).

---

## Directory Layout

Matches the live compose overlay layout 1:1 (plus `scripts/` and `results/ar_probe_*`):

```
muse-glimmer-1.5-w4a8-repo/
├── README.md                          # This document
├── LICENSE                            # Apache-2.0
├── THIRD_PARTY_NOTICES.md             # BSD-3-Clause (ExecuTorch) & Apache-2.0 attributions
├── docker-compose.yml                 # Verified TP2 compose (defaults to MUSE_W4A8_BACKEND=v8)
├── et_triton_w4a8.py                  # Standalone BSD-3-Clause port of Meta ExecuTorch Triton q4_zpf16_a8
├── patches/
│   ├── w4a8/
│   │   └── humming.py                 # Fixed _W4A8Linear (v8 precomp corr + et ExecuTorch backend)
│   └── pov/
│       ├── cear.py                    # Allows uint8 packed buffers via start()/finish_parts()
│       └── muse_pov.py                # Fused gate_up+SwiGLU (et) + INT8 gs=16/32/64 wire AR compression
├── scripts/
│   ├── convert.sh                     # Meta INT4 -> humming W4A16/lmh4-emb4/dflash2 conversion + verify
│   ├── run_bench.sh                   # Runs scripts/bench_w4a8_all.py on GPU 0 inside pinned image
│   ├── bench_w4a8_all.py              # Microbench: fp16 vs v8_ctf vs v8_c vs i8_c vs et_tri vs et_gu
│   ├── muse_pov_probe.py              # Latest TP2 partial-sum outlier & wire-compression probe hook
│   ├── uniq_helper.py                 # Value-uniqueness / sparsity / zlib compressibility helper
│   ├── muse_pov_uniq.py               # Hook wrapper running uniq_helper.py across 16 sampled tensors
│   └── kl_prompt_check.py             # Exact-support /inference/v1/generate KL harness (33,315 tokens)
└── results/
    ├── convert.log                    # Exact conversion & verify_conversion output (0 mismatches)
    ├── bench_w4a8_all.log             # Exact microbench stdout from inference_machine GPU 0
    ├── ar_probe_summary.md            # All 5 TP2 partial-sum wire-compression & uniqueness rounds
    ├── ar_probe_latest.json           # Raw 104-tensor JSON from Round 4 (i8 g16/g32/g8_f8*/e8m0)
    ├── ar_uniq_probe.json             # Raw 16-tensor JSON from Round 5 (uniqueness / zlib / codebook check)
    ├── fp16_base/                     # TP2 INT4-weight / FP16-activation (W4A16) baseline, FP16 AR (NOT full FP16 weights)
    ├── v8_fixed/                      # End-to-end TP2 W4A8 v8, FP16 AR
    ├── et_triton/                     # End-to-end TP2 W4A8 et, FP16 AR
    ├── fp16_cei8_g16/                 # TP2 INT4-weight / FP16-activation (W4A16), INT8 gs=16 AR (NOT full FP16 weights)
    ├── v8_cei8_g16/                   # End-to-end TP2 W4A8 v8, INT8 gs=16 AR (default)
    ├── et_cei8_g16/                   # End-to-end TP2 W4A8 et, INT8 gs=16 AR (fastest prefill)
    └── kl_check/                      # Exact-support KL vs W4A16 fp16_base (corpus.json, ref + 4 .npz, report.txt)
```

> **Naming note:** `fp16_base` and `fp16_cei8_g16` use the **INT4-quantized weights** (`muse-glimmer-1.5-30b-w4a16-lmh4-emb4`, `W4A16`) with **FP16 activations** — they are **not** the full unquantized FP16/BF16 model. Throughout this doc, "fp16" labels refer strictly to **activation/all-reduce precision** on the INT4 checkpoint.

---

## Key Findings (Summary)

### 1. Upstream's W4A8 rejection had two causes — one bug, one missing benchmark

In `lulakien/muse-glimmer-1.5-30b-rtx3090` (upstream files referenced below live in that repo, not here):
- **Quality (upstream `results/w4a8/k1_kl_report.txt`):** W4A8 prefill vs FP16 activations measured **+0.012 nats KL** (`0.1959 → 0.2082`, +6.3%; `code` +19.6%, `gen` +21.1%, top-1 `87.41% → 86.66%`, −0.76 pp) against Meta's BF16 reference. `code` NLL was actually *closer* to BF16 under W4A8 (`0.8958` vs `0.8995` BF16 vs `0.8889` FP16). Note: Meta's INT4 checkpoint is QAD-trained against a BF16 teacher through dynamic per-token symmetric INT8 activation noise, so removing the quantizer at inference (FP16 activations) removes ~5.7–6.4% per-layer RMS noise and naturally lands slightly closer to BF16. Also, the corpus's `gen` slice (98K tokens) was generated by the FP16 serve.
- **Speed (upstream `results/w4a8/r2_{base,w4a8}/ttft2.log`):** Cold TTFT regressed from `5.22 → 6.93 s` (16K) and `22.5 → 29.4 s` (64K) — despite `run2.log` showing ~1.35× faster isolated GEMMs.
  - **Gap 1:** Upstream `tests/w4a8_bench.py` timed `v8` with `correct_()` (precomputed contiguous FP32 correction `[G, N]`) and called `correct_tf_()` once in `accuracy()`, but never timed `correct_tf_()`. Upstream `results/w4a8/run2.log` is from the older stock `i8zp`/`i8nozp` bench rather than a `v8` / `correct_tf_()` timing run.
  - **Root cause:** `correct_tf_()` recomputes `(rint(zp) - zp) * s` inside a `G`-iteration loop per `BM=64` tile using non-coalesced stride-8 permuted column reads (`rn - (rn % 64) + 8 * ((rn % 64) % 8) + (rn % 64) // 8`). On `6656×9984` (`down_proj`), **`correct_tf_()` alone took 1,757 µs at M=640 and 5,518 µs at M=2048** — ~3× slower than the entire INT8 GEMM (`448 µs`).

### 2. Wiring precomputed `correct_()` into serving + porting Meta's ExecuTorch Triton kernels

Standalone port `et_triton_w4a8.py` adapts Meta's BSD-3-Clause Triton kernels from `pytorch/executorch`:
- `backends/cuda/triton/kernels/q4_zpf16_a8_quantized_gemm.py` (`pack_q4_zpf16_linear`)
- `backends/cuda/triton/kernels/int8_act_quant.py` (exact residual-corrected per-token INT8 quant)
- `backends/cuda/triton/kernels/q4_zpf16_a8_prefill_gemm.py` (centered codes `16*(q-8)` + `tf32x3` offset dot + INT8 dot + magic I2F in one kernel, zero separate correction pass)
- `backends/cuda/triton/kernels/q4_zpf16_a8_gated_gemm.py` (fused `gate_up + SwiGLU` with `swiglu_fp32=True`)

Changes made vs upstream ExecuTorch:
- Parameterized output dtype (`float16` / `bfloat16` instead of hardcoded `bfloat16` in the prefill store and wrapper allocations; the gated kernel already used `Y.dtype.element_ty` inside `_silu_mul`).
- Added optional `amax` argument to `int8_act_quant` for TP2 `MUSE_W4A8_ROWPAR_SCALE=global`.
- Separated `M_BUCKET` values for `640`, `768`, `1024`, `2048`, `4096`.
- In `patches/w4a8/humming.py`:
  - Cloned raw `source_tensors["weight"|"weight_scale"|"zero_point"]` **before** `_hm.prepare_and_transform_humming_tensors()` (which mutates `source_tensors` in place — caught during bring-up when `qkv_proj` emitted `[640, 416]` instead of `[640, 2304]`) and added shape assertions.
  - Added `MUSE_W4A8_BACKEND=v8|et`, `MUSE_W4A8_FUSED_GATE_UP=1`, `MUSE_W4A8_PRECOMP_CORR=1`.
  - In `v8` mode: precomputes contiguous FP32 `self.corr = ((zi - zp) * s).t().contiguous()` (~200 MB/GPU total) and calls `correct_()` instead of `correct_tf_()` (upstream's `tests/w4a8_bench.py` already used this precomputed form; this change wires it into the serving path).
  - Kept upstream's one-shot weakref quant cache between `qkv_proj` and `output_gate_proj`.
- In `patches/pov/muse_pov.py`: dispatches `w4a8.forward_gate_up(mlp.gate_up_proj, h2)` when `MUSE_W4A8_BACKEND=et` and `MUSE_W4A8_FUSED_GATE_UP=1`.

#### Microbench on `inference_machine` GPU 0 (RTX 3090, sm_86, sum across all 5 TP2 shapes, µs)

Source: `results/bench_w4a8_all.log` (full per-shape breakdown inside).

| M | `fp16` | `v8_ctf` (upstream) | `v8_c` (fixed) | `i8_c` | `et_tri` (ExecuTorch Triton) |
|---:|---:|---:|---:|---:|---:|
| 640 | 2,545.0 | 4,271.5 (0.60×) | 2,032.2 (1.25×) | 1,976.4 (1.29×) | **1,858.7 (1.37×)** |
| 768 | 3,070.1 | 5,117.9 (0.60×) | 2,460.5 (1.25×) | 2,361.4 (1.30×) | **2,282.6 (1.35×)** |
| 1024 | 4,100.7 | 6,698.5 (0.61×) | 3,178.9 (1.29×) | 3,064.5 (1.34×) | **2,804.7 (1.46×)** |
| 2048 | 8,176.1 | 13,228.9 (0.62×) | 6,230.3 (1.31×) | 6,015.8 (1.36×) | **5,412.7 (1.51×)** |

- `et_tri` fused `gate_up` (`19968×6656`) matched unfused `silu_mul_fp32` **bitwise** (`rel = 0.000e+00`) while removing the separate `silu_and_mul` kernel (`86.8 µs` at M=640, `261.8 µs` at M=2048).
- Real safetensors accuracy check across all 5 TP2 shapes (`q_proj`, `gate_proj`, `o_proj`, `mlp.gate_proj`, `down_proj` at M=640, 768): **`rel = 2.074–2.078e-4`** vs exact FP32 W4A8 ref (tighter than `v8`'s `3.65e-4`; `results/bench_w4a8_all.log` archives the `19968×6656 M=640` row at `rel=2.074e-04`).

*(Note on `muse-inference` / Helion CuTe kernels: `pytorch/executorch` commit `3e25016`, PR #26958 targets SM120 and SM89 only, falls back to Triton above M=128–512 on SM89, and measured +3.5% over Triton at 32K on RTX 4090. `muse-inference` itself is strictly single-GPU — `cuDeviceGet(..., 0)`.)*

### 3. Why `inference_machine` TP2 prefill still hits ~24.4 s at 64K (all three arms)

Source: `results/{fp16_base,v8_fixed,et_triton}/` (262K max len, DFlash-2 k=7, `util=0.94`, `OMP_NUM_THREADS=1`). Boot times and KV-pool sizes are recorded from `docker logs` at launch (not archived in `results/`).

| Arm | Boot | 16K cold TTFT | 64K cold TTFT | NLL (840 tok) | Needles | Tool parity | KV pool (262K) |
|---|---:|---:|---:|---:|---|---|---:|
| `fp16_base` (`W4A16`) | ~50s | 5,874 ms (2,824 tok/s) | 24,566 ms (2,663 tok/s) | 0.9408 | — | — | 1,468,181 tok |
| **`v8_fixed` (default)** | **50s** | **5,836 ms (2,842 tok/s)** | **24,359 ms (2,686 tok/s)** | **0.9409** | **3/3, 3/3** | **PASS** | **1,457,669 tok (5.56×)** |
| `et_triton` (fused gate_up) | 85s | 5,850 ms (2,836 tok/s) | 24,404 ms (2,681 tok/s) | 0.9410 | 3/3, 3/3 | PASS | 637,730 tok (2.43×) |

**Bottleneck diagnosis (`nvidia-smi dmon` during 64K cold prefill):**
- `hostar_ce` / `cear.py` DMAs **uncompressed FP16 partial sums** of `o_proj` and `down_proj` (hidden `6,656 × 2 B = 13,312 B/token`) through `/dev/shm`.
- Over 64K (32 chunks × 2,048 tokens × 52 layers × 2 ARs): **`90.7 GB` TX + `90.7 GB` RX per GPU** (`75%` from the 39 SWA layers, `25%` from the 13 global layers; KV cache never crosses PCIe).
- GPU 0 (RTX 3090, **Gen4 x4**) saturates at **3.2–4.6 GB/s RX / 4.8–5.6 GB/s TX** (`90.7 GB / 24.4 s = 3.72 GB/s` sustained average).
- Switching `fp16_base → et_triton` dropped GPU wattage sharply — **GPU 0: `366 → 335 W` (`pviol` 29% → 0%)**, **GPU 1: `380 → 305 W` (`sm` 89% → 84%)** — proving both cards were spending less time computing and more time waiting on GPU 0's x4 link.
- Because `v8_fixed` matches `et_triton` on `inference_machine` TP2 wall-clock while keeping **1.46M KV tokens** (vs 638K), `docker-compose.yml` defaults to `MUSE_W4A8_BACKEND=v8`.

### 4. Wire-compression probe for the TP2 all-reduce

See `results/ar_probe_summary.md` for the full 4-round table across all 104 `o_proj`/`down_proj` partials (`n=2048`, real mixed prose+code+math prompt). Highlights:
- Outlier crest factor (`amax/rms`): median **`32.3×`**, max **`79.8×`**. TP cancellation: mild (median **`1.32×`**, max **`1.44×`**).
- **Best overall frontier:** **`INT8 gs=32` (+fp16 scale)** = `0.531×` bytes (`48.2 GB` at 64K), **`0.84%` median / `1.04%` max**; **`INT8 gs=16` (+fp16 scale)** = `0.563×` bytes (`51.0 GB`), **`0.60%` median / `0.74%` max**.
- **All 4-bit formats** (INT4 sym/asym, FP4 E2M1) were either too noisy (4.4–10.6%) or too large (`INT4 gs=4 asym` = `0.750×` bytes, `2.63%` error).
- **Raw FP8 E4M3** hits a ~1.5% mantissa floor across group sizes and underflows at `gs=8` scales; **`E8M0`** exponent scales fix underflow and nearly tie `fp16` scales at equal bytes (`INT8 gs=8 + E8M0` = `0.66%` vs `INT8 gs=16 + fp16` = `0.60%` at `0.563×`).
- **Exact-value codebook / lossless compression (Round 5) — non-starter:** across 16 sampled tensors (4.26M FP16 values each), ~29,263 unique FP16 bit patterns appear, exact zeros = `0.00%`, top-16 = `0.36%`, top-256 = `5.35%`, mantissa low bytes = `256/256` uniform. `zlib -1` reaches only `0.927×` raw / `0.873×` byte-shuffled / `0.963×` on `INT8 gs=32`. A codebook-index wire format is therefore a dead end; uniform grouped INT8 (`gs=32` or `gs=16`) is already near max entropy.

### 5. Breaking the Gen4 x4 wall: `INT8 gs=16` (+fp16 scale) wire compression

Patched `patches/pov/cear.py` (allows `torch.uint8` on `start()`/`finish_parts()` only) and `patches/pov/muse_pov.py` behind `MUSE_CE_AR_INT8=1` and `MUSE_CE_AR_INT8_GS=16` (default enabled in `docker-compose.yml`).

- **Packed row layout (`7,488 B/token`, `0.5625×` of FP16's `13,312 B`, 16-byte aligned):** `[H int8 codes][G fp16 scales]`. Reduces 64K TX/GPU from **`90.7 GB → 51.0 GB`**.
- **Rank symmetry:** `_pov_sandwich_i8_kernel` dequantizes **both** own and peer packed buffers, sums in FP32, and rounds once to FP16 (`a+b == b+a`) — bit-identical across TP ranks with zero extra memory pass.
- **Unit test (GPU 0, `640×6656`):** `_pack_i8_gs` is **bitwise exact** vs PyTorch ref (with `tl.math.div_rn`), **`22.3 µs`** pack / **`44.4 µs`** fused dequant+add+sandwich norm.

#### Complete 2×3 TP2 matrix on `inference_machine` (262K max len, DFlash-2 k=7)

*(Cold TTFT columns show the faster of 2 measured reps from `results/*/ttft2.log`.)*

| Compute backend | Wire AR | 16K cold TTFT | 64K cold TTFT | NLL (840 tok) | Needles | Tool parity | KV pool (262K) |
|---|---|---:|---:|---:|---|---|---:|
| `fp16_base` (W4A16) | FP16 (90.7 GB) | 5,874 ms (2,824 t/s) | 24,566 ms (2,663 t/s) | 0.9408 | — | — | 1,468,181 |
| `v8_fixed` (W4A8) | FP16 (90.7 GB) | 5,836 ms (2,842 t/s) | 24,359 ms (2,686 t/s) | 0.9409 | 3/3, 3/3 | PASS | 1,457,669 |
| `et_triton` (W4A8) | FP16 (90.7 GB) | 5,850 ms (2,836 t/s) | 24,404 ms (2,681 t/s) | 0.9410 | 3/3, 3/3 | PASS | 637,730 |
| `fp16_cei8_g16` (W4A16) | INT8 gs=16 (51.0 GB) | 4,503 ms (3,684 t/s) | 19,286 ms (3,392 t/s) | 0.9408 | — | — | 1,489,205 |
| **`v8_cei8_g16` (default)** | **INT8 gs=16 (51.0 GB)** | **3,673 ms (4,516 t/s)** | **15,914 ms (4,111 t/s)** | **0.9408** | **3/3, 3/3** | **PASS** | **1,468,181 (5.60×)** |
| **`et_cei8_g16` (fastest)** | **INT8 gs=16 (51.0 GB)** | **3,488 ms (4,756 t/s)** | **15,075 ms (4,340 t/s)** | **0.9408** | **3/3, 3/3** | **PASS** | **606,194 (2.31×)** |

- Lifting the PCIe x4 ceiling immediately unmasked the full W4A8 compute win: **`v8` is 1.23×/1.21× faster** and **`et` is 1.29×/1.28× faster** than W4A16 (`fp16_cei8_g16`).
- Relative to original `fp16_base`: **`v8_cei8_g16` is 1.60× / 1.54× faster** at full 1.47M KV; **`et_cei8_g16` is 1.68× / 1.63× faster** (and **33% lower TTFT / ~1.49× faster** than the repo author's 2× Gen4 x8 box at 5.22 / 22.5 s).
- All three `ce-i8 gs=16` arms match `fp16_base` at **`NLL = 0.9408`** (4 decimal places).

### 6. Long-prompt exact-support KL check (33,315 scored tokens)

Script: `scripts/kl_prompt_check.py`. Raw outputs: `results/kl_check/{corpus.json,ref_fp16_base.npz,*.npz,report.txt}`.

- **Method:** Started each config with `--enable-scale-out` and scored `/inference/v1/generate` using `sampling_params.prompt_logprob_token_ids` (top-20 reference support `K=20`, exact same coarsened KL lower-bound estimator as upstream `bench/kl_ref.py`).
- **Corpus (33,315 scored positions across 4 docs):** `mixed_texts` (550 tok, below `MUSE_POV_MIN_TOKENS=1024`, confirms FP16 baseline parity), `repo_docs_8k` (8,191 tok technical prose), `repo_code_8k` (8,191 tok Python/Triton), `long_mixed_16k` (16,383 tok single-context doc, bucketed `0–2K`, `2–8K`, `8–16K`).
- **Reference caveat:** Neither Meta's full BF16/FP16 weights nor upstream's `data/quality/corpus.jsonl` + `ref_bf16.npz` were present on `inference_machine`. The reference here is **`fp16_base` = INT4 weights with FP16 activations (`W4A16`) and bit-exact FP16 all-reduces** — **not** the full unquantized FP16/BF16 model. Distance from `fp16_base` isolates wire-compression drift and W4A8-vs-W4A16 drift directly (for true KL vs BF16, see upstream `lulakien/muse-glimmer-1.5-30b-rtx3090` `results/w4a8/k1_kl_report.txt`, where W4A16 was `195.87e-3` and W4A8 was `208.15e-3`, `Δ+12.28e-3`).

| Config | Slice | Rows | KL (`×1e-3`) | `\|Δlp\|` | `p99\|Δlp\|` | Top-1 | `ΔNLL` |
|---|---|---:|---:|---:|---:|---:|---:|
| **`fp16_cei8_g16`** (W4A16 + INT8 gs=16 AR) | **ALL** | 33,315 | **0.854** | **0.0163** | **0.2049** | **99.08%** | **+0.00135** |
| | `repo_docs_8k` | 8,191 | 0.374 | 0.0153 | 0.1493 | 98.83% | +0.00121 |
| | `repo_code_8k` | 8,191 | 0.522 | 0.0129 | 0.1717 | 99.45% | +0.00053 |
| | `long_mixed_16k` | 16,383 | 1.289 | 0.0191 | 0.2409 | 99.01% | +0.00188 |
| | `  0–2k / 2–8k / 8–16k` | 2k/6k/8k | `0.36 / 0.52 / 2.10` | `0.019 / 0.016 / 0.022` | `0.22 / 0.16 / 0.29` | `98.7 / 99.0 / 99.1%` | `+0.000 / +0.001 / +0.003` |
| `v8_fixed` (W4A8 `v8` + FP16 AR) | **ALL** | 33,315 | 17.921 | 0.1047 | 1.0712 | 95.24% | +0.00819 |
| | `repo_docs_8k` | 8,191 | 12.282 | 0.1079 | 0.9357 | 94.51% | +0.00306 |
| | `repo_code_8k` | 8,191 | 14.188 | 0.0867 | 0.9436 | 96.59% | +0.00613 |
| | `long_mixed_16k` | 16,383 | 23.208 | 0.1157 | 1.1943 | 94.78% | +0.01206 |
| | `  0–2k / 2–8k / 8–16k` | 2k/6k/8k | `12.26 / 15.01 / 32.09` | `0.113 / 0.105 / 0.124` | `0.83 / 0.96 / 1.40` | `94.0 / 94.6 / 95.2%` | `+0.000 / +0.005 / +0.020` |
| **`v8_cei8_g16`** (W4A8 `v8` + INT8 gs=16 AR) | **ALL** | 33,315 | **17.421** | **0.1040** | 1.0752 | 95.19% | +0.01059 |
| | `repo_docs_8k` | 8,191 | 12.129 | 0.1075 | 0.8956 | 94.36% | +0.00961 |
| | `repo_code_8k` | 8,191 | 15.190 | 0.0899 | 1.0183 | 96.33% | +0.00757 |
| | `long_mixed_16k` | 16,383 | 21.766 | 0.1128 | 1.1859 | 94.90% | +0.01294 |
| | `  0–2k / 2–8k / 8–16k` | 2k/6k/8k | `11.11 / 14.72 / 29.71` | `0.109 / 0.105 / 0.119` | `0.85 / 0.95 / 1.37` | `94.2 / 94.8 / 95.1%` | `-0.000 / +0.007 / +0.020` |
| **`et_cei8_g16`** (W4A8 `et` + INT8 gs=16 AR) | **ALL** | 33,315 | **17.721** | **0.1037** | **1.0571** | 95.19% | **+0.00541** |
| | `repo_docs_8k` | 8,191 | 11.539 | 0.1056 | 0.8900 | 94.49% | +0.00682 |
| | `repo_code_8k` | 8,191 | 14.096 | 0.0862 | 0.9770 | 96.44% | +0.01154 |
| | `long_mixed_16k` | 16,383 | 23.219 | 0.1150 | 1.2010 | 94.77% | +0.00182 |
| | `  0–2k / 2–8k / 8–16k` | 2k/6k/8k | `11.58 / 14.92 / 32.35` | `0.108 / 0.107 / 0.123` | `0.91 / 0.98 / 1.46` | `94.0 / 94.7 / 95.0%` | `+0.009 / +0.001 / +0.001` |

*(On `mixed_texts` (550 tok), all four configs scored `KL = 0.000e-3`, `|Δlp| = 0.00000`, `top-1 = 99.64%`, confirming zero drift when `pov`/`W4A8` are bypassed; the `0.36%` top-1 flips are FP16 tie jitter.)*

**Key conclusions:**
- **`INT8 gs=16` wire compression is virtually lossless — ~21× smaller in KL than W4A8** (`0.854e-3` vs `17.4–17.9e-3`), with **99.08% top-1** and `ΔNLL = +0.00135` across 33,315 tokens.
- Adding `INT8 gs=16` AR on top of W4A8 (`v8_fixed → v8_cei8_g16`) adds **no measurable drift** (`17.921e-3 → 17.421e-3` KL, `95.24% → 95.19%` top-1).
- `et_cei8_g16` matches `v8_cei8_g16` in KL (`17.721e-3`) and top-1 (`95.19%`) with the **lowest `ΔNLL` of the W4A8 arms (`+0.00541`, `+0.00067` at `8–16K`)**.
- KL increases with prompt depth across all arms (`8–16K` is ~2.5–4× higher than `0–2K`), while top-1 agreement stays flat/slightly higher (`94.0→95.1%` W4A8, `98.7→99.1%` `fp16_cei8_g16`).

### Recommended serving presets

| Preset | Command | 16K / 64K cold prefill | KV pool (262K) | KL vs `fp16_base` (W4A16) | Best for |
|---|---|---:|---:|---:|---|
| **Quality-first** | `MUSE_W4A8_PREFILL=0 docker compose up -d` | 3,684 / 3,392 tok/s | 1.49M (5.68×) | **0.85e-3 (99.1% top-1)** | Near-exact W4A16 + 21–23% lower TTFT vs FP16 AR (1.27–1.30×) |
| **Balanced (default)** | `docker compose up -d` | 4,516 / 4,111 tok/s | 1.47M (5.60×) | 17.4e-3 (95.2% top-1) | Full 1.47M KV + 1.54–1.60× faster |
| **Max prefill** | `MUSE_W4A8_BACKEND=et docker compose up -d` | **4,756 / 4,340 tok/s** | 606K (2.31×) | 17.7e-3 (95.2% top-1) | Peak TTFT when 606K KV is plenty |

---

## Next Steps (if revisiting)

1. **Prototype `INT8 gs=32` (+fp16 scale) wire compression** in `cear.py` + `muse_pov.py` behind an env flag to cut 64K PCIe traffic `90.7 → 48.2 GB` on the Gen4 x4 link, then measure real 64K TTFT, NLL, needles, and KL against `v8_fixed` (and compare `v8` vs `et` once PCIe is no longer the wall).
2. **Benchmark `v8_fixed` vs `fp16_base` on 1 GPU** (RTX 3090 Ti 450 W, zero PCIe all-reduce) — W4A8's 1.25–1.31× compute speedup should show up directly in TTFT there.
3. **Evaluate `MUSE_W4A8_BACKEND=et` on a Gen4 x8/x8 or NVLink box** (where the full 1.35–1.51× compute speedup isn't masked by PCIe x4).

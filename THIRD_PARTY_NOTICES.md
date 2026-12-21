# Third-Party Notices

This repository contains modifications and standalone scripts built on top of the following open-source projects. Original copyright notices and license terms are retained below.

## 1. `pytorch/executorch` (BSD-3-Clause)

`et_triton_w4a8.py` is adapted from Meta's ExecuTorch Triton kernels:
- `backends/cuda/triton/kernels/q4_zpf16_a8_quantized_gemm.py`
- `backends/cuda/triton/kernels/int8_act_quant.py`
- `backends/cuda/triton/kernels/q4_zpf16_a8_prefill_gemm.py`
- `backends/cuda/triton/kernels/q4_zpf16_a8_gated_gemm.py`

Source: <https://github.com/pytorch/executorch>

> BSD License For "ExecuTorch" software Copyright (c) Meta Platforms, Inc. and affiliates.
> Copyright 2023 Arm Limited and/or its affiliates.
> Copyright (c) Qualcomm Innovation Center, Inc.
> Copyright (c) 2023 Apple Inc.
> Copyright (c) 2024 MediaTek Inc.
> Copyright 2023 NXP
> Copyright (c) 2025 Samsung Electronics Co. LTD
> Copyright (c) Intel Corporation
>
> Redistribution and use in source and binary forms, with or without modification, are permitted provided that the following conditions are met:
>
> * Redistributions of source code must retain the above copyright notice, this list of conditions and the following disclaimer.
> * Redistributions in binary form must reproduce the above copyright notice, this list of conditions and the following disclaimer in the documentation and/or other materials provided with the distribution.
> * Neither the name Meta nor the names of its contributors may be used to endorse or promote products derived from this software without specific prior written permission.
>
> THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS" AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE) ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE POSSIBILITY OF SUCH DAMAGE.

## 2. `lulakien/muse-glimmer-1.5-30b-rtx3090` (Apache-2.0)

`patches/pov/cear.py`, `patches/pov/muse_pov.py`, and the base TP2 overlay stack referenced by `docker-compose.yml` originate from:
- Repository: <https://github.com/lulakien/muse-glimmer-1.5-30b-rtx3090>
- Commit: `e3e26fd8eae6a920f77ea10eb5de5157c9ed8edf`
- License: Apache License 2.0

Changes in this repository:
- `patches/pov/cear.py`: allows `torch.uint8` packed buffers on `start()` / `finish_parts()` for INT8 wire compression.
- `patches/pov/muse_pov.py`: adds fused W4A8 `gate_up + SwiGLU` dispatch for the `et` backend and `INT8 gs=16/32/64` all-reduce wire compression (`MUSE_CE_AR_INT8`, `MUSE_CE_AR_INT8_GS`).
- `scripts/muse_pov_probe.py`: probe copy of `patches/pov/muse_pov.py` instrumented for TP2 partial-sum outlier/wire-compression measurement.
- `scripts/muse_pov_uniq.py`: probe copy of `patches/pov/muse_pov.py` instrumented to run `scripts/uniq_helper.py` compressibility checks.

## 3. `vllm-project/vllm` (Apache-2.0)

`patches/w4a8/humming.py` is derived from `vllm/model_executor/layers/quantization/humming.py` in the pinned image `vllm/vllm-openai@sha256:63a160daa7b2c7eac713d2097c6d84d52d4ccf9a935788acdd610a563d39d286` (vLLM `0.1.dev26393+gf247de72b`), with the `patches/w4a8` overlay from `lulakien/muse-glimmer-1.5-30b-rtx3090`.
- License: Apache License 2.0 (`SPDX-License-Identifier: Apache-2.0`, Copyright contributors to the vLLM project).

Changes in this repository:
- Clones raw `source_tensors` before in-place humming transformation and adds shape assertions.
- Adds `MUSE_W4A8_BACKEND=v8|et`, `MUSE_W4A8_FUSED_GATE_UP`, and `MUSE_W4A8_PRECOMP_CORR`.
- Precomputes contiguous FP32 correction matrix `self.corr` in `v8` mode to bypass slow `correct_tf_()`.

## 4. `meta-models/muse-inference` (Apache-2.0, referenced only)

No source files from `meta-models/muse-inference` are copied into this repository. It is referenced in `README.md` alongside `pytorch/executorch` (commit `3e25016`, PR #26958) when comparing Triton vs. Helion/CuTe kernels and single-GPU vs. TP2 support.
- Repository: <https://github.com/meta-models/muse-inference>
- License: Apache License 2.0

## Upstream `NOTICE` files

Checked against `vllm-project/vllm`, `lulakien/muse-glimmer-1.5-30b-rtx3090`, `pytorch/executorch`, and `meta-models/muse-inference`: none contains a root `NOTICE` file.


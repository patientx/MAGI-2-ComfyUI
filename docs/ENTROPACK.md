# MAGI-2 EntroPack (`E8` Lattice + `tile-rANS`) Guide

> **Status: Live on `main` (GitHub & Hugging Face)**
> Both the **4 new Per-Expert tiers (`1.8b`, `2.2b`, `3b`, `3.4b`; `chunk=32`, `non_moe=8.0b`)** and the **5 original uniform tiers (`1.7b`, `2b`, `2.3b`, `3b`, `3.4b`; sharded + unified single-file)** are published on [`Alissonerdx/MAGI-2-ComfyUI`](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/tree/main). Real end-to-end video + stereo audio validation passed across RTX 3090, RTX 4090, and RTX 5090 (`640×352` through `1280×720`).

> [!IMPORTANT]
> **EntroPack 1.7b: generate at 720p or larger** (`1280×720`, or `720×1280` for portrait). Below that, this version shows many artifacts.

## What Is EntroPack? (Plain English)

Think of **EntroPack** as **a smarter ZIP built specifically for your GPU**:
1. Instead of rounding one weight number at a time, it packs **8 weights together** on a tighter 8D grid (`E8`) — losing much less detail per bit.
2. Common values near zero get **few bits**; rare important spikes get **more bits** (`tile-rANS`).
3. Your weights stay tiny in RAM and across PCIe, then **unpack directly on the GPU** in parallel at **`300–473+ GB/s`** — fast enough to beat regular 4-bit (`W4A8`) in both quality and size at **`3.4b`**.

![How EntroPack Works (in 10 Seconds)](../assets/entropack_how_it_works.png)

The graphic shows the experimental 3.4b + LDLQ size estimate. The published 3.4b checkpoint is about 213 GB. For two clips with shared checkpoint reads, see the [RTX 4090 batch test](BENCHMARKS.md#two-seeds-in-one-pass-on-an-rtx-4090).

---

## Why EntroPack Beats Traditional Quantization on MAGI-2

Our empirical measurements across Layers `2`, `10`, and `37` of `sand-ai/MAGI-2` (see [QUANTIZATION_STUDY.md](QUANTIZATION_STUDY.md)) showed that MAGI-2's `147,456` routed MoE experts (`96.2%` of the model, `927.7 GB` BF16) are **~99.8% orthogonal and full-rank**. That breaks clustering and shared-SVD tricks, making **high-dimensional lattice quantization + parallel GPU entropy coding** the optimal weight-space approach.

[`modelscope/entropack`](https://github.com/modelscope/entropack) (`Apache-2.0`, [arXiv:2609.34185](https://arxiv.org/abs/2609.34185)) solves this in a single CUDA pipeline:
1. **Row normalization** — tames outliers so weights behave smoothly without needing an extra Hadamard step at runtime.
2. **8D `E8` lattice quantization** — quantizes groups of 8 weights jointly using the densest sphere packing in 8 dimensions instead of 1D scalar rounding.
3. **Parallel GPU `tile-rANS` entropy coding** — packs frequent near-zero lattice codes with fewer bits and rare tails with more bits inside independent tiles decoded in parallel at **`303–337 GB/s`** (`~0.019 ms/expert` on RTX A6000) with built-in **L2 prefetch**.

---

## Uniform EntroPack Tiers (`magi2_entropack_v1`, Non-MoE @ `6.0b`)

All uniform tiers keep non-MoE weights (attention, `split`/`merge`, `shared_expert`, `modality_specific`, and the 4 dense layers `0, 1, 38, 39`) at **`6.0b`** (`rel_l2 = 0.0187`, **`cos = 0.999824`** — near-lossless BF16). Routed MoE experts (`463.9B` params) are packed into contiguous **`64`-expert `uint8` slabs** inside standard `.safetensors` shards. *(For the newer **Per-Expert** tiers with `chunk=32` and `non_moe=8.0b`, see [Per-Expert EntroPack](#per-expert-entropack) below.)*

| Tier Folder (`main`) | MoE Target | Est. Total Size | `L10 ht_l2` ↓ | `L10 cos` ↑ | `+LDLQ ht_l2 / cos` | E2E `H2D+dec+GEMM`* | Speedup vs BF16 / W4A8-lb |
|---|---:|---:|---:|---:|---:|---:|---:|
| **`entropack_3.4b_sharded`** | `3.4 b` | **~212 GB** | `0.1154` | `0.99346` | **`0.1062 / 0.99447`** | **`8.39 ms`** | **`4.01× / 1.05×`** |
| **`entropack_3b_sharded`** | `3.0 b` | **~188 GB** | `0.1538` | `0.98849` | `0.1427 / 0.99010` | **`7.53 ms`** | **`4.47× / 1.17×`** |
| **`entropack_2.3b_sharded`** | `2.3 b` | **~148 GB** | `0.2593` | `0.96860` | `0.2475 / 0.97102` | **`6.07 ms`** | **`5.55× / 1.46×`** |
| **`entropack_2b_sharded`** | `2.0 b` | **~131 GB** | `0.3242` | `0.95204` | `0.3155 / 0.95342` | **`5.34 ms`** | **`6.30× / 1.65×`** |
| **`entropack_1.7b_sharded`** (720p or larger) | `1.7 b` | **~113 GB** | *pending* | *pending* | *(~0.399 / 0.930 ref)* | *pending* | *pending* |
| *Bar: `TARGET_W4A8_gs64`* | `4.25 b` | *`255.5 GB`* | *`0.1134`* | *`0.99364`* | — | *`8.84 ms` (no dq!)* | *`3.81× / 1.00×`* |
| *Ref: `qtip_2bit_sharded`* | `2.0 b` | *`137.3 GB`* | *`0.3709`* | *`0.93495`* | — | — | — |
| *Ref: `RTN_Lloyd2bit_gs64`* | `2.25 b` | *`139.6 GB`* | *`0.4151`* | *`0.92394`* | — | — | — |
| *Ref: `BF16`* | `16.0 b` | *`936.8 GB`* | *`0`* | *`1.00000`* | — | *`33.65 ms`* | *`1.00× / —`* |

*\*Measured on RTX A6000 (`64` real experts × `64` tokens/expert, pinned RAM → single-slab H2D → GPU decompress → BF16 GEMM). The `W4A8` baseline of `8.84 ms` excludes W4A8 dequantization overhead.*

**How to read the QTIP comparison.** We compared decoded [QTIP 2-bit weights](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/tree/main/qtip_2bit_sharded) with BF16 using the first 64 experts of layer 10, 1,536 synthetic inputs (seed 23) and the same top-1 routing for both. Two RTX 5090s reproduced the same relative L2 error (0.3709) and cosine similarity (0.93495) on expert outputs. The W4A8 cross-check gave 0.1137 versus the original 0.1134. These metrics do not predict visual quality. The percentages in the graphic use RTN as the baseline.

### Highlights
- **`entropack_3.4b_sharded`** matches `W4A8` quality (and **beats** it with `LDLQ`), saves **`~44–48 GB`**, and still streams **faster** than W4A8 H2D alone!
- **`entropack_2.3b_sharded`** cuts error by **38%** vs uncalibrated 2-bit (`ht_l2: 0.415 → 0.259`, `cos: 0.924 → 0.969`) and runs **`1.46×` faster** than W4A8-lb (`5.55×` vs BF16).
- **`entropack_2b_sharded`** fits **128–160 GB RAM** machines with **`1.65×`** streaming speedup over W4A8-lb (`6.30×` vs BF16).

---

## Shard Format (`magi2_entropack_v1`)

Each `.safetensors` shard stores:
- **`<prefix>.ep_slab_{c:03d}`** (`torch.uint8`): one contiguous compressed blob holding `64` experts (MoE) or 1 full 2D matrix (non-MoE). Per-expert overhead vs full head is only **`+0.0028 bpp`**.
- **Raw unquantized tensors**: norms, biases, routers, sinks, `mhc_*`, `linear_g`, and small weights (`< 262,144` elements).
- **`__metadata__.entropack_meta`**: JSON mapping each logical weight name to its `kind` (`moe_entropack`, `linear_entropack`, or `raw`), `orig_shape`, and per-slab `actual_bpp` / byte sizes.
- **`model.safetensors.index.json`**: standard Hugging Face index with `metadata.format = "magi2_entropack_v1"`.

---

## Optional Dependency Install

`EntroPack` is **lazy-imported** by [`backend/entropack_ops.py`](../backend/entropack_ops.py) — users who run QTIP/W4A8 do not need to install it. **Recommended (safe, auto-detects CUDA 12.x vs 13.x, never modifies `torch`):**

```bash
python install_entropack.py
```

Manual equivalent:

```bash
# PyTorch built for CUDA 12.x (e.g. cu128):
pip install "numpy>=1.23" "dahuffman>=0.4" "cupy-cuda12x<14"
pip install --no-deps entropack

# PyTorch built for CUDA 13.x (e.g. cu130):
pip install "numpy>=1.23" "dahuffman>=0.4" "cupy-cuda13x>=14"
pip install --no-deps entropack
```

> Using `--no-deps` on `entropack` prevents `pip` from accidentally upgrading `torch` past your host CUDA driver version.
> - **`cuda-bindings >= 13` compatibility:** pin `cupy-cuda12x<14` (`13.6.0`) to avoid the `cudaMemAdvise` ABI mismatch with `cupy-cuda12x 14.3.0`.
> - **`torch < 2.10` compatibility:** handled automatically by `_patch_entropack_device_caps()` in `backend/entropack_ops.py`.
> - **Dual CUDA 12 + 13 toolkits:** export `CUDA_PATH=/usr/local/cuda-12.8` so NVRTC picks CUDA 12 headers instead of CUDA 13's `cuda_fp8.hpp`.

---

## Real RTX 5090 Measurements & Metric Scope

Measured locally on **RTX 5090 (32 GB, PCIe Gen5)** against real uploaded shard `model-00012-of-00041.safetensors` (Layer 10, `4` slabs = `256` experts):

| Tier | Cold SSD (`safe_open` / `readinto 8 thr`) | Warm RAM Cache | H2D PCIe Gen5 | rANS Decode | `H2D+dec` (463.9B, 100% active) | Ping-pong `max(H2D, dec)` |
|---|---:|---:|---:|---:|---:|---:|
| **`2.3b`** | `722 MB/s` (`safe_open`) | `0.01 ms` | `4.62 ms` (**`50.4 GB/s`**) | `3.40 ms` (**`473 GB/s` BF16**) | **`4.62s/step`** | **`2.66s/step`** |
| **`3.4b`** | `1055 MB/s` → **`4643 MB/s`** (`readinto 8 thr`) | `0.01 ms` | `6.62 ms` (**`52.0 GB/s`**) | `5.34 ms` (**`301 GB/s` BF16**) | **`6.89s/step`** | **`3.81s/step`** |

> **Scope note (weight-bound vs token-bound):** SSD read, H2D PCIe, and rANS decode depend **only** on the size of the `463.9B` MoE weights (`O(weights)`, **not** `480p`/`720p` or `5s`/`10s`). Full end-to-end video render time also adds **Attention (`Similar`/QKV/RoPE)**, **MoE `SwiGLU+GEMM` (`tokens × top-8`)**, **Text Encoder**, and **VAEs** — those will be benchmarked on full videos after upload completes.

### `CompressedINT8Linear(use_convrot=True, convrot_groupsize=256)` on RTX 5090
- **`2.3b` `W_gate_up_64E`:** BF16 `2.28 ms` (`cos=0.96975`) → **`0.95 ms`** (`cos=0.96968`) = **`2.39×` faster** (`+0.06 bpp` for `float32` row scales!).
- **`3.4b` `W_gate_up_64E`:** BF16 `2.18 ms` (`cos=0.99359`) → **`0.92 ms`** (`cos=0.99351`) = **`2.38×` faster**.
- Note for future `magi2_entropack_v2`: `entropack` does **not** store `use_convrot` in checkpoints, so record it in `entropack_meta`.

---

## Backend & High-Token Kernel Foundation

- [`backend/entropack_ops.py`](../backend/entropack_ops.py): **hardware-adaptive 3-tier engine** (`detect_hardware_profile()` probes GPU `sm_XX`, free VRAM, available RAM, CPU cores):
  - **Tier 1 — Compressed `uint8` VRAM LRU cache** (`4–7×` denser than BF16, zero PCIe H2D on hits).
  - **Tier 2 — Static first-N-GiB pinned RAM cache** (auto-sizes to available RAM minus `12 GiB` OS headroom when `ram_cache_gb=0`; replaces cyclic LRU so `model > ram_cache` still keeps `~95%` pinned instead of thrashing at `0%` hits — **`13.5×` speedup** on RTX 4090 `2b` @ `116 GiB` cap, commit `e818b27`).
  - **`keep_in_ram` (`240fee3`)** — retains pinned slabs, non-MoE tensors, and parsed headers across consecutive videos when they fit the next run’s budget. A full cache avoided model reads on subsequent videos in the benchmark below.
  - **Tier 3 — Parallel positional `os.pread`** (`io_threads=auto`, bounded async slab/layer prefetch, skips `pin_memory()` on uncached cold slabs `+43%`).
  - **Double-buffered ping-pong `copy_stream ∥ compute_stream` + SM120 Triton `_grouped_mm_triton`** (event-synchronized, zero race conditions; falls back to Python loop if Triton unavailable): real RTX 5090 `model-00012` (256 experts/head, `top-8`, `swiglu7`, `36L×16H` 100%-active MoE):
    - `SYNC_RAM` (`2.3b`, Python loop): `67.69 ms/head` (`38.99s/step`)
    - `PINGPONG_RAM` (`2.3b`, Python loop): `25.88 ms/head` (`14.91s/step`, `2.62×`, `max_abs_diff = 0`)
    - **`PINGPONG_RAM` + SM120 Grouped GEMM (`2.3b`):** **`6.88 ms/head` (`3.96s/step`, `9.84×`)** · `S=1024`: **`7.00 ms` (`4.03s/step`)**
    - **`VRAM_CACHE` + SM120 Grouped GEMM (`2.3b`):** **`3.77 ms/head` (`2.17s/step`, `17.95×`)** · `S=1024`: **`4.39 ms` (`2.53s/step`)**
    - **`PINGPONG_RAM` + SM120 Grouped GEMM (`3.4b`):** **`9.01 ms/head` (`5.19s/step`)** · `S=1024`: **`9.25 ms` (`5.33s/step`)**
    - **`VRAM_CACHE` + SM120 Grouped GEMM (`3.4b`):** **`3.87 ms/head` (`2.23s/step`)** · `S=1024`: **`4.26 ms` (`2.45s/step`)**
    - *(Full video render adds Attention + Text Encoder + VAEs + Disk reads when model exceeds RAM.)*
- [`backend/entropack_kernels.py`](../backend/entropack_kernels.py):
  - **`fast_convrot_256`** — exact `O(N)` radix-4 Triton butterfly (`H_4 = 0.5*(J_4 - 2*anti_I_4)`, `num_warps=1`): **`1.40×–2.28×`** faster than BF16 `matmul` (`0.017 ms` @ `8192×512`, `0.074 ms` @ `16384×2048`).
  - **`fused_convrot256_quant_int8`** — single-pass `ConvRot-256 + per-row INT8 quantize` (`cos = 1.0000000`): **`3.35×`** @ `8192×512` (`0.062 → 0.018 ms`), **`2.28×`** @ `16384×512` (`0.046 → 0.020 ms`).
  - **`fused_swiglu7_convrot256_quant_int8`** — fused `swiglu7 + ConvRot-256 + INT8 quantize` (`cos = 0.9999999–1.0000000`, zero BF16 intermediates): **`6.25×`** @ `8192` (`0.775 → 0.124 ms`), **`8.39×`** @ `16384` (`1.987 → 0.237 ms`).
  - **`int8_gemm_large`** — Triton INT8×INT8 Tensor Core GEMM (`max_diff = 0.00000`, Ada/Blackwell tile configs up to `128×256×64` & `128×128×128`).

### Real End-to-End Video Validation (`entropack_2.3b_sharded` on RTX 5090)

First-ever real joint video + stereo audio generations (`640×352`, `4s @ 12.5 fps`, `6` steps with **DMD2 v3 `g0042` LoRA**, `144` modules, `vram_cache=6G`, `ram_cache=150G` via `alloc_exact_pinned`):

| Prompt | Step 1 (cold + pin) | **Steps 2–6 (warm RAM)** | **6-step warm time** | Peak VRAM | RAM RSS | Decode | Finite | Visual Check |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| **`portrait`** *(barista)* | `284.9s` | **`19.3–19.5s/step`** | **`1.93 min`** | `14.88 GiB` | `141.47 GiB` | `5.03s` | V+A ✓ | Photorealistic, crisp skin/teeth/hair, consistent steam & bokeh |
| **`anime`** *(samurai)* | `318.0s` | **`19.2–19.4s/step`** | **`1.93 min`** | `14.88 GiB` | `141.47 GiB` | `4.48s` | V+A ✓ | Crisp line art, glowing blade draw, consistent sunset & cape |
| **`action`** *(rally car)* | `317.4s` | **`19.2–19.6s/step`** | **`1.93 min`** | `14.88 GiB` | `142.59 GiB` | `4.48s` | V+A ✓ | Clean 180° drift, god-rays, consistent livery across all angles |

> **Critical memory fix discovered live (`91bac8f`):** `torch`'s default `blob.pin_memory()` rounded `38.8 MB` slabs up to `64 MB` buckets (`+65%` overhead = `229 GiB` for a `139 GiB` model!). Switching to `alloc_exact_pinned` (`cudaHostRegister`) cut RAM RSS by **`-95 GiB`** down to **`141.47 GiB` exact**.

### Warm-Step Speed Optimization (`19.4s → 12.0s/step`, `1.62×` Faster)

Exact per-phase profiling (`640×352`, `4s @ 12.5 fps`, `DMD2 v3 g0042`, RTX 5090, `vram_cache=16G`, `ram_cache=150G`) revealed four fixes applied in `backend/entropack_ops.py`:

1. **Fused Triton `_swiglu7_fast`:** eager PyTorch `swiglu7` was **`71%`** of MoE compute (`2.56 ms/slab`, `5.90s/step`) — `3×` slower than `gmm_gu + gmm_dn` combined (`0.54 + 0.31 ms`).
2. **Zero-sync CPU EntroPack header cache:** `CompressedTensor.unpack()` previously called `.item()` + `.detach().cpu().tolist()` twice per slab (`unpack()` + `_adopt()`), stalling ping-pong H2D overlap. Parsing once from CPU bytes keyed by unique slab name also fixes a latent pointer-collision bug in the old `(role, nbytes, data_ptr)` cache key.
3. **Non-MoE CPU RAM cache:** avoids re-reading raw non-MoE parameters from SSD every step.
4. **Static first-K-layers VRAM pinning (replaces cyclic LRU):** when `vram_cache < model`, LRU evicts Layer 0 before the next step returns (`0%` hit rate + `.clone()` churn). Pinning slabs until the budget fills lifts `16 GiB` VRAM cache from **`0%` → `10.7%` hits (`526/4,912` slabs/step)**.

| Phase (`entropack_2.3b_sharded`, warm step) | Before | After | Gain |
|---|---:|---:|---:|
| **`moe_experts` (36L)** | `15.92s` | **`8.92s`** | **`1.78×` (`-7.00s`)** |
| **`non_moe_load`** | `2.33s` | **`1.96s`** | **`1.19×` (`-0.37s`)** |
| **`attention/other`** | `~1.15s` | `~1.12s` | — |
| **Total warm step** | **`19.4s/step`** | **`12.0s/step`** | **`1.62×` (`-7.4s/step`)** |
| **6-step warm video** | `~1.94 min` | **`~1.20 min`** | **`-44s` saved** |
| **Peak VRAM / RAM** | `24.87 / 141.90 GiB` | `24.87 / 142.91 GiB` | same VRAM |

### Cross-GPU Consumer Benchmarks (`74b43f5`, Linux `O_DIRECT` + `slab_plan.py`)

> **Windows vs Linux:** On Linux, **`74b43f5`** reads slabs via **`O_DIRECT`** straight into pinned memory (zero OS page cache, no VRAM/RAM duplication, cold Step 1 cut from `172–212 s` down to **`38–63 s`**). Since `b607833`, Windows reads directly from the SSD too. That reader was tested on Windows alone, not yet with a whole video.
>
> **Real-PC RAM tiers (`RAM - ~20 GiB` OS overhead, verified `O_DIRECT` on RTX 4090 `2b`, `NVMe 4.2 GB/s`, `896×512 × 5s`, `8 steps`, `Grow 3` + `Spark 20%`):**
> - **`64 GB` PC (`ram=44G`, `vram=8G`):** reads `69 GB`/step from NVMe → **`55.2 GiB` RAM, `16.72 GiB` VRAM, `3.62 min`/video**!
> - **`96 GB` PC (`ram=76G`, `vram=8G`):** reads `37 GB`/step from NVMe → **`87.2 GiB` RAM, `16.72 GiB` VRAM, `2.96 min`/video**!
> - **`128 GB` PC (`~108 GiB` usable):** **`1.7b` (`106.1 GiB`)** fits nearly `100%` in RAM+VRAM (`23.3–23.5 s/step` on 3090); `2b` spills `~12 GiB`/step cleanly without LRU thrash (`e818b27`).
> - **`3b` (`176.8 GiB`) / `3.4b` (`198.4 GiB`):** workstation / `256 GB+` RAM tiers.
>
> **Grow & Audio note:** `Grow` requires **`Wan2.2_VAE.pth`** (`models/vae/`) — without it, bicubic latent resizing causes double-exposure ghosting (amplified by the Refiner). With quoted dialogue + `8 steps`, spoken voice jumps from `-31.8 dB` ambient to **`-20.9 / -3.0 dB`**.

Measured end-to-end with **DMD2 v3 `g0042` LoRA (`6–8` steps, `12.5 fps`)**, real video + stereo audio decode (`tile_size=512`), across consumer `24 GB` and `32 GB` GPUs:

| GPU | Model | Res / Length (tokens) | Attention | Cold Step 1 | Warm Step | `keep_in_ram` Step 1 | Denoise (vid 2+) | Peak VRAM | RAM RSS |
|---|---|---|---|---:|---:|---:|---:|---:|---:|
| **RTX 3090 (24G)** | `1.7b_unified` | `640×352 4s` (`12.6k`) | `Default` (`ram=116G`, `vram=4G`) | `274.7s` | **`23.3–23.5s`** | **`22.8s`** (`0 SSD`) | **`2.4 min`** | `12.85–13.35 GiB` | `115.1 GiB` |
| **RTX 3090 (24G)** | `qtip_15_mix` | `896×512 → 1088p` (`8 st + Ref.`) | `Grow Off`, `Spark 20–30%` (`ram=108G`, `vram=4G`) | `217.1s` | `40.7–41.9s` | `71.3s` | `6.0 min` (`+91s` ref.) | **`11.33 GiB`** (`10.09` ref.) | `101.7–111.3 GiB` |
| **RTX 4090 (24G)** | `2b_unified` | `640×352 4s` (`12.6k`) | `Default` (`ram=116G`, `vram=4G`) *(pre-fix LRU)* | `225.5s` | `219.0–231.9s` *(thrash)* | — | — | `12.87 GiB` | `120.2 GiB` |
| **RTX 4090 (24G)** | `2b_unified` | `640×352 4s` (`12.6k`) | `Default` (`ram=116G`, `vram=4G`) *(static-pin `e818b27`)* | `212.1s` | **`17.17–18.08s`** (**`13.5×`**) | **`17.5s`** (`0 SSD`) | **`1.7–1.8 min`** | **`10.25–10.74 GiB`** | `119.9 GiB` |
| **RTX 4090 (24G)** | `2b_unified` | `896×512 → 1088p` (`8 st + Ref.`) | `Grow 3` + `Wan2.2_VAE`, `Spark` (`96G PC`, `ram=76G/vram=8G`) | `40.9s` | **`16.3–25.4s`** | **`15.5s`** | **`2.6–3.1 min`** (`+43s` ref.) | **`16.72–17.23 GiB`** (`10.60` ref.) | **`89.8–92.7 GiB`** |
| **RTX 5090 (32G)** | `2.3b_sharded` | `640×352 4s` (`12.5k`) | `Default` (`ram=150G`, `vram=16G`) | `342.8s` | **`12.0s`** | — | `~1.2 min` | `24.87 GiB` | `142.9 GiB` |
| **RTX 5090 (32G)** | `2.3b_unified` | `896×512 → 1088p` (`8 st + Ref.`) | `Grow Off`, `Spark 20–30%` (`ram=155G`, `vram=8G`) | `125.9s` | **`18.6–18.8s`** | **`19.5s`** (`0 SSD`) | **`2.53 min`** (`+33s` ref.) | **`16.73–16.74 GiB`** (`10.09` ref.) | `155.9 GiB` |
| **RTX 5090 (32G)** | `2.3b_unified` | `1280×720 10s` (`115.7k`) | `Spark 30%` (`Kitchen` w.) *(pre-`4b4230c`)* | `488.2s` | `128.4s` (`142.2s` w.) | — | — | `25.51 GiB` | `147.7 GiB` |
| **RTX 5090 (32G)** | `2.3b_unified` | `1280×720 10s` (`115.7k`) | `Spark 30%` (`Kitchen` w.) *(`e818b27`)* | `414.3s` | **`67.0s`** (**`1.91×`**) (`81.0s` w.) | *~7 min est.* | — | **`23.48 GiB`** | `142.5 GiB` |

> **Key takeaways for home PCs:**
> - **VRAM:** With `32c2f66` chunked dense/shared MLPs, `entropack_2b` peaks at **`10.25–10.74 GiB`** at `640×352` (with `vram_cache=4G`, so **~`6.3 GiB`** working VRAM with `vram_cache=0G`) and fits **`1280×720 × 10s`** inside **`23.48 GiB`** on `24 GB` GPUs!
> - **RAM.** Enable `keep_in_ram` to reuse weights between videos if you have enough memory. Leave it off on memory-constrained systems so the cache is released after each run.

### Models Larger Than the RAM (`backend/slab_plan.py`)

When a model does not fit in the RAM, the reader gives every slab one fixed place before the first step:

1. **On the card:** as many slabs as `vram_cache_gb` allows. They do not take RAM as well.
2. **In RAM:** up to `ram_gb`, and they stay there.
3. **On the SSD:** the rest, spread evenly over the step, so the disk reads while the card computes.

**RAM checks on each run.** With `ram_gb = 0`, the sampler checks current available memory and targets a reserve of 20 GiB or 22% of total RAM, whichever is larger. A manual setting is an upper limit and leaves a target reserve of 12 GiB. Both modes account for reusable slabs of the same model and Linux container limits. Long videos can reduce the cache further. Look for `[MAGI2-EntroPack] RAM check` in the console to see the budget. The cache limit only applies to compressed slabs. Other allocations and applications can still use memory during generation.

Measured on an RTX 5090 with the 128 GiB mix, 896×512, 65 frames, SSD 4.8 GB/s:

| `ram_gb` | Read in every step | Step |
|---:|---:|---:|
| whole model | 0 GB | 22.9 s |
| 87 | 25 GB | 23.1 s |
| 63 | 49 GB | 23.3 s |
| 33 | 79 GB | 23.6 s |

The direct reader also cut the first step from 172 s to 63 s when the whole model goes to RAM. The full comparison with QTIP is in [BENCHMARKS.md](BENCHMARKS.md#entropack-and-qtip-on-the-same-scenes).

### Final Verified Full-Model Sizes on `Alissonerdx/MAGI-2-ComfyUI` (`main`, `5,392` tensors each)

| Tier | Sharded (`41/41`) | Unified single-file | Exact Size | GiB |
|---|---|---|---:|---:|
| **`1.7b`** | `entropack_1.7b_sharded` | `entropack_1.7b_unified.safetensors` | **`113.92 GB`** | `106.09 GiB` |
| **`2b`** | `entropack_2b_sharded` | `entropack_2b_unified.safetensors` | **`131.29 GB`** | `122.28 GiB` |
| **`2.3b`** | `entropack_2.3b_sharded` | `entropack_2.3b_unified.safetensors` | **`149.18 GB`** | `138.93 GiB` |
| **`3b`** | `entropack_3b_sharded` | `entropack_3b_unified.safetensors` | **`189.78 GB`** | `176.75 GiB` |
| **`3.4b`** | `entropack_3.4b_sharded` | `entropack_3.4b_unified.safetensors` | **`212.97 GB`** | `198.35 GiB` |

---

## Per-Expert EntroPack

The `entropack_perexpert_*` models (`chunk=32`, `non_moe=8.0b`, `gu_rdo=2`) give more bits to the experts that carry the most routed mass and fewer to the rest. They need version **0.2.18** of these nodes or newer. To make a version with another number of bits, see [Make your own EntroPack version](MAKE_ENTROPACK.md).

### 4-Layer Accuracy vs Original BF16 (`L02, L10, L20, L36`, `sand-ai/MAGI-2`)

| Model | Exact Size (GiB) | Avg bpp | Video err ↓ | Audio err ↓ | Text err ↓ | `S0 cos` ↑ | Download |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **`entropack_perexpert_1.8b_sharded`** | `123.76 GB` (`115.26`) | `1.975b` | `0.11699` | `0.02942` | `0.07881` | `0.99403` | `python download_models.py --quant entropack-pe-1.8b` |
| **`entropack_perexpert_2.2b_sharded`** | `146.95 GB` (`136.86`) | `2.358b` | `0.06255` | `0.01513` | `0.04038` | `0.99728` | `python download_models.py --quant entropack-pe-2.2b` |
| **`entropack_perexpert_3b_sharded`** | `193.34 GB` (`180.06`) | `3.127b` | `0.02029` | `0.00526` | `0.01276` | `0.99915` | `python download_models.py --quant entropack-pe-3b` |
| **`entropack_perexpert_3.4b_sharded`** | `216.53 GB` (`201.66`) | `3.522b` | **`0.01142`** | **`0.00375`** | **`0.00756`** | **`0.99931`** | `python download_models.py --quant entropack-pe-3.4b` |
| *Uniform `entropack_2.3b_sharded`* | *`149.18 GB` (`138.93`)* | *`2.427b`* | *`0.10651`* | *`0.10651`* | *`0.11355`* | *`0.96975`* | `python download_models.py --quant entropack-2.3b` |
| *Uniform `entropack_3.4b_sharded`* | *`212.97 GB` (`198.35`)* | *`3.496b`* | *`0.02282`* | *`0.02281`* | *`0.02432`* | *`0.99359`* | `python download_models.py --quant entropack-3.4b` |
| *Ref: `W4A8` (`gs=64`)* | *`255.5 GB`* | *`4.250b`* | *`0.02221`* | *`0.02247`* | *`0.02379`* | *`0.99420`* | `python download_models.py --quant w4a8` |

### Real End-to-End ComfyUI Video Validation (`1024×576`, `5.0 s @ 25 fps`, `8 steps`, `seed=42`, `Exact`)

| Model | GPU / RAM limit | Attention / MoE | Warm Step | Total (8 st + decode) | Peak VRAM | Audio (`mean / max`) |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| `perexpert_1.8b` | RTX 5090 (`80G` cap) | `Default` / `BF16` | `68.1 s` | `9m28s` | — | `-19.0 / -2.1 dB` |
| `perexpert_1.8b` | RTX 5090 (`80G` cap) | `Default` / `INT8 (Fast)` | `63.3 s` | `10m18s` *(cold)* | — | `-18.8 / -2.4 dB` |
| `perexpert_2.2b` | RTX 4090 (`100G` cap) | `Default` / `BF16` | `101.6 s` | `14m35s` | `16.44 GiB` | `-19.5 / -2.9 dB` |
| `entropack_2.3b` *(uniform)* | RTX 4090 (`100G` cap) | `Default` / `BF16` | `99.4 s` | `14m15s` | `16.45 GiB` | `-19.5 / -2.6 dB` |
| `perexpert_3b` | RTX 4090 (`100G` cap) | `Default` / `BF16` | `98.6 s` | `14m19s` | `16.45 GiB` | `-20.1 / -2.8 dB` |
| `perexpert_3.4b` | RTX 4090 (`100G` cap) | `Default` / `BF16` | `97.9 s` | `14m20s` *(cold)* | `16.45 GiB` | `-20.6 / -4.0 dB` |
| `perexpert_3.4b` | RTX 4090 (`100G` cap) | `Mamad Attention` / `BF16` | `68.5 s` | `10m30s` *(cold)* | `16.45 GiB` | `-20.6 / -4.3 dB` |
| **`perexpert_3.4b`** | **RTX 4090 (`100G` cap)** | **`Mamad Attention` / `INT8 (Fast)`** | **`59.7 s`** | **`9m30s` *(cold)*** | **`16.45 GiB`** | **`-20.6 / -3.7 dB`** |
| **`perexpert_3.4b`** | **RTX 4090 (`100G` cap)** | **`Spark 30% (Kitchen)` / `INT8 (Fast)`** | **`52.6 s` *(sp.)*** | **`8m45s` *(cold)*** | **`16.45 GiB`** | **`-20.8 / -4.0 dB`** |

## INT8 Experts

*Load Model* → `entropack_compute` → `INT8 (Fast)` computes the experts in 8 bit instead of 16. It is off by default and needs an RTX 40 or 50. Other cards use 16 bit.

Measured on an RTX 5090 with the real weights of EntroPack 1.7b and real tokens, mean of layers 4, 20 and 36. The time includes unpacking the weights, but not the disk:

| Tokens | 16 bit | INT8 | Difference in the result |
| ---: | ---: | ---: | ---: |
| 39,783 | 381 ms | 323 ms | 1.3% |
| 115,459 (1280×720, 5 s, 25 fps) | 986 ms | 660 ms | 1.3% |

This is only the part of the experts, not the whole video. The gain grows with the length and size of the video.

## FP8 Experts (RTX 50 and newer)

*Load Model* → Advanced → `entropack_compute` → `FP8 (SM120 E8)` is an experimental mode by [matlowai](https://github.com/alisson-anjos/MAGI-2-ComfyUI/pull/17). It decodes an EntroPack E8 file directly to FP8 and computes the experts in FP8. Other cards use BF16.

It is meant for cards that hold most of the experts in VRAM. `Auto` chooses for every layer: FP8 when all its experts are in VRAM, INT8 (Fast) otherwise. The default is still BF16 (Exact).

Time for the experts of one whole layer, RTX 5090, Per-Expert 3.4b, 15,900 tokens (640x352, 5 s), synthetic input. `Auto` also made one whole 4-step video on this card without running out of VRAM, but the disk was the limit there, so its speed in whole videos is not measured yet:

| Mode | Experts in VRAM | Experts in RAM | Difference from BF16 |
| --- | --- | --- | --- |
| BF16 (Exact) | 133 ms | 158 ms | 0 |
| INT8 (Fast) | 126 ms | 157 ms | 1.2 % |
| FP8 (SM120 E8) | 108 ms | 243 ms | 3.8 to 3.9 % |
| Auto | 107 ms | 159 ms | 3.8 % in VRAM, 1.2 % in RAM |

On a 32 GB card most of this model is in RAM or on the disk, so FP8 alone is slower there than INT8.

Compare a video with BF16 before you use it for final work.

## Audit Notes from `entropack 0.1.10`
1. `convrot.py` builds a dense `256×256` matrix and runs `torch.matmul` (`O(N·G²)`).
2. `quantize_rows` runs 2 passes with fixed `BLOCK_K=1024` (wastes 50% on `W_gate_up` `K=512`).
3. `_int8_gemm_kernel` caps tiles at `128×128×64`.
4. `decode_codes` (`compile_ops.py`) is tagged `cudagraph_unsafe`.
5. No native MoE `Grouped GEMM` yet (planned next alongside `backend/head_stream.py` ping-pong + `active_mask` tile-skipping + optional `REAP` pruning for 64–96 GB RAM PCs).

---

## Mixed-BPP Auto Model Builder (`MAGI2EntroPackBuilder`)

> **Status: Live on `main`** (`backend/entropack_builder.py`, node **`MAGI-2 · EntroPack Builder`**, CLI `build_entropack_mix.py`).

Because every MoE layer (`L2..L37`) lives in its own independent `.safetensors` shard (`model-00004` .. `model-00039`) and all 5 tiers (`1.7b`, `2b`, `2.3b`, `3b`, `3.4b`) share **100% identical tensor keys (`5,392`), `chunk_experts=64`, and non-MoE `6.0b` weights**, custom **Mixed-BPP** checkpoints can be assembled **with zero re-quantization**:

> [!IMPORTANT]
> **Experimental visual quality**
> Visual quality is unknown until you generate samples. The preview estimates file size and average bits per weight. Neither predicts how your video will look.
>
> Edge-Protected gives priority to early and late layers based on a heuristic. To evaluate your mix, compare short clips using the same prompt, seed, resolution and sampler settings as a reference model.

### Build a 160 GB mix in ComfyUI

Open the [Builder workflow](../examples/t2v_entropack_builder_6step.json). The Builder starts disconnected. Running the video branch alone skips it.

1. Set strategy to Edge-Protected (Best Quality/GB), budget_gb to 160 and download_now to false. Leave ram_reserve_gb at 12. It only affects Auto (Fit My RAM).

2. Connect summary to a text display output node. Mute SaveVideo while building so you can run the Builder separately. Queue the workflow and check the recipe and estimated size. Preview downloads nothing.

3. Optional: set local_source_root to the parent folder of your entropack_*_sharded folders. The Builder reuses local files through hardlinks when possible.

4. Set download_now to true and queue again. The Builder assembles 41 model shards, downloads any missing ones and writes the index.

5. Refresh the model list and select the new folder in MAGI-2 · Load Model. Mute the Builder branch and re-enable SaveVideo before generating.

The 160 GB budget targets model size on disk. Available memory and cache settings determine how much of the model stays in RAM or VRAM.

### Other strategies

- **Balanced Uniform** selects the highest single tier that fits the budget.
- **Auto (Fit My RAM)** uses available RAM after subtracting `ram_reserve_gb` in GiB.
- **Custom Layer Recipe** uses your layer assignments, such as `2-6:3.4, 7-32:2.3, 33-37:3.4`, and ignores `budget_gb`.

### Command line

```bash
# Preview best mix for a 160 GB budget
python build_entropack_mix.py --budget-gb 160 --dry-run

# Auto-detect free RAM and build directly into your MAGI-2 models folder
python build_entropack_mix.py --strategy "Auto (Fit My RAM)" --output-dir /path/to/entropack_mix
```


### Ready-to-Use Workflows
- [`examples/t2v_entropack_builder_6step.json`](../examples/t2v_entropack_builder_6step.json) — includes **`MAGI-2 · EntroPack Builder`** (safe `download_now=False` preview), **8 steps** (the optional DMD2 LoRA is bypassed), **`Spark (30%)` + `Kitchen Attention` warmup**, and live **`show_simulations`**.
- [`examples/t2v_entropack_720p_spark.json`](../examples/t2v_entropack_720p_spark.json) — **`1280×720 × 10s @ 12.5 fps`**, **`Spark (30%)` + `Kitchen Attention` warmup**, **8 steps**, ready for any downloaded EntroPack tier or mixed folder.

---

## References
- **Study & raw benchmark tables:** [docs/QUANTIZATION_STUDY.md](QUANTIZATION_STUDY.md)
- **EntroPack:** https://github.com/modelscope/entropack (`Apache-2.0`, [arXiv:2609.34185](https://arxiv.org/abs/2609.34185))
- **Model weights (base):** `sand-ai/MAGI-2` (MAGI Model Community License Agreement v1.0)

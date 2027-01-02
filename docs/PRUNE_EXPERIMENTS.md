# MAGI-2 EntroPack expert-pruning experiment

Status: exploratory result, not a recommended release checkpoint.

## Summary

This experiment applies a PURGE Stage 1 quadratic initialization to two MAGI-2 EntroPack tiers. The mask removes 64 of 256 experts per router head (25%) and keeps 192. Both compacted checkpoints load and generate with the MAGI-2 pipeline. In one matched-prompt sample per tier, their outputs differ substantially from the corresponding unpruned checkpoint. These measurements do not establish that the pruned checkpoints retain general video or audio quality.

This is **not a complete PURGE run**. The paper's method has two stages: quadratic initialization followed by greedy one-for-one swaps scored using the exact pruned-layer reconstruction objective with native rerouting and gate renormalization. This experiment ran Stage 1 only. It also does not target or claim to fix a particular audio artifact; audio metrics below are one part of multimodal output comparison.

## Reference

Ruslan Berdichevsky, Oded Ovadia, Elad Ben-Zaken, and Roei Zigelman, [“PURGE: Extreme MoE Pruning via Joint Reconstruction with Functional Token Weighting”](https://arxiv.org/abs/2612.50731), arXiv:2612.50731, v1, 2026-12-31.

PURGE optimizes a layerwise expert survival mask against reconstruction of the unpruned MoE output. Its quadratic initialization models single and paired deletions, then the full method refines the mask with exact one-for-one swaps under rerouting and gate renormalization. The paper's functional token weighting is designed around reasoning, answer, and reasoning-transition tokens. This MAGI-2 experiment instead assigned equal calibration weight to video, audio, and text modalities; the paper does not evaluate MAGI-2.

## Experimental setup

- Checkpoints: `entropack_3.4b_sharded` and `entropack_8b_sharded`.
- Mask: 25% removed, 192/256 experts kept per head, across MoE layers 2–37.
- Calibration: one 5-second generated sample per tier, 320×320, 12.5 fps, 8 Euler steps. The prompt was “A street musician plays a lively violin tune in a busy plaza. People clap, traffic passes, and a busker says, ‘Thank you!’” Seeds: 421 for 3.4 bpw and 422 for 8 bpw.
- Capture: top K+2 = 10 routed expert outputs. Stage 1 used a per-head QP over the captured routes; all 576 layer/head QPs solved for each tier.
- Generation comparison: original and pruned checkpoint used the same prompt, seed, dimensions, duration, sampler, steps, text encoder, and VAEs within each tier. Video/audio latents and decoded frames/waveforms were compared.
- The 8 bpw source stores 32 experts per EntroPack slab; the pruned output stores 64 per slab. The packer accounts for this source chunk size.

## Footprint and re-quantization

Sizes below are the checkpoint index's compressed byte totals (decimal GB). “Mean relative MSE” compares each re-packed slab with the decoded source slab; it is not an end-to-end generation metric.

| Tier | Original | Pruned | Size reduction | Mean actual slab bpw | Mean slab relative MSE |
|---|---:|---:|---:|---:|---:|
| 3.4 bpw | 212.97 GB | 163.40 GB | 23.3% | 3.418 | 0.002275 (0.2275%) |
| 8 bpw | 456.40 GB | 369.68 GB | 19.0% | 8.057 | 0.0000178 (0.00178%) |

The weighted average across the whole checkpoint, including non-MoE tensors, was 3.56359 bpw for the 3.4 target (non-MoE target 6 bpw) and 8.06233 bpw for the 8 bpw target.

## Stage 1 calibration measurements

| Tier | Mean top-10 exact coverage | Mean exact reconstruction MSE fraction on covered tokens | Mean quadratic surrogate loss fraction |
|---|---:|---:|---:|
| 3.4 bpw | 93.71% | 0.709% | 3.075% |
| 8 bpw | 93.74% | 0.843% | 3.286% |

Coverage and reconstruction fractions are local calibration-layer measurements from the top-10 capture. They do not predict end-to-end generation quality on their own.

## Matched generation comparison

These are differences between outputs from the original and pruned checkpoint for a single prompt and seed per tier. Audio SNR/cosine and video PSNR/MAE are relative-to-baseline comparisons, not scores against a ground-truth clip.

| Tier | Video latent relative RMSE | Audio latent relative RMSE | Decoded video mean PSNR | Decoded video mean MAE | Decoded audio SNR | Decoded audio cosine |
|---|---:|---:|---:|---:|---:|---:|
| 3.4 bpw | 0.5607 | 0.3396 | 16.62 dB | 0.0932 | 6.96 dB | 0.8984 |
| 8 bpw | 0.5387 | 0.2588 | 14.96 dB | 0.1142 | 8.18 dB | 0.9239 |

Both pruned models produced 65 frames and 229,320 stereo audio samples at 44.1 kHz. The sizable output differences mean this 25% Stage 1 mask is not validated as a quality-preserving configuration. The sample count is too small to compare general capability or to choose a production pruning budget.

## Artifacts

Per-tier Stage 1 reports, packing reports, matched-generation metrics, WAVs, and baseline/pruned MP4s were produced for this experiment. Storage locations are intentionally omitted from this public document.

The scripts and experimental backend support patch are documented in [`tools/entropack/purge_experiment`](../tools/entropack/purge_experiment/README.md).

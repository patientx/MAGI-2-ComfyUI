# MAGI-2 EntroPack PURGE experiment scripts

This folder contains the scripts used for the exploratory measurements in [`docs/PRUNE_EXPERIMENTS.md`](../../../docs/PRUNE_EXPERIMENTS.md).

The scripts implement route profiling, top-K+2 capture, PURGE Stage 1 quadratic initialization, EntroPack compaction, and matched output comparison. They do **not** implement PURGE Stage 2 one-for-one swap refinement. The generated masks and checkpoints should not be described as a complete PURGE result.

## Files

- `route_stats.py` counts routed experts or captures top-10 expert outputs for calibration.
- `purge_optimize.py` builds the quadratic deletion-loss matrix and solves a per-head Stage 1 QP.
- `purge_pack.py` removes experts, compacts router tensors, and re-packs retained experts. It reads the source EntroPack slab size from checkpoint metadata.
- `purge_compare.py` runs matched baseline/pruned generations, compares latents and decoded outputs, and saves metrics, WAVs, and decoded frames as `.npy`.
- `experimental_backend.patch` adds the profiling callback and compact-expert-count metadata support required by these scripts. It is an experiment patch, not a production change.

## Dependencies

Run inside the MAGI-2/ComfyUI Python environment with CUDA available. The experiment used PyTorch 2.10.0+cu128, EntroPack 0.1.10, and CuPy 13.6.0. The optimizer also requires NumPy, SciPy, OSQP, and PyTorch; the capture and pack stages require the repository's EntroPack runtime and safetensors support.

Apply the optional backend support patch in a clean experiment worktree before using the scripts:

```bash
git apply --unidiff-zero tools/entropack/purge_experiment/experimental_backend.patch
```

Review the patch before applying it to any deployment branch. It changes profiling hooks in the backend and reads `num_experts` from compact checkpoint metadata.

## Workflow

Use placeholders for model and output locations; keep calibration captures, masks, and generated checkpoints outside the repository.

1. Capture routed experts from an unpruned EntroPack checkpoint with `route_stats.py --capture`. The capture runs a real prompt through the model and records K+2 outputs for the calibration tokens.
2. Run `purge_optimize.py` on that capture. The default pruning fraction is 25%; this produces the Stage 1 keep mask and a per-head report.
3. Run `purge_pack.py` with the original checkpoint, mask, and an output destination. Use the original tier's target bpw. The tool writes a compact checkpoint, per-slab re-quantization measurements, and updated size metadata.
4. Run `purge_compare.py` with the original checkpoint, compact checkpoint, text encoder, video VAE, audio VAE, and an output directory. It compares both generations with matched prompt/seed/settings. `--decode-only` reuses saved latents and exports decoded frames and audio without re-running model inference.

Each script exposes its complete CLI with `--help`. Capture currently uses equal aggregate weight for video, audio, and text modalities. The reported results used one short calibration prompt and one matched generation sample per tier; they are not a broad quality benchmark.

## Measurement interpretation

The Stage 1 report's top-10 coverage and reconstruction error describe the captured layer inputs only. The pack report's relative MSE describes re-quantization of retained weight slabs. End-to-end generation differences are reported separately by `purge_compare.py`. Do not treat either local reconstruction metric as a substitute for end-to-end video, audio, or task-retention evaluation.

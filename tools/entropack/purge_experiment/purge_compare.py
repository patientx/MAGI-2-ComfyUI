#!/usr/bin/env python3
"""Generate and compare unpruned/PURGE MAGI-2 outputs with matched settings."""

from __future__ import annotations

import argparse
import importlib
import json
import sys
import wave
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

REPO = Path(__file__).resolve().parents[3]


def latent_metrics(base: torch.Tensor, pruned: torch.Tensor) -> dict:
    a, b = base.float().reshape(-1), pruned.float().reshape(-1)
    err = b - a
    mse = float(err.square().mean())
    sig = float(a.square().mean())
    return {"shape": list(base.shape), "relative_rmse": float((mse / max(sig, 1e-30)) ** 0.5),
            "relative_mse": float(mse / max(sig, 1e-30)),
            "cosine_similarity": float(F.cosine_similarity(a[None], b[None]).item()),
            "max_abs_error": float(err.abs().max())}


def write_wav(path: Path, audio: dict) -> None:
    values = audio["waveform"].squeeze(0).detach().float().cpu().numpy()
    pcm = np.clip(values.T, -1.0, 1.0)
    pcm = np.round(pcm * 32767.0).astype("<i2")
    with wave.open(str(path), "wb") as f:
        f.setnchannels(2)
        f.setsampwidth(2)
        f.setframerate(int(audio["sample_rate"]))
        f.writeframes(pcm.tobytes())


def write_frames(path: Path, frames: torch.Tensor) -> None:
    values = np.clip(frames.detach().cpu().numpy() * 255.0 + 0.5, 0, 255).astype(np.uint8)
    np.save(path, values, allow_pickle=False)


def audio_metrics(base: dict, pruned: dict) -> dict:
    a = base["waveform"].float().cpu()
    b = pruned["waveform"].float().cpu()
    n = min(a.shape[-1], b.shape[-1])
    a, b = a[..., :n], b[..., :n]
    d = b - a
    signal = float(a.square().mean())
    noise = float(d.square().mean())
    corr = F.cosine_similarity(a.reshape(1, -1), b.reshape(1, -1)).item()
    return {"sample_rate": int(base["sample_rate"]), "samples": n,
            "snr_db": float(10.0 * np.log10(max(signal, 1e-30) / max(noise, 1e-30))),
            "relative_rmse": float((noise / max(signal, 1e-30)) ** 0.5),
            "cosine_similarity": float(corr), "baseline_rms": float(a.square().mean().sqrt()),
            "purged_rms": float(b.square().mean().sqrt())}


def video_metrics(base: torch.Tensor, pruned: torch.Tensor) -> dict:
    a, b = base.float(), pruned.float()
    n = min(a.shape[0], b.shape[0])
    a, b = a[:n], b[:n]
    mse = (a - b).square().mean(dim=(1, 2, 3))
    psnr = 10.0 * torch.log10(1.0 / mse.clamp_min(1e-12))
    return {"frames": n, "mean_psnr_db": float(psnr.mean()), "min_psnr_db": float(psnr.min()),
            "mean_mae": float((a - b).abs().mean())}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--baseline", required=True, type=Path)
    ap.add_argument("--pruned", required=True, type=Path)
    ap.add_argument("--text-encoder", required=True, type=Path)
    ap.add_argument("--video-vae", required=True, type=Path)
    ap.add_argument("--audio-vae", required=True, type=Path)
    ap.add_argument("--audio-stats", type=Path)
    ap.add_argument("--decode-only", action="store_true", help="compare previously saved *_latents.pt files")
    ap.add_argument("--output-dir", required=True, type=Path)
    ap.add_argument("--width", type=int, default=320)
    ap.add_argument("--height", type=int, default=320)
    ap.add_argument("--seconds", type=float, default=5.0)
    ap.add_argument("--fps", type=float, default=12.5)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--seed", type=int, default=421)
    ap.add_argument("--prompt", default='A street musician plays a lively violin tune in a busy plaza. People clap, traffic passes, and a busker says, "Thank you!"')
    args = ap.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    sys.path.insert(0, str(REPO.parent))
    if (REPO.parents[1] / "folder_paths.py").is_file():
        sys.path.insert(0, str(REPO.parents[1]))
        sys.argv = sys.argv[:1]
        importlib.import_module("folder_paths")
    importlib.import_module(REPO.name)
    pipeline = importlib.import_module(f"{REPO.name}.backend.pipeline")
    code = importlib.import_module(f"{REPO.name}.backend.paths").find_magi2_code_dir()
    cond = pipeline.encode_text(args.text_encoder, args.prompt, code)
    results = {}
    samples = {}
    for label, model in (("baseline", args.baseline), ("purged", args.pruned)):
        print(f"=== {label}: {model} ===", flush=True)
        if args.decode_only:
            saved = torch.load(args.output_dir / f"{label}_latents.pt", map_location="cpu", weights_only=True)
            samples[label] = {
                **saved, "model_path": model, "code_dir": code, "fps": args.fps,
                "recommended_tile_size": 512,
            }
            continue
        samples[label] = pipeline.sample_latents(
            {"model_path": model, "code_dir": code, "swap": pipeline.SwapConfig()}, cond,
            args.width, args.height, args.seconds, args.fps, args.steps, 8, args.seed,
        )
        torch.save({"video_lat": samples[label]["video_lat"], "audio_lat": samples[label]["audio_lat"]},
                   args.output_dir / f"{label}_latents.pt")
    results["video_latent"] = latent_metrics(samples["baseline"]["video_lat"], samples["purged"]["video_lat"])
    results["audio_latent"] = latent_metrics(samples["baseline"]["audio_lat"], samples["purged"]["audio_lat"])

    decoded = {}
    for label in ("baseline", "purged"):
        frames, audio, _ = pipeline.decode_samples(
            samples[label], args.video_vae, args.audio_vae,
            audio_stats_override=str(args.audio_stats) if args.audio_stats else "",
        )
        decoded[label] = (frames, audio)
        wav_path = args.output_dir / f"{label}.wav"
        write_wav(wav_path, audio)
        write_frames(args.output_dir / f"{label}_frames.npy", frames)
    results["video_frames"] = video_metrics(decoded["baseline"][0], decoded["purged"][0])
    results["audio_waveform"] = audio_metrics(decoded["baseline"][1], decoded["purged"][1])
    results["settings"] = {"width": args.width, "height": args.height, "seconds": args.seconds,
                           "fps": args.fps, "steps": args.steps, "seed": args.seed, "prompt": args.prompt}
    (args.output_dir / "metrics.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

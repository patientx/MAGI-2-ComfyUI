#!/usr/bin/env python3
"""Download MAGI-2 W4A8 weights (sharded or single file) into standard ComfyUI model folders."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

MAIN_REPO = "Alissonerdx/MAGI-2-ComfyUI"
WAN_VAE_REPO = "Wan-AI/Wan2.2-TI2V-5B"


def _default_models_root() -> Path:
    here = Path(__file__).resolve().parent
    # If placed inside ComfyUI/custom_nodes/<ext>/, default straight to ComfyUI/models
    if here.parent.name == "custom_nodes":
        return here.parent.parent / "models"
    return Path.cwd() / "models"


FOLDERS = ("diffusion_models", "text_encoders", "vae", "audio_vae", "vae_approx", "loras")


def _is_flat(base: Path) -> bool:
    """An earlier version of this script put everything directly in the --dir folder. Keep that, so nothing downloads twice."""
    names = ("magi2_video_vae.safetensors", "audio_latent_stats.safetensors", "qwen3.5_27b_w4a8_int.safetensors", "lf_progressive", "turbo_vae",
             "qtip_2bit_sharded", "qtip_15_mix_sharded", "w4a8_sharded",
             "magi2_qtip_2bit.safetensors", "magi2_qtip_15_mix.safetensors", "magi2_w4a8_int.safetensors")
    return any((base / n).exists() for n in names)


def _preview_decoder(base: Path, standard_layout: bool) -> dict:
    return {
        "kind": "file",
        "label": "lighttaew2_2_v2 (for the moving preview, 44 MB)",
        "repo_id": "lightx2v/Autoencoders",
        "filename": "lighttaew2_2_v2.safetensors",
        "local_dir": base / "vae_approx" if standard_layout else base,
    }


def _profiles() -> dict:
    return {
        "kind": "files",
        "label": "experts profiles for EntroPack models (small style files)",
        "repo_id": "Alissonerdx/MAGI-2-ComfyUI",
        "allow_patterns": ["magi2-profiles/*.safetensors"],
        "local_dir": _default_models_root().resolve(),  # the nodes look only in ComfyUI/models/magi2-profiles
    }


def _refiner(base: Path, standard_layout: bool) -> list[dict]:
    folder = base / "diffusion_models" if standard_layout else base
    plan = []
    if not (folder / "magi2_refiner" / "magi2_refiner_int8_convrot.safetensors").is_file():  # an earlier download
        plan.append({
            "kind": "file",
            "label": "Refiner, INT8 (7.0 GB)",
            "repo_id": MAIN_REPO,
            "filename": "magi2_refiner_int8_convrot.safetensors",
            "local_dir": folder,
        })
    plan.append({
        "kind": "file",
        "label": "One-step LoRA of the Refiner (1.18 GB)",
        "repo_id": MAIN_REPO,
        "filename": "loras/magi2_refiner_distill_1step_lora.safetensors",
        "local_dir": base,  # it arrives in the folder loras
    })
    return plan


def _build_plan(
    base: Path,
    standard_layout: bool,
    quant: str,
    fmt: str,
    non_moe: str,
    skip_te: bool,
    skip_aux: bool,
) -> list[dict]:
    if standard_layout:
        diff_dir = base / "diffusion_models"
        te_dir = base / "text_encoders"
        vae_dir = base / "vae"
        sound_dir = base / "audio_vae"
    else:
        # Everything directly in one folder, as earlier versions of this script did for --dir
        diff_dir = base
        te_dir = base
        vae_dir = base
        sound_dir = base

    if quant == "qtip":
        quant = "qtip2"
    plan: list[dict] = []
    if quant == "qtip2":
        if fmt == "sharded":
            plan.append({
                "kind": "snapshot",
                "label": "MAGI-2 QTIP TCQ 2-bit sharded (38 shards + model.safetensors.index.json, ~128 GiB, ~3.46 GiB/shard)",
                "repo_id": MAIN_REPO,
                "allow_patterns": ["qtip_2bit_sharded/**"],
                "local_dir": diff_dir,
            })
        else:
            plan.append({
                "kind": "file",
                "label": "MAGI-2 QTIP TCQ 2-bit single file (127.84 GiB)",
                "repo_id": MAIN_REPO,
                "filename": "magi2_qtip_2bit.safetensors",
                "local_dir": diff_dir,
            })
    elif quant == "qtip15":
        if fmt == "sharded":
            plan.append({
                "kind": "snapshot",
                "label": "MAGI-2 QTIP-1.5-Mix sharded (41 shards + model.safetensors.index.json, ~105 GiB)",
                "repo_id": MAIN_REPO,
                "allow_patterns": ["qtip_15_mix_sharded/**"],
                "local_dir": diff_dir,
            })
        else:
            plan.append({
                "kind": "file",
                "label": "MAGI-2 QTIP-1.5-Mix single file (105.34 GiB)",
                "repo_id": MAIN_REPO,
                "filename": "magi2_qtip_15_mix.safetensors",
                "local_dir": diff_dir,
            })
    elif quant in ("lf-ternary", "lf-2bit", "lf-24bit"):
        nm = ("w6a8" if quant == "lf-ternary" else "bf16") if non_moe == "auto" else non_moe
        nm_file = f"lf_progressive/magi2_lf_non_moe_{nm}.safetensors"
        nm_size = "18.79 GiB" if nm == "w6a8" else "34.81 GiB"
        plan.append({
            "kind": "file",
            "label": f"LatentFlow non-MoE backbone ({nm.upper()}, {nm_size})",
            "repo_id": MAIN_REPO,
            "filename": nm_file,
            "local_dir": diff_dir,
        })
        if quant == "lf-ternary":
            plan.append({
                "kind": "snapshot",
                "label": "LatentFlow Ternary 1.60 bpw MoE experts (36 shards + index, ~94 GiB)",
                "repo_id": MAIN_REPO,
                "allow_patterns": ["lf_progressive/lf_experts_ternary_sharded/**"],
                "local_dir": diff_dir,
            })
        elif quant == "lf-2bit":
            plan.append({
                "kind": "snapshot",
                "label": "LatentFlow 2-bit Pure 2.00 bpw MoE experts (36 shards + index, ~115 GiB)",
                "repo_id": MAIN_REPO,
                "allow_patterns": ["lf_progressive/lf_experts_2bit_sharded/**"],
                "local_dir": diff_dir,
            })
        else:
            plan.append({
                "kind": "snapshot",
                "label": "LatentFlow 2-bit + 2->4-bit MoE experts (72 shards + indexes, ~230 GiB)",
                "repo_id": MAIN_REPO,
                "allow_patterns": [
                    "lf_progressive/lf_experts_2bit_sharded/**",
                    "lf_progressive/lf_experts_2bit_to_4bit_sharded/**",
                ],
                "local_dir": diff_dir,
            })
    elif quant.startswith("entropack-"):
        pe_map = {
            "entropack-pe-1.8b": ("entropack_perexpert_1.8b_sharded", "123.8 GB (115.3 GiB)"),
            "entropack-pe-2.2b": ("entropack_perexpert_2.2b_sharded", "147.0 GB (136.9 GiB)"),
            "entropack-pe-3b": ("entropack_perexpert_3b_sharded", "193.3 GB (180.1 GiB)"),
            "entropack-pe-3.4b": ("entropack_perexpert_3.4b_sharded", "216.5 GB (201.7 GiB)"),
            "entropack-1.7b": ("entropack_1.7b_sharded", "114 GB"),
            "entropack-2b": ("entropack_2b_sharded", "131 GB"),
            "entropack-2.3b": ("entropack_2.3b_sharded", "149 GB"),
            "entropack-3b": ("entropack_3b_sharded", "190 GB"),
            "entropack-3.4b": ("entropack_3.4b_sharded", "213 GB"),
            "entropack-8b": ("entropack_8b_sharded", "486 GB (453 GiB)"),
        }
        folder, sz = pe_map[quant]
        plan.append({
            "kind": "snapshot",
            "label": f"MAGI-2 EntroPack {folder} (41 shards + index, {sz})",
            "repo_id": MAIN_REPO,
            "allow_patterns": [f"{folder}/**"],
            "local_dir": diff_dir,
        })
    elif fmt == "sharded":
        plan.append({
            "kind": "snapshot",
            "label": "MAGI-2 W4A8 sharded (41 shards + model.safetensors.index.json, ~256 GiB)",
            "repo_id": MAIN_REPO,
            "allow_patterns": ["w4a8_sharded/**"],
            "local_dir": diff_dir,
        })
    else:
        plan.append({
            "kind": "file",
            "label": "MAGI-2 W4A8 single file (256.09 GiB)",
            "repo_id": MAIN_REPO,
            "filename": "magi2_w4a8_int.safetensors",
            "local_dir": diff_dir,
        })

    if not skip_te:
        plan.append({
            "kind": "file",
            "label": "Qwen3.5-27B W4A8 text encoder (17.00 GiB, 0.90 GiB VRAM streamed)",
            "repo_id": MAIN_REPO,
            "filename": "qwen3.5_27b_w4a8_int.safetensors",
            "local_dir": te_dir,
        })

    if not skip_aux:
        # The folders of an earlier download do the same: no second copy
        if not (vae_dir / "turbo_vae" / "model.safetensors").is_file():
            plan.append({
                "kind": "file",
                "label": "Video decoder (409 MB)",
                "repo_id": MAIN_REPO,
                "filename": "magi2_video_vae.safetensors",
                "local_dir": vae_dir,
            })
        if not ((vae_dir / "ear_vae" / "pretrained_weight" / "ear_vae_44k.pyt").is_file() and (diff_dir / "audio_latent_stats.safetensors").is_file()):
            plan.append({
                "kind": "file",
                "label": "Audio decoder (564 MB)",
                "repo_id": MAIN_REPO,
                "filename": "magi2_audio_vae.safetensors",
                "local_dir": sound_dir,
            })
        plan.extend([
            {
                "kind": "file",
                "label": "Wan2.2_VAE.pth (for Image-to-Video first frame)",
                "repo_id": WAN_VAE_REPO,
                "filename": "Wan2.2_VAE.pth",
                "local_dir": vae_dir,
            },
            _preview_decoder(base, standard_layout),
        ])
    return plan


def _name_in_list(quant: str, fmt: str, non_moe: str) -> str:
    """The name that the model has in the list of the Load Model node."""
    if quant.startswith("lf-"):
        if non_moe == "auto":
            non_moe = "w6a8" if quant == "lf-ternary" else "bf16"
        return f"lf_progressive/magi2_lf_non_moe_{non_moe}.safetensors"
    if quant.startswith("entropack-"):
        return quant.replace("-pe-", "_perexpert_").replace("entropack-", "entropack_") + "_sharded"
    folder, single = {
        "qtip2": ("qtip_2bit_sharded", "magi2_qtip_2bit.safetensors"),
        "qtip15": ("qtip_15_mix_sharded", "magi2_qtip_15_mix.safetensors"),
        "w4a8": ("w4a8_sharded", "magi2_w4a8_int.safetensors"),
    }[quant]
    return folder if fmt == "sharded" else single


def _tell_comfyui(folder: Path, comfy: Path | None = None, flat: bool = False) -> bool:
    """Add ``folder`` to ComfyUI's extra_model_paths.yaml, so that its models show up in the lists."""
    comfy = comfy or _default_models_root().resolve().parent
    config = comfy / "extra_model_paths.yaml"
    old = config.read_text(encoding="utf-8") if config.is_file() else ""
    path = json.dumps(folder.as_posix(), ensure_ascii=False)
    entries = ("magi2: .",) if flat else tuple(f"{f}: {f}" for f in FOLDERS)
    body = f"    base_path: {path}\n" + "".join(f"    {e}\n" for e in entries)
    if body in old:
        return True
    name, n = "magi2_models", 2
    while f"{name}:" in old:
        name, n = f"magi2_models_{n}", n + 1
    lines = f"{name}:\n{body}"
    if (comfy / "main.py").is_file():
        with config.open("a", encoding="utf-8") as f:
            f.write(("\n" if old and not old.endswith("\n") else "") + lines)
        print(f"Added {folder} to {config}")
        return True
    print(f"Add these lines to the extra_model_paths.yaml of your ComfyUI:\n\n{lines}")
    return False


def main() -> int:
    ap = argparse.ArgumentParser(
        description="Download MAGI-2 weights (QTIP TCQ 2-bit or W4A8) into standard ComfyUI folders."
    )
    ap.add_argument(
        "--quant",
        choices=[
            "qtip2", "qtip", "qtip15", "w4a8", "lf-ternary", "lf-2bit", "lf-24bit",
            "entropack-pe-1.8b", "entropack-pe-2.2b", "entropack-pe-3b", "entropack-pe-3.4b",
            "entropack-1.7b", "entropack-2b", "entropack-2.3b", "entropack-3b", "entropack-3.4b", "entropack-8b",
        ],
        default="qtip2",
        help=(
            "Quantization variant: 'qtip2' (or 'qtip', default, 127.84 GiB), 'qtip15' (105.34 GiB, softer picture), 'w4a8' (256.09 GiB), "
            "'entropack-pe-1.8b' (123.8 GB), 'entropack-pe-2.2b' (147.0 GB), 'entropack-pe-3b' (193.3 GB), 'entropack-pe-3.4b' (216.5 GB), "
            "'entropack-1.7b', 'entropack-2b', 'entropack-2.3b', 'entropack-3b', 'entropack-3.4b' (the same bits for every expert), 'entropack-8b' (486 GB), "
            "'lf-2bit' (2.00 bpw, ~115 GiB MoE), 'lf-24bit' (2+4-bit, ~230 GiB MoE), "
            "or legacy 'lf-ternary' (1.60 bpw, ~94 GiB MoE; the low-end PC version)."
        ),
    )
    ap.add_argument(
        "--non-moe",
        choices=["auto", "bf16", "w6a8"],
        default="auto",
        help="Non-MoE backbone for lf-ternary/lf-2bit/lf-24bit ('auto' picks w6a8 for lf-ternary, bf16 otherwise).",
    )
    ap.add_argument(
        "--format",
        choices=["sharded", "single"],
        default="sharded",
        help="Download 'sharded' (default, resumable ~3.5 GiB shards) or 'single' unified .safetensors file.",
    )
    ap.add_argument(
        "--dir",
        type=Path,
        default=None,
        help="Another models folder, for example on a faster SSD. It gets the same folders as ComfyUI/models: diffusion_models, text_encoders, vae, audio_vae.",
    )
    ap.add_argument("--skip-text-encoder", action="store_true", help="Skip qwen3.5_27b_w4a8_int.safetensors.")
    ap.add_argument("--skip-aux", action="store_true", help="Skip the video decoder, the audio decoder and Wan2.2_VAE.pth.")
    ap.add_argument("--preview", action="store_true", help="Only download the small decoder for the moving preview (44 MB).")
    ap.add_argument("--profiles", action="store_true", help="Only download the experts profiles, such as anime (small files, for every model except Ternary).")
    ap.add_argument("--refiner", action="store_true", help="Only download the Refiner and its one-step LoRA (8 GB).")
    ap.add_argument("--dry-run", action="store_true", help="Show what would be downloaded without touching the network.")
    args = ap.parse_args()
    if args.quant == "qtip":
        args.quant = "qtip2"

    base = _default_models_root().resolve() if args.dir is None else args.dir.expanduser().resolve()
    other_drive = base != _default_models_root().resolve()
    standard_layout = not (other_drive and _is_flat(base))
    plan = _build_plan(base, standard_layout, args.quant, args.format, args.non_moe, args.skip_text_encoder, args.skip_aux)
    if args.preview:
        plan = [_preview_decoder(base, standard_layout)]
    elif args.profiles:
        plan = [_profiles()]
    elif args.refiner:
        plan = _refiner(base, standard_layout)

    layout_label = "standard ComfyUI folders" if standard_layout else "all in one folder, as in your earlier download"
    print(f"MAGI-2 ({args.quant}/{args.format}) download plan ({layout_label}) -> {base}")
    for i, item in enumerate(plan, 1):
        print(f"  [{i}/{len(plan)}] {item['label']}")
        print(f"        repo={item['repo_id']} -> {item['local_dir']}")

    if args.dry_run:
        print("\n[dry-run] No files were downloaded.")
        return 0

    try:
        from huggingface_hub import hf_hub_download, snapshot_download
    except ImportError as exc:
        raise SystemExit("Install huggingface_hub first: pip install huggingface_hub") from exc

    for i, item in enumerate(plan, 1):
        print(f"\n[{i}/{len(plan)}] Downloading: {item['label']} ...", flush=True)
        local_dir = Path(item["local_dir"])
        local_dir.mkdir(parents=True, exist_ok=True)
        if item["kind"] == "file":
            hf_hub_download(
                repo_id=item["repo_id"],
                filename=item["filename"],
                local_dir=str(local_dir),
            )
        else:
            kwargs = {
                "repo_id": item["repo_id"],
                "local_dir": str(local_dir),
            }
            if "allow_patterns" in item:
                kwargs["allow_patterns"] = item["allow_patterns"]
            if "ignore_patterns" in item:
                kwargs["ignore_patterns"] = item["ignore_patterns"]
            snapshot_download(**kwargs)

    print("\nDone.")
    if args.profiles:
        print("Press R in ComfyUI and choose the profile in 'MAGI-2 · Use Experts Profile'.")
        return 0
    if other_drive:
        _tell_comfyui(base, flat=not standard_layout)
    if args.refiner:
        print("Restart ComfyUI and open examples/t2v_refiner.json.")
        return 0
    if args.preview:
        print("The next video shows a sharp moving preview in the sampler.")
        return 0
    print("Restart ComfyUI. In 'MAGI-2 · Load Model', choose:", _name_in_list(args.quant, args.format, args.non_moe))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

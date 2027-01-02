# Setup guide

You only need this page if the [3 steps](https://github.com/alisson-anjos/MAGI-2-ComfyUI#start-in-3-steps) are not enough.

## Which version of the model?

**Take QTIP 2-bit.** Change only for one of these reasons:

| Reason | Version | Size | Download |
| --- | --- | ---: | --- |
| None: the recommended one | **QTIP 2-bit** | 128 GiB | `python download_models.py` |
| Low-end PC, little disk space or RAM | QTIP-1.5-Mix | 105 GiB | `python download_models.py --quant qtip15` |
| Low-end PC, slow SSD | Ternary | 115 GiB | `python download_models.py --quant lf-ternary` |
| 4 bits for every expert, fast SSD (Per-Expert 3.4b is smaller and had less error in our 4-layer test) | W4A8 | 256 GiB | `python download_models.py --quant w4a8` |
| Best quality per GB (NVIDIA, EntroPack) | **Per-Expert 1.8b / 2.2b / 3b / 3.4b** | 124–217 GB | `python download_models.py --quant entropack-pe-2.2b` |

Every version also needs about 20 GB for the text encoder and the decoders.

- **EntroPack Per-Expert** (`entropack-pe-1.8b`, `2.2b`, `3b`, `3.4b`) needs `python install_entropack.py` once first (never modifies `torch`). See [docs/ENTROPACK.md](docs/ENTROPACK.md#per-expert-entropack).
- **QTIP-1.5-Mix** is a little softer. With the LoRA, use 8 steps.
- **Ternary** is called `lf_progressive/magi2_lf_non_moe_w6a8.safetensors` in the list of *Load Model*. It is made for low-end PCs: fine detail such as fur and fabric is softer and can show a woven pattern, and the LoRA can leave coloured bands. Use 8 steps or more without the LoRA.

## One file or a folder?

The commands above download a **folder** with many parts. Rather have **one single file**, with no folders or parts to deal with? Add `--format single`:

```bash
python download_models.py --format single                   # QTIP 2-bit, one file
python download_models.py --quant qtip15 --format single    # QTIP-1.5-Mix, one file
python download_models.py --quant w4a8 --format single      # W4A8, one file
```

The model is exactly the same. You need the folder **or** the file, not both. Ternary and Per-Expert EntroPack come as sharded folders.

## Memory

Leave `ram_gb` in *MAGI-2 · Load Model* at 0: it then uses most of the RAM that is free. To set it yourself:

| Your RAM | `ram_gb` |
| --- | ---: |
| 32 GB | 8 |
| 64 GB | 40 |
| 128 GB | 100 |
| 256 GB | 160 |

With 256 GB of RAM, QTIP 2-bit fits completely, and nothing is read from the SSD after the first step.

Leave `vram_preset` at *Auto (Detect GPU)*. It keeps more room free for larger or longer videos, such as 1280×720.

## Folders

One file in each folder, as for other models in ComfyUI. `download_models.py` puts everything here:

```text
ComfyUI/models/
├── diffusion_models/   magi2_qtip_2bit.safetensors           the model, or its folder qtip_2bit_sharded
├── text_encoders/      qwen3.5_27b_w4a8_int.safetensors      reads the prompt
├── vae/                magi2_video_vae.safetensors           makes the picture
│                       Wan2.2_VAE.pth                        only for pictures and references
├── audio_vae/          magi2_audio_vae.safetensors           makes the sound
├── vae_approx/         lighttaew2_2_v2.safetensors           optional, a sharp preview
├── loras/              magi2_dmd2_v3_4-6step_WIP_g0042.safetensors   optional, for 6 to 8 steps
└── magi2-profiles/     anime_v2.safetensors and others       optional, experts profiles (styles)
```

Every field of the nodes can stay on `auto`: the files are found by themselves.

The model comes as one file or as a folder with the same model in parts of about 3.5 GB. A stopped download of the folder goes on where it was, so it is the default. For one file, add `--format single`.

> **Changed in 0.2.40: one file in each ComfyUI folder.** You already have the files? **Keep them where they are.** Nothing to move or download again, and your saved workflows still open.
>
> For a new download, update the nodes first, then:
>
> | Before | Now |
> | --- | --- |
> | `vae/turbo_vae/` (folder) | `vae/magi2_video_vae.safetensors` |
> | `vae/ear_vae/` (folder) | `audio_vae/magi2_audio_vae.safetensors` |
> | `audio_latent_stats.safetensors` | not needed, it is inside the audio file |
> | `text_encoders/Qwen3.5-27B/` (tokenizer) | not needed, it comes with the nodes |

## The model on another SSD

```bash
python download_models.py --dir D:/magi2
```

This makes the same folders as above in `D:/magi2`, downloads the files into them and adds them to ComfyUI's `extra_model_paths.yaml`. After a restart, the model is in the list of *MAGI-2 · Load Model*. You never have to type a path in a node.

ComfyUI Desktop, or files that you moved by hand? Put these lines in `extra_model_paths.yaml` yourself:

```yaml
magi2_models:
    base_path: "D:/magi2"
    diffusion_models: diffusion_models
    text_encoders: text_encoders
    vae: vae
    audio_vae: audio_vae
    vae_approx: vae_approx
    loras: loras
```

Restart ComfyUI afterwards.

Are all your files together in one folder, from an earlier download? That works too, no need to move them: write `magi2: .` in place of the six folder lines.

## Download by hand

Run these in the `ComfyUI` folder.

```bash
# The model, one file of 137 GB
hf download Alissonerdx/MAGI-2-ComfyUI magi2_qtip_2bit.safetensors --local-dir models/diffusion_models

# The text encoder. One file: its tokenizer comes with the node
hf download Alissonerdx/MAGI-2-ComfyUI qwen3.5_27b_w4a8_int.safetensors --local-dir models/text_encoders

# The decoders
hf download Alissonerdx/MAGI-2-ComfyUI magi2_video_vae.safetensors --local-dir models/vae
hf download Alissonerdx/MAGI-2-ComfyUI magi2_audio_vae.safetensors --local-dir models/audio_vae
hf download Wan-AI/Wan2.2-TI2V-5B Wan2.2_VAE.pth --local-dir models/vae
```

Another version, or the model in parts? Name its folder instead, for example `qtip_15_mix_sharded`, `w4a8_sharded` or `entropack_perexpert_2.2b_sharded`:

```bash
hf download Alissonerdx/MAGI-2-ComfyUI --include "qtip_2bit_sharded/*" --local-dir models/diffusion_models
```

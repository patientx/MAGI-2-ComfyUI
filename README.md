# MAGI-2 for ComfyUI

Make video **with sound** with Sand.ai's 482B [MAGI-2](https://huggingface.co/sand-ai/MAGI-2) on a home PC. You need an NVIDIA card with 12 GB of VRAM or more, 32 GB of RAM or more, and an NVMe SSD with 150 GB free. AMD cards are [experimental](docs/YOUR_PC.md#amd-cards-experimental).

<p align="center">
  <a href="https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/granny_720p_6_steps.mp4"><img src="assets/samples/granny_720p.jpg" width="85%" alt="An elderly woman in a yellow raincoat on a skateboard, with a small white dog" /></a><br />
  <a href="https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/granny_720p_6_steps.mp4"><strong>Play with sound</strong></a> · 1280×720, 6 steps, RTX 5090
</p>

## New: Experts Profiles (experimental), change the style without a LoRA

> **Experimental.** It works best in **short scenes**. In our 15 second test with fast movement, the profile also changed the scene, and feathers became soft. (We first blamed the profile for a bird that turned around and for misplaced claws. The model does that without a profile too.) Always compare with `strength` 0 and the same seed, and leave the profile off for a final long video if it looks worse. The example video was made with the first version; newer ones give a slightly different picture. We are still improving it.
>
> **Image to video:** with a real photo as the first frame, the anime profile changed almost nothing in our test. The same prompt and seed without the photo became a drawing, although the prompt asked for 35mm film and real skin. The first frame stays as it is, and the video follows its look. To get a style, use the picture as a **reference** instead (reference to video, example below), or try a first frame that already has the style. (One scene, one seed, Per-Expert 3.4b with the DMD2 LoRA.)

<p align="center">
  <a href="https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/experts_profile_strength.mp4"><img src="assets/samples/experts_profile_strength.jpg" width="85%" alt="The same scene without a profile, with the anime profile, with realism, and with strong anime" /></a><br />
  <a href="https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/experts_profile_strength.mp4"><strong>Play the video</strong></a> · One prompt, one seed, no style word: no profile, anime, realism and strong anime
</p>

<p align="center">
  <a href="https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/experts_profile_r2v.mp4"><img src="assets/samples/experts_profile_r2v.jpg" width="95%" alt="A knight drinks in a tavern: realistic without a profile on the left, drawn with the anime profile on the right" /></a><br />
  <a href="https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/resolve/main/samples/experts_profile_r2v.mp4"><strong>Play the video</strong></a> · Reference to video: same reference picture, prompt and seed, without a profile and with `anime`. The reference was a realistic picture of a knight. Per-Expert 1.8b with the DMD2 LoRA, 8 steps, 1280×720, no sound in this comparison
</p>

**It finds which parts of the experts work more for each style, and turns them up.** The result is a 38 MB file that you can share. It is not a LoRA and not an embedding: your prompt and the model files stay the same.

- **Use one:** run `python download_models.py --profiles` to get [`anime_v2`, `realism_v2`, `cartoon_3d` and the first versions](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/tree/main/magi2-profiles), then open [this workflow](examples/t2v_experts_profile.json)
- **Update to 0.2.27 or newer.** Making a profile stopped with an error from 0.2.22 to 0.2.26. Older versions could smear feathers, rock and clouds with `realism` (before 0.2.21) or made styles too weak (0.2.21 to 0.2.24). Now the experts may share the work in another way while every point of the picture keeps its total. In our four short scenes `anime` at `strength` 1 is strong again. **`realism` is still weak in one case:** in a 15 second scene whose prompt already asked for a realistic look, the stains were gone but feathers became softer than without a profile. Use `realism` for prompts that come out too much like a drawing, not for scenes that are already realistic. For cleaner texture set `last_step` to 4 of 8 steps.
- **Make your own from words:** [this workflow](examples/create_experts_profile.json). It needs one calibration per style, which can take a while: 23 minutes on an RTX 5090 with EntroPack 3.4b, longer on a slower PC
- **Make your own from pictures or videos (early test):** [this workflow](examples/create_experts_profile_from_files.json) learns from 4 to 8 files in one look, 10 to 21 minutes on an RTX 5090. Needs version 0.2.33
- **How it works:** [the guide](docs/EXPERTS_PROFILES.md)

Experimental. The same file works with **EntroPack, QTIP and W4A8** (W4A8 not tested in a video yet), not with Ternary. QTIP and W4A8 need version 0.2.20 of the nodes or newer.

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

## Start in 3 steps

**1. Install the nodes**

```bash
cd ComfyUI/custom_nodes
git clone https://github.com/alisson-anjos/MAGI-2-ComfyUI.git
cd MAGI-2-ComfyUI
pip install -r requirements.txt
```

**2. Download the model.** Find your PC and run its command in the same folder:

| Your PC | Version | Command |
| --- | --- | --- |
| RTX 4090 or 5090, 64 GB of RAM or more. **Also if you are not sure** | QTIP 2-bit, 128 GiB | `python download_models.py` |
| 12 to 16 GB card, or 32 to 48 GB of RAM | QTIP-1.5-Mix, 105 GiB. A little softer | `python download_models.py --quant qtip15` |
| Low-end PC or a slow SSD | Ternary, 115 GiB. The low-end PC version | `python download_models.py --quant lf-ternary` |
| RTX 5090 with 256 GB of RAM and a fast SSD | W4A8, 256 GiB. 4 bits for every expert. Per-Expert 3.4b is smaller and had less error in our 4-layer test | `python download_models.py --quant w4a8` |
| EntroPack Per-Expert (best quality per GB, 124–217 GB) | Per-Expert `1.8b` / `2.2b` / `3b` / `3.4b` | `python download_models.py --quant entropack-pe-2.2b` |

Other cards and 32, 64, 128 or 256 GB of RAM, with our times: [Your PC](docs/YOUR_PC.md). More RAM makes every version faster. Each also needs about 20 GB for the text encoder and the decoders; everything goes into the right folders.

**One single file instead of a folder with many parts?** Add `--format single` to the command (not for Ternary).

**Using EntroPack models (`entropack_*`)?** Run this once first — it auto-detects CUDA 12.x vs 13.x and never modifies `torch`:

```bash
python install_entropack.py
```

*(What it installs: `numpy>=1.23`, `dahuffman>=0.4`, `cupy-cuda12x<14` for CUDA 12.x or `cupy-cuda13x>=14` for CUDA 13.x, and `entropack` with `--no-deps`. You do **not** need this for QTIP, W4A8 or Ternary. See [docs/ENTROPACK.md](docs/ENTROPACK.md).)*

### Per-Expert EntroPack & Mamad Attention (v0.2.18+)

**Per-Expert EntroPack** (`chunk=32`, `non_moe=8.0b`) gives more bits to the heaviest routed experts and fewer to the rest. All 4 validated tiers are on [Hugging Face `main`](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/tree/main) (4-layer Exp 9 error vs original BF16 across `L02, L10, L20, L36`):

| Model | Size | Video err ↓ | Audio err ↓ | `S0 cos` ↑ | Download |
| --- | ---: | ---: | ---: | ---: | --- |
| **Per-Expert `1.8b`** | `124 GB` | `0.1170` | `0.0294` | `0.9940` | `python download_models.py --quant entropack-pe-1.8b` |
| **Per-Expert `2.2b`** | `147 GB` | `0.0626` | `0.0151` | `0.9973` | `python download_models.py --quant entropack-pe-2.2b` |
| **Per-Expert `3b`** | `193 GB` | `0.0203` | `0.0053` | `0.9992` | `python download_models.py --quant entropack-pe-3b` |
| **Per-Expert `3.4b`** | `217 GB` | **`0.0114`** | **`0.0038`** | **`0.9993`** | `python download_models.py --quant entropack-pe-3.4b` |
| *Uniform EntroPack `2.3b`* | *`149 GB`* | *`0.1065`* | *`0.1065`* | *`0.9698`* | `python download_models.py --quant entropack-2.3b` |
| *Uniform EntroPack `3.4b`* | *`213 GB`* | *`0.0228`* | *`0.0228`* | *`0.9936`* | `python download_models.py --quant entropack-3.4b` |
| *EntroPack `8b`* | *`486 GB`* | `0.00005` | `0.00005` | `0.99999` | `python download_models.py --quant entropack-8b` |
| *Ref: `W4A8` (`gs=64`)* | *`256 GB`* | *`0.0222`* | *`0.0225`* | *`0.9942`* | `python download_models.py --quant w4a8` |

- **EntroPack `8b` is new and very large.** It is almost the original model in our 4-layer test, but we have not made a video with it yet. Unpacking it takes about 20 seconds per step on an RTX 5090, against 8 for Per-Expert `3.4b`. Without about 500 GB of RAM, most of it is read from the SSD in every step. For most people Per-Expert `3.4b` is the better choice.
- **Same footprint, much lower error:** Per-Expert `2.2b` (`147 GB`) cuts video error by **41%** and audio error by **7×** vs Uniform `2.3b` (`149 GB`); Per-Expert `3.4b` (`217 GB`) cuts video error in **half** and audio error by **6×** vs Uniform `3.4b` and `W4A8` (`256 GB`). Existing uniform EntroPack checkpoints keep working unchanged.
- **Optional `INT8 (Fast)` MoE (`MAGI2LoadModel` → `entropack_compute`):** runs EntroPack experts on INT8 Tensor Cores on RTX 40/50 cards.
- **`Mamad Attention` (new default):** bundles native precompiled CUDA INT8 attention kernels with exact learned sinks from [ComfyUI-MAGI2-Mamad](https://github.com/mamad8c/ComfyUI-MAGI2-Mamad) (`~2.6–2.9×` faster attention on RTX 30/40/50 & A100, Linux & Windows, zero extra installs; auto-falls back to `Flash H8` on other cards). Details, study & benchmarks: [Quantization Study](docs/QUANTIZATION_STUDY.md#per-expert-entropack-4-layer-exp-9-l02-l10-l20-l36-vs-bf16) · [EntroPack Guide](docs/ENTROPACK.md#per-expert-entropack) · [Attention Options](ATTENTION.md).

> **EntroPack 1.7b: generate at 720p or larger** (`1280×720`, or `720×1280` for portrait). Below that, this version shows many artifacts.

The model on another SSD: add `--dir D:/magi2`. Details in the [setup guide](SETUP_GUIDE.md).

**3. Make a video.** Restart ComfyUI, drag [`t2v_clean.json`](examples/t2v_clean.json) onto it, write your prompt and press Run.

### 8 steps without a DMD LoRA (recommended)

**You can generate video with audio in 8 steps using the base MAGI-2 model. No DMD or DMD2 LoRA is required.** Update [MAGI-2-ComfyUI](https://github.com/alisson-anjos/MAGI-2-ComfyUI), restart ComfyUI and open the [text-to-video workflow](https://github.com/alisson-anjos/MAGI-2-ComfyUI/blob/main/examples/t2v_clean.json). In **MAGI-2 · Sampler**, use these settings.

| Setting | Value |
| --- | --- |
| `sampler_name` | `unipc2_bh2_logsnr` |
| `scheduler` | `magi2_shifted` |
| `steps` | `16` for the best quality (our suggestion), `8` for half the time |
| `video_shift` / `audio_shift` | `7` / `3` |
| `speed_mode` / `grow` | `Exact` / `Off` |
| `attention_backend` | `Mamad Attention` *(default: native INT8 CUDA, auto-falls back to `Flash H8` on other cards)* |

Leave the optional SAMPLER and SIGMAS inputs disconnected. The [UniPC method](https://arxiv.org/abs/2302.04867) is general. This **MAGI-2-specific implementation** uses second-order BH2 with a LogSNR schedule for video and audio. `unipc2_bh2_shifted` is the same solver with the model's own schedule. ComfyUI's standard `uni_pc_bh2` uses a different schedule and solver configuration.

> **Few steps:** with 4 steps, the LogSNR schedule can cause ghosting: doubled or smeared arms, legs and bodies, mostly in fast motion. Our 720p fight scene showed it at 4 steps with the DMD2 LoRA, with both Euler and UniPC2. With 8 steps and no LoRA we did not see it in the same scene. The workflows are set to LogSNR with 8 steps. **Without a LoRA we suggest 16** when you have the time: fast movement keeps its shape better. For fewer steps choose `unipc2_bh2_shifted` or `euler`. Keep `scheduler` on `magi2_shifted` (not `normal`) in every case.

> **EntroPack 1.7b in very short clips:** at 1 second and 8 steps without a LoRA, things that move fast can melt. In our test (two scenes with movement, one seed) each of these fixed most of it: the DMD2 LoRA, EntroPack Per-Expert 1.8b, 16 steps, or a 5 second clip.

**The [DMD2 LoRA](DISTILL_LORAS.md) is optional.** We recommend these settings without it: that is the model as it was made, and the LoRA is still in training. With the LoRA use 8 steps; the rest stays the same: `unipc2_bh2_logsnr` and `magi2_shifted`.

Our first 8-step test ran on an RTX 5090 with EntroPack 1.7b at 1280×720, 25 frames, 12.5 fps, seed 42. The run used eight model evaluations without LoRA, Spark, step reuse or a Refiner. Quality can vary with the scene and quantization.

Not sure about the settings? In *MAGI-2 · Hardware Advisor*, on the left of every workflow, press **Apply to MAGI-2 Nodes**. It fills in what fits your PC.

### Optional EntroPack mHC Cache

For one clip with 8 or more steps, try **mHC Cache (EntroPack, experimental)** in `speed_mode`. Use `euler` or UniPC2 BH2, turn Grow off and disconnect LoRAs. Our [mHC Cache experiments](docs/MHC_CACHE.md) showed 12.6% less sampling time in one 8-step comparison. Motion and fine detail can change. Exact remains the default.

## Workflows

| I want to | Open |
| --- | --- |
| try UniPC2 + mHC Cache at 720p without a LoRA | [8-step workflow](examples/t2v_entropack_720p_unipc_mhc.json) · [API](examples/t2v_entropack_720p_unipc_mhc_api.json) |
| make a video from text | [`t2v_clean.json`](examples/t2v_clean.json) |
| use the optional LoRA (8 steps) | [`t2v_dmd2_6step_clean.json`](examples/t2v_dmd2_6step_clean.json) and [the LoRA](DISTILL_LORAS.md) |
| start from my picture | [`i2v_low_vram.json`](examples/i2v_low_vram.json) |
| use people or things from my pictures | [`r2v_low_vram.json`](examples/r2v_low_vram.json) |
| make a video for my own voice or music | [`t2v_your_sound.json`](examples/t2v_your_sound.json) |
| make a clip larger and smoother after sampling | [`t2v_refiner.json`](examples/t2v_refiner.json) · [Refiner files](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI/tree/main) · [Setup and LoRA](docs/NODES.md#refiner) |
| make videos from several prompts at once | [`t2v_multi_prompt_batch.json`](examples/t2v_multi_prompt_batch.json) |
| generate two seeds in one EntroPack pass | [Two-clip workflow](examples/t2v_entropack_batch2.json) · [RTX 4090 measurements](docs/BENCHMARKS.md#two-seeds-in-one-pass-on-an-rtx-4090) |
| use EntroPack + Mixed-BPP Builder (8 steps) | [`t2v_entropack_builder_6step.json`](examples/t2v_entropack_builder_6step.json) *(run `python install_entropack.py` first)* |
| change the style with a small profile file, without a LoRA | [Use a profile](examples/t2v_experts_profile.json) · [make a profile](examples/create_experts_profile.json) · [Guide](docs/EXPERTS_PROFILES.md) |
| fast 720p (`1280×720`, 10s, Spark 30% + EntroPack) | [`t2v_entropack_720p_spark.json`](examples/t2v_entropack_720p_spark.json) |

Files that end in `_api.json` are for scripts, not for the ComfyUI window.

## Which settings?

| | Size | Steps |
| --- | --- | --- |
| First tries | 640×352 | 8 |
| Good quality | 896×512 | 8 |
| Best detail, slowest | 1280×720 | 8 or more |

The panel in the sampler shows the time before you start, once you have made a first video, and a moving preview after every step, so you can stop a video that goes wrong. Updated from an older version? Run `python download_models.py --preview` once for a sharp preview (44 MB).

Leave the other settings as they are in the workflow. Do not use 4 steps: people and moving things leave ghosts.

## Something is wrong?

| Problem | Try |
| --- | --- |
| Red nodes or missing fields | `git pull` in `custom_nodes/MAGI-2-ComfyUI`, restart ComfyUI, open the workflow again |
| Out of VRAM | Update the nodes, leave `vram_preset` at *Auto*, or choose a smaller size or shorter video |
| The PC gets very slow | Set `ram_gb` to a low number, such as 8 |
| Every step is slow | Close other programs to free RAM, and keep the model on an NVMe SSD |
| Coloured stains at 1280×720 with the LoRA | [Download the LoRA again](DISTILL_LORAS.md): the first file had this fault |

Still stuck? [Open an issue](https://github.com/alisson-anjos/MAGI-2-ComfyUI/issues) with your card, RAM and the error text.

## More

- [Your PC](docs/YOUR_PC.md): what to download for your card and RAM, and times
- [Setup guide](SETUP_GUIDE.md): other model versions, low-end PCs, folders, memory
- [How to write prompts](docs/PROMPTS.md)
- [Make your own EntroPack version](docs/MAKE_ENTROPACK.md): choose the bits, and measure the quality
- [Every node](docs/NODES.md) and [attention options](ATTENTION.md)
- [Samples](SAMPLES.md) and [benchmarks](docs/BENCHMARKS.md)
- Experiments: [attention](docs/ATTENTION_STUDY.md), [quantization](docs/QUANTIZATION_STUDY.md), and [EntroPack](docs/ENTROPACK.md) *(optional runtime: `python install_entropack.py`, never modifies `torch`)*
- [Model files on Hugging Face](https://huggingface.co/Alissonerdx/MAGI-2-ComfyUI)

## License

Non-commercial use only, under the MAGI Model Community License: [LICENSE](LICENSE), [NOTICE](NOTICE). The model was quantized with [LatentFlow](https://github.com/alisson-anjos/LatentFlow).

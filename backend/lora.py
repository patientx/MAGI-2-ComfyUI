"""Activation-space LoRA loader & applicator for MAGI-2 GroupedLinear layers.

Works identically on top of W4A8, W4A16 audio/text outlier protection, BF16 fallback,
and future low-bit checkpoints because deltas are added directly in activation space.

Checkpoint format (``.safetensors``):
- ``<module_prefix>.lora_A`` / ``.lora_B`` (also ``.lora_A.weight``/``.lora_B.weight``,
  ``.lora_A.default.weight``/``.lora_B.default.weight``, ``.lora_down.weight``/``.lora_up.weight``):
  ``[rank, in_features]`` (shared / ``num_modality=1``) or ``[num_modality, rank, in_features]``
  and ``[out_features, rank]``, ``[num_modality * out_features, rank]``, or
  ``[num_modality, out_features, rank]``.
- Optional wrapper prefixes (``diffusion_model.``, ``base_model.model.``, ``transformer.``,
  ``model.``) are stripped automatically.
- Optional ``<module_prefix>.alpha`` scalar tensor, or file metadata ``"lora_alpha"`` (defaults to ``rank``).
- Optional separate ``sound_strength`` scales audio tokens (modality 1) independently from video/text (modalities 0/2).
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Sequence

import torch
import torch.nn.functional as F
from torch import Tensor


# Without these layers the DMD2 LoRAs leave no coloured stains or mosaic (v3) and lose much less light and colour (v4).
_EDGE_LAYERS = (0, 1, 38, 39)

_LORA_SUFFIX_PAIRS: tuple[tuple[str, str], ...] = (
    (".lora_A", ".lora_B"),
    (".lora_A.weight", ".lora_B.weight"),
    (".lora_A.default.weight", ".lora_B.default.weight"),
    (".lora_down.weight", ".lora_up.weight"),
)
_STRIP_PREFIXES: tuple[str, ...] = (
    "base_model.model.",
    "diffusion_model.",
    "transformer.",
    "model.",
)
_USE_RE = re.compile(r"(\w+)\s*[:=]?\s*(-?\d{1,5}(?:\.\d{1,4})?)(?![\w.])")


def parse_layers(text: str) -> set[int]:
    """``"0,1,38-39"`` -> ``{0, 1, 38, 39}``."""
    out: set[int] = set()
    for part in str(text).replace(";", ",").split(","):
        part = part.strip()
        if not part:
            continue
        try:
            lo, _, hi = part.partition("-")
            first, last = int(lo), int(hi or lo)
        except ValueError:
            raise ValueError(f"skip_layers: cannot read {part!r}. Write auto, none, or numbers such as 0,1,38,39.") from None
        if not 0 <= first <= last <= 39:
            raise ValueError(f"skip_layers: {part!r} is outside of the 40 layers (0 to 39).")
        out.update(range(first, last + 1))
    return out


def parse_sound_strength(text: object) -> float | None:
    """Parse ``sound_strength``: ``""`` / ``"same"`` / ``None`` -> ``None`` (follow ``strength``), else float."""
    if text is None:
        return None
    if isinstance(text, (int, float)) and not isinstance(text, bool):
        val = float(text)
    else:
        word = str(text).strip().lower()
        if word in ("", "same"):
            return None
        try:
            val = float(word.replace(",", "."))
        except ValueError:
            raise ValueError(
                f"sound_strength: write same, or a number from -100 to 100 such as 1 or 0.8, not {text!r}."
            ) from None
    if not math.isfinite(val) or not -100.0 <= val <= 100.0:
        raise ValueError(
            f"sound_strength: write same, or a number from -100 to 100 such as 1 or 0.8, not {text!r}."
        )
    return val


def spec_strengths(spec: dict) -> tuple[float, float]:
    """Return ``(video_and_text_strength, sound_strength)`` for a LoRA spec dict."""
    strength = float(spec.get("strength", 1.0))
    sound = parse_sound_strength(spec.get("sound_strength"))
    return strength, (strength if sound is None else sound)


def is_active_spec(spec: dict) -> bool:
    """Whether a LoRA spec has a non-zero strength on either video/text or audio."""
    v_str, s_str = spec_strengths(spec)
    return v_str != 0.0 or s_str != 0.0


def slice_sizes(sizes: Sequence[int], start: int, end: int) -> list[int]:
    """Modality counts for token slice ``[start:end]`` inside a modality-sorted sequence with ``sizes``."""
    out: list[int] = []
    pos = 0
    for sz in sizes:
        lo = max(start, pos)
        hi = min(end, pos + int(sz))
        out.append(max(0, hi - lo))
        pos += int(sz)
    return out


def _normalize_prefix(prefix: str) -> str:
    """Strip common Diffusers / PEFT / ComfyUI wrapper prefixes while keeping ``block.layers.*``."""
    changed = True
    while changed:
        changed = False
        for wrap in _STRIP_PREFIXES:
            if prefix.startswith(wrap):
                prefix = prefix[len(wrap):]
                changed = True
    return prefix


def _read_use_hint(meta: dict) -> dict[str, float]:
    """Parse optional ``"use": "strength_model 0, sound_strength 1"`` header metadata if present."""
    says = str(meta.get("use") or "")[:500]
    if not says:
        return {}
    return {name: float(val) for name, val in _USE_RE.findall(says)}


def layers_to_skip(spec: dict, width: int, height: int) -> set[int]:
    """What ``skip_layers`` means for this LoRA at this picture size."""
    text = str(spec.get("skip_layers", "") or "none").strip().lower()
    if text in ("", "none"):
        return set()
    if text != "auto":
        return parse_layers(text)
    name = Path(spec["path"]).name.lower()
    return set(_EDGE_LAYERS) if "dmd2_v3" in name or "dmd2_v4" in name else set()


def for_size(lora_specs: Sequence[dict] | None, width: int, height: int) -> list[dict]:
    """The LoRAs with ``skip_layers`` resolved to a sorted list of layer numbers."""
    return [{**s, "skip_layers": sorted(layers_to_skip(s, width, height))} for s in (lora_specs or [])]


def _layer_of(prefix: str) -> int | None:
    head, found, tail = prefix.partition("layers.")
    return int(tail.split(".", 1)[0]) if found and tail.split(".", 1)[0].isdigit() else None


def active(entries: Sequence[tuple], step: int) -> list[tuple[Tensor, Tensor, float, float]]:
    """What ``apply_lora_delta`` needs in this step (counted from 0): only LoRAs whose first and last step hold it."""
    out: list[tuple[Tensor, Tensor, float, float]] = []
    for entry in entries:
        if len(entry) == 6:
            a, b, v_scale, s_scale, first, last = entry
        else:
            a, b, v_scale, first, last = entry
            s_scale = v_scale
        if first <= step + 1 <= last:
            out.append((a, b, v_scale, s_scale))
    return out


def schedule(lora_specs: Sequence[dict] | None, steps: int) -> Tensor:
    """The times of ``steps`` steps from 1 to 0, before the shift. Steps before the first one with a LoRA are as short
    as in a video of 16 steps, because the model alone cannot take the long ones; the others share what is left."""
    firsts = [max(1, int(s.get("first_step") or 1)) for s in (lora_specs or []) if is_active_spec(s)]
    alone = min(firsts) - 1 if firsts else 0
    if not 0 < alone < steps or steps >= 16:
        return torch.linspace(1.0, 0.0, steps + 1, dtype=torch.float32)
    turn = 1.0 - alone / 16
    return torch.cat([torch.linspace(1.0, turn, alone + 1), torch.linspace(turn, 0.0, steps - alone + 1)[1:]]).float()


def load_lora_entries(lora_specs: Sequence[dict]) -> dict[str, list[tuple[Tensor, Tensor, float, float, int, int]]]:
    """Load one or more ``{"path": Path|str, "strength": float, "sound_strength": str|float}`` LoRAs onto CPU BF16.
    ``first_step`` and ``last_step``, counted from 1, limit a LoRA to some steps; a ``last_step`` of 0 is the end."""
    from .pread_safetensors import open_safetensors

    mapping: dict[str, list[tuple[Tensor, Tensor, float, float, int, int]]] = {}
    for spec in lora_specs:
        strength, sound_strength = spec_strengths(spec)
        if strength == 0.0 and sound_strength == 0.0:
            continue
        path = Path(spec["path"]).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(f"MAGI-2 LoRA file not found: {path}")

        with open_safetensors(path) as f:
            meta = f.metadata() or {}
            tensors = {name: f.get_tensor(name) for name in f.keys()}

        global_alpha: float | None = None
        if "lora_alpha" in meta:
            try:
                global_alpha = float(meta["lora_alpha"])
            except ValueError:
                global_alpha = None

        use_hint = _read_use_hint(meta)
        if (
            "strength_model" in use_hint
            and "sound_strength" in use_hint
            and use_hint["strength_model"] == 0.0
            and use_hint["sound_strength"] != 0.0
            and strength != 0.0
            and sound_strength == strength
        ):
            print(
                f"[MAGI2-W4A8] Note: LoRA {path.name} metadata recommends strength=0, "
                f"sound_strength={use_hint['sound_strength']:g} (currently strength={strength:g}, sound_strength=same).",
                flush=True,
            )

        pairs: list[tuple[str, str, str, str]] = []
        seen_norm: set[str] = set()
        for key in sorted(tensors.keys()):
            for a_sfx, b_sfx in _LORA_SUFFIX_PAIRS:
                if key.endswith(a_sfx):
                    raw_pfx = key[: -len(a_sfx)]
                    b_key = raw_pfx + b_sfx
                    if b_key in tensors:
                        norm_pfx = _normalize_prefix(raw_pfx)
                        if norm_pfx not in seen_norm:
                            seen_norm.add(norm_pfx)
                            pairs.append((norm_pfx, raw_pfx, key, b_key))
                    break

        skip = spec.get("skip_layers") or ()
        skip = parse_layers(skip) if isinstance(skip, str) and skip not in ("auto", "none") else set(skip if not isinstance(skip, str) else ())
        first, last = max(1, int(spec.get("first_step") or 1)), int(spec.get("last_step") or 0) or 10**6
        loaded = skipped = 0
        for pfx, raw_pfx, a_key, b_key in pairs:
            if skip and _layer_of(pfx) in skip:
                skipped += 1
                continue
            a = tensors[a_key].to(dtype=torch.bfloat16).contiguous()
            b = tensors[b_key].to(dtype=torch.bfloat16).contiguous()
            if a.ndim == 2:
                rank = int(a.shape[0])
            elif a.ndim == 3:
                rank = int(a.shape[1])
            else:
                raise ValueError(f"Unsupported lora_A shape {tuple(a.shape)} at {pfx} in {path}")
            if rank <= 0:
                continue

            alpha_t = tensors.get(f"{raw_pfx}.alpha")
            if alpha_t is None and raw_pfx != pfx:
                alpha_t = tensors.get(f"{pfx}.alpha")
            if alpha_t is not None:
                alpha = float(alpha_t.float().item())
            elif global_alpha is not None:
                alpha = global_alpha
            else:
                alpha = float(rank)

            ratio = alpha / float(rank)
            v_scale = strength * ratio
            s_scale = sound_strength * ratio
            mapping.setdefault(pfx, []).append((a, b, v_scale, s_scale, first, last))
            loaded += 1

        if loaded == 0 and skipped:
            print(f"[MAGI2-W4A8] LoRA {path.name}: skip_layers leaves nothing of it.", flush=True)
            continue
        if loaded == 0:
            raise ValueError(f"No valid LoRA A/B pairs found in LoRA file: {path}")
        snd_note = f", sound_strength={sound_strength:g}" if sound_strength != strength else ""
        print(f"[MAGI2-W4A8] Loaded LoRA {path.name}: {loaded} modules (strength={strength:g}{snd_note})"
              + (f", left out layers {', '.join(map(str, sorted(skip)))}" if skipped else "")
              + (f", from step {first}" if first > 1 else "") + (f", up to step {last}" if last < 10**6 else ""), flush=True)

    return mapping


def _unpack_adapter(adapter: tuple) -> tuple[Tensor, Tensor, float, float]:
    if len(adapter) == 4:
        a, b, v_scale, s_scale = adapter
        return a, b, float(v_scale), float(s_scale)
    a, b, scale = adapter
    sc = float(scale)
    return a, b, sc, sc


def apply_lora_delta(
    out: Tensor,
    x: Tensor,
    sizes: Sequence[int] | None,
    num_modality: int,
    adapters: Sequence[tuple],
) -> Tensor:
    """Add activation-space LoRA delta(s) onto ``out`` matching ``GroupedLinear`` layout.

    Accepts 3-tuples ``(A, B, scale)`` or 4-tuples ``(A, B, video_text_scale, sound_scale)``.
    Modality index 1 is audio; indices 0 (video) and 2 (text) use ``video_text_scale``.
    """
    if not adapters or x.shape[0] == 0:
        return out

    unpacked = [_unpack_adapter(ad) for ad in adapters]

    if num_modality == 1:
        has_split = sizes is not None and any(v_sc != s_sc for _, _, v_sc, s_sc in unpacked)
        if not has_split:
            res = out
            for a, b, v_scale, _ in unpacked:
                if v_scale == 0.0:
                    continue
                if a.ndim != 2 or b.ndim != 2:
                    raise ValueError(f"Expected 2D LoRA tensors for num_modality=1, got {tuple(a.shape)} / {tuple(b.shape)}")
                h = F.linear(x.to(a.dtype), a)
                delta = (F.linear(h, b) * v_scale).to(res.dtype)
                res = res + delta
            return res

        res = out.clone()
        x_splits = x.split(list(sizes))
        o_splits = res.split(list(sizes))
        for a, b, v_scale, s_scale in unpacked:
            if a.ndim != 2 or b.ndim != 2:
                raise ValueError(f"Expected 2D LoRA tensors for num_modality=1, got {tuple(a.shape)} / {tuple(b.shape)}")
            for i, (rows, out_rows) in enumerate(zip(x_splits, o_splits)):
                scale = s_scale if i == 1 else v_scale
                if rows.shape[0] == 0 or scale == 0.0:
                    continue
                h = F.linear(rows.to(a.dtype), a)
                out_rows.add_((F.linear(h, b) * scale).to(out_rows.dtype))
        return res

    if sizes is None:
        raise ValueError(f"sizes is required for num_modality={num_modality} LoRA application")

    res = out.clone()
    out_feat = res.shape[-1]
    x_splits = x.split(list(sizes))
    o_splits = res.split(list(sizes))
    for a, b, v_scale, s_scale in unpacked:
        for i, (rows, out_rows) in enumerate(zip(x_splits, o_splits)):
            scale = s_scale if i == 1 else v_scale
            if rows.shape[0] == 0 or scale == 0.0:
                continue
            if a.ndim == 3 and b.ndim == 3:
                ai, bi = a[i], b[i]
            elif a.ndim == 2 and b.ndim == 2:
                ai = a
                if b.shape[0] == out_feat:
                    # Shared 2D [out, r] LoRA applied across modalities (e.g. Mamad8 sound LoRAs)
                    bi = b
                elif b.shape[0] == num_modality * out_feat:
                    # Shared A [r, in] with stacked B [num_modality * out, r]
                    bi = b.view(num_modality, out_feat, a.shape[0])[i]
                else:
                    raise ValueError(
                        f"Unsupported 2D LoRA output dim {b.shape[0]} for num_modality={num_modality}, out_feat={out_feat}"
                    )
            else:
                raise ValueError(f"Unsupported LoRA shapes {tuple(a.shape)} / {tuple(b.shape)} for num_modality={num_modality}")
            h = F.linear(rows.to(ai.dtype), ai)
            out_rows.add_((F.linear(h, bi) * scale).to(out_rows.dtype))
    return res

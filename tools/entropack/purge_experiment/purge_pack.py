#!/usr/bin/env python3
"""Compact MAGI-2 EntroPack experts using a PURGE keep mask."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

import sys
REPO = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(REPO.parent))
import importlib
ops = importlib.import_module(f"{REPO.name}.backend.entropack_ops")


def load_mask(path: Path) -> torch.Tensor:
    value = torch.load(path, map_location="cpu", weights_only=False)
    mask = value.get("keep_mask")
    if not isinstance(mask, torch.Tensor) or mask.ndim != 3 or mask.shape[1:] != (16, 256):
        raise ValueError("PURGE keep mask must have shape [layers, 16, 256]")
    counts = mask[2:].sum(-1)
    if not torch.all(counts == counts[0, 0]):
        raise ValueError("This packer needs the same kept expert count in every head and layer")
    kept = int(counts[0, 0])
    if kept < 10 or kept % 64:
        raise ValueError("kept expert count must be at least 10 and divisible by 64")
    return mask.bool()


def _read_layer_meta(source: Path, index: dict) -> dict:
    result = {}
    for shard in sorted(set(index["weight_map"].values())):
        with safe_open(str(source / shard), framework="pt", device="cpu") as f:
            raw = (f.metadata() or {}).get("entropack_meta", "{}")
            try:
                result.update(json.loads(raw))
            except json.JSONDecodeError as exc:
                raise ValueError(f"bad entropack_meta in {shard}: {exc}") from exc
    return result


def _raw_nbytes_for_dtype(dtype: str) -> int:
    sizes = {"BOOL": 1, "U8": 1, "I8": 1, "F8_E4M3": 1, "F8_E5M2": 1,
             "U16": 2, "I16": 2, "F16": 2, "BF16": 2,
             "U32": 4, "I32": 4, "F32": 4, "U64": 8, "I64": 8, "F64": 8}
    if dtype not in sizes:
        raise ValueError(f"unsupported safetensors dtype while measuring raw size: {dtype}")
    return sizes[dtype]


def _measure_raw_bytes(output: Path, file_list: list[str]) -> int:
    import math

    raw_bytes = 0
    for shard in file_list:
        with safe_open(str(output / shard), framework="pt", device="cpu") as f:
            descriptions = json.loads((f.metadata() or {}).get("entropack_meta", "{}"))
            for description in descriptions.values():
                if isinstance(description, dict) and "orig_shape" in description:
                    raw_bytes += math.prod(description["orig_shape"]) * 2  # EntroPack tensors are BF16.
            for key in f.keys():
                if ".ep_slab_" in key:
                    continue
                tensor = f.get_slice(key)
                raw_bytes += math.prod(tensor.get_shape()) * _raw_nbytes_for_dtype(tensor.get_dtype())
    return raw_bytes


def _collect_kept(reader, mask: torch.Tensor, li: int, role: str, head: int, count: int,
                  source_chunk: int = 64) -> tuple[torch.Tensor, int, int]:
    name = f"block.layers.{li}.mlp.moe_mlp.W_{'gate_up' if role == 'gu' else 'down'}"
    kept_ids = mask[li, head].nonzero().flatten().tolist()
    pieces = []
    rows = cols = 0
    source_slabs_per_head = 256 // source_chunk
    for src_slab in range(source_slabs_per_head):
        key = f"{name}.ep_slab_{head * source_slabs_per_head + src_slab:03d}"
        weights = reader.decode_slab_gpu(key, role=role)
        rows, cols = (4096, 512) if role == "gu" else (2048, 512)
        weights = weights.reshape(source_chunk, rows, cols)
        local = [expert - src_slab * source_chunk for expert in kept_ids
                 if src_slab * source_chunk <= expert < (src_slab + 1) * source_chunk]
        if local:
            pieces.append(weights.index_select(0, torch.tensor(local, device=weights.device)))
        del weights
    selected = torch.cat(pieces, dim=0).contiguous()
    if selected.shape[0] != count:
        raise ValueError(f"layer {li} head {head}: expected {count} kept experts, got {selected.shape[0]}")
    return selected, rows, cols


def _pack_tensor(ep, source_tensor: torch.Tensor, bpp: float, rounds: int = 0) -> tuple[torch.Tensor, dict, torch.Tensor]:
    tensor = source_tensor.to(device="cuda", dtype=torch.bfloat16).reshape(source_tensor.shape[0] * source_tensor.shape[1], source_tensor.shape[2]).contiguous()
    config = ep.EntroPackLossyConfig(target_bpp=float(bpp), row_rdo_iterations=rounds)
    packed = ep.compress(tensor, config)
    blob = packed.state_dict()["entropack_quant_state"].cpu().contiguous()
    decoded = ep.decompress(packed, config)
    err = float((decoded.float() - tensor.float()).square().sum() / tensor.float().square().sum().clamp_min(1e-12))
    about = {"shape": list(tensor.shape), "dtype": "bfloat16", "actual_bpp": round(float(packed.actual_bpp), 5),
             "target_bpp": float(bpp), "bytes": int(blob.numel()), "relative_mse_vs_decoded_source": err}
    return blob, about, decoded


def smoke(source: Path, mask: torch.Tensor, bpps: list[float], layer: int) -> None:
    import entropack as ep

    kept = int(mask[layer, 0].sum())
    index = json.loads((source / "model.safetensors.index.json").read_text(encoding="utf-8"))
    layer_meta = _read_layer_meta(source, index)
    reader = ops.EntroPackSlabReader(source, device="cuda", direct_io=False, pin_memory=False)
    results = []
    try:
        for role in ("gu", "dn"):
            suffix = "W_gate_up" if role == "gu" else "W_down"
            logical = f"block.layers.{layer}.mlp.moe_mlp.{suffix}"
            source_chunk = int(layer_meta.get(logical, {}).get("chunk_experts", 64))
            selected, rows, cols = _collect_kept(reader, mask, layer, role, 0, kept, source_chunk)
            original = selected[:64]
            for bpp in bpps:
                blob, about, decoded = _pack_tensor(ep, original, bpp)
                results.append({"layer": layer, "head": 0, "role": role, **about})
                del blob, decoded
            del selected
    finally:
        reader.close()
    print(json.dumps(results, indent=2), flush=True)


def pack(source: Path, output: Path, mask: torch.Tensor, output_bpp: float, report_path: Path) -> None:
    import entropack as ep

    index = json.loads((source / "model.safetensors.index.json").read_text(encoding="utf-8"))
    source_meta = index.get("metadata", {})
    kept = int(mask[2, 0].sum())
    layers = sorted({int(m.group(1)) for key in index["weight_map"]
                     if (m := re.match(r"block\.layers\.(\d+)\.mlp\.moe_mlp\.W_gate_up\.ep_slab_", key))})
    layer_meta = _read_layer_meta(source, index)
    reader = ops.EntroPackSlabReader(source, device="cuda", direct_io=False, pin_memory=False)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise FileExistsError(f"output directory is not empty: {output}")

    weight_map: dict[str, str] = {}
    file_list: list[str] = []
    error_rows: list[dict] = []
    source_shards = sorted(set(index["weight_map"].values()))
    try:
        for source_shard in source_shards:
            tensors, out_meta = {}, {}
            with safe_open(str(source / source_shard), framework="pt", device="cpu") as f:
                raw_meta = json.loads((f.metadata() or {}).get("entropack_meta", "{}"))
                for key in f.keys():
                    logical = key.split(".ep_slab_", 1)[0]
                    if logical.endswith((".moe_mlp.W_gate_up", ".moe_mlp.W_down")):
                        continue
                    tensor = f.get_tensor(key).contiguous()
                    match = re.match(r"block\.layers\.(\d+)\.mlp\.moe_mlp\.router\.(weight|expert_bias)$", key)
                    if match:
                        li = int(match.group(1))
                        if li in layers:
                            if match.group(2) == "weight":
                                view = tensor.view(16, 256, -1)
                                tensor = torch.stack([view[h, mask[li, h]] for h in range(16)]).reshape(-1, view.shape[-1])
                            else:
                                view = tensor.view(16, 256)
                                tensor = torch.stack([view[h, mask[li, h]] for h in range(16)]).reshape(-1)
                    tensors[key] = tensor
                    weight_map[key] = ""
                    if logical in raw_meta:
                        out_meta[logical] = raw_meta[logical]
            if tensors:
                ordinal = len(file_list) + 1
                name = f"model-{ordinal:05d}.safetensors"
                save_file(tensors, str(output / name), metadata={"entropack_meta": json.dumps(out_meta)} if out_meta else None)
                file_list.append(name)
                for key in tensors:
                    weight_map[key] = name
                print(f"copied {source_shard} -> {name} ({(output / name).stat().st_size / 1e9:.2f} GB)", flush=True)
            del tensors

        for li in layers:
            tensors, descriptions = {}, {}
            for role, suffix, dim_row, dim_col in (("gu", "W_gate_up", 4096, 512), ("dn", "W_down", 2048, 512)):
                logical = f"block.layers.{li}.mlp.moe_mlp.{suffix}"
                source_chunk = int(layer_meta.get(logical, {}).get("chunk_experts", 64))
                if source_chunk <= 0 or 256 % source_chunk:
                    raise ValueError(f"unsupported source chunk size {source_chunk} for {logical}")
                chunks = []
                per_head = kept // 64
                for head in range(16):
                    selected, rows, cols = _collect_kept(reader, mask, li, role, head, kept, source_chunk)
                    if (rows, cols) != (dim_row, dim_col):
                        raise ValueError(f"unexpected decoded shape for {logical}: {(rows, cols)}")
                    for local in range(per_head):
                        src = selected[local * 64:(local + 1) * 64]
                        blob, info, decoded = _pack_tensor(ep, src, output_bpp)
                        index_slab = head * per_head + local
                        key = f"{logical}.ep_slab_{index_slab:03d}"
                        tensors[key] = blob
                        weight_map[key] = ""
                        chunks.append({**info, "experts": [index_slab * 64, (index_slab + 1) * 64],
                                       "orig_shape": [64, rows, cols]})
                        error_rows.append({"layer": li, "head": head, "role": role, "slab": local,
                                           "relative_mse_vs_decoded_source": info["relative_mse_vs_decoded_source"],
                                           "actual_bpp": info["actual_bpp"]})
                        del blob, decoded
                    del selected
                descriptions[logical] = {"kind": "moe_entropack", "orig_shape": [16 * kept, dim_row, dim_col],
                                         "chunk_experts": 64, "permuted": False, "chunks": chunks}
            ordinal = len(file_list) + 1
            name = f"model-{ordinal:05d}.safetensors"
            save_file(tensors, str(output / name), metadata={"entropack_meta": json.dumps(descriptions)})
            file_list.append(name)
            for key in tensors:
                weight_map[key] = name
            print(f"packed layer {li} -> {name}", flush=True)
            del tensors

    finally:
        reader.close()

    about = dict(source_meta)
    packed_total = sum((output / name).stat().st_size for name in file_list)
    raw_total = _measure_raw_bytes(output, file_list)
    about.update(target_bpp=float(output_bpp), num_experts=kept, chunk_experts=64,
                 per_expert_permuted=False, num_shards=len(file_list),
                 total_raw_bytes=raw_total, avg_bpp=round(packed_total * 16.0 / raw_total, 5),
                 total_comp_bytes=packed_total, total_size=packed_total,
                 purge_method="PURGE Stage 1 quadratic initialization", purge_source=source.name)
    (output / "model.safetensors.index.json").write_text(json.dumps({"metadata": about, "weight_map": weight_map}, indent=2), encoding="utf-8")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps({"output": str(output), "metadata": about, "reencode": error_rows}, indent=2), encoding="utf-8")
    print(f"complete: {output} ({sum((output / n).stat().st_size for n in file_list) / 1e9:.2f} GB)", flush=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--source", required=True, type=Path)
    ap.add_argument("--mask", required=True, type=Path)
    ap.add_argument("--output", type=Path)
    ap.add_argument("--report", type=Path)
    ap.add_argument("--output-bpp", type=float, default=3.4)
    ap.add_argument("--smoke-layer", type=int, default=-1)
    ap.add_argument("--bpp-grid", default="3.4,4.0,5.0")
    args = ap.parse_args()
    mask = load_mask(args.mask)
    if args.smoke_layer >= 0:
        smoke(args.source, mask, [float(x) for x in args.bpp_grid.split(",")], args.smoke_layer)
        return 0
    if not args.output or not args.report:
        ap.error("--output and --report are required unless --smoke-layer is used")
    pack(args.source, args.output, mask, args.output_bpp, args.report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

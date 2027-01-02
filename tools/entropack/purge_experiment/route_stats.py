#!/usr/bin/env python3
"""Collect actual routed-expert counts during MAGI-2 generation, with no route changes."""

from __future__ import annotations

import argparse
import faulthandler
import importlib
import json
import signal
import sys
import time
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parents[3]
PROMPTS = [
    'A street musician plays a lively violin tune in a busy plaza. People clap, traffic passes, and a busker says, "Thank you!"',
    'A small boat crosses a quiet lake at sunrise. Water laps against the hull while a person speaks calmly about the weather.',
    'A red car drives along a mountain road in the rain. Engine noise, tire spray, and distant thunder.',
]


class RouteStatsRecorder:
    """Count actual top-k assignments per layer, head, and video/audio/text modality."""

    label, order = "route statistics", None

    def __init__(self) -> None:
        self.sums: dict[int, torch.Tensor] = {}

    def summary(self) -> str:
        return "counting routed experts"

    def works_in(self, step: int) -> bool:
        return True

    def watch(self, reader, sizes: list[int]) -> None:
        self.ends = torch.tensor([sizes[0], sizes[0] + sizes[1]], device=reader.device)

    def begin_layer(self, li: int, device, num_experts: int, d_expert: int) -> None:
        self.li = li
        self.counts = torch.zeros((16, num_experts, 3), dtype=torch.int64, device=device)

    def hidden(self, hid, head, first, counts, tokens, weights, w_down, **_) -> None:
        if not tokens.numel():
            return
        per_expert = torch.tensor(counts, device=tokens.device, dtype=torch.long)
        expert = torch.repeat_interleave(torch.arange(first, first + len(counts), device=tokens.device), per_expert)
        modality = torch.bucketize(tokens, self.ends, right=True)
        index = expert * 3 + modality
        self.counts[head] += torch.bincount(index, minlength=self.counts.shape[1] * 3).reshape(self.counts.shape[1], 3)

    def finish(self, out, head: int) -> None:
        pass

    def end_layer(self) -> None:
        current = self.counts.cpu()
        self.sums[self.li] = self.sums.get(self.li, torch.zeros_like(current)) + current
        del self.counts

    def save(self, path: Path, info: dict) -> None:
        data = {"format": "magi2_route_stats_v1", "info": info, "layers": {}}
        for li, counts in sorted(self.sums.items()):
            layer = {}
            for kind, name in enumerate(("video", "audio", "text")):
                values = counts[:, :, kind].numpy()
                total = int(values.sum())
                flat = values.reshape(-1)
                nonzero = flat[flat > 0]
                p = nonzero / max(total, 1)
                layer[name] = {
                    "total_routes": total,
                    "active_head_experts": int((values > 0).sum()),
                    "possible_head_experts": int(values.shape[0] * values.shape[1]),
                    "active_expert_fraction": float((values > 0).sum() / max(values.shape[0] * values.shape[1], 1)),
                    "route_entropy_bits": float(-(p * __import__("numpy").log2(p)).sum()) if p.size else 0.0,
                    "top_1pct_route_share": float(sum(sorted(flat.tolist(), reverse=True)[:max(1, flat.size // 100)]) / max(total, 1)),
                    "per_head_expert_counts": values.tolist(),
                }
            data["layers"][str(li)] = layer
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data, indent=2), encoding="utf-8")


class PurgeCaptureRecorder(RouteStatsRecorder):
    """Capture top-K+2 routes and expert outputs for PURGE's layer reconstruction."""

    def __init__(self) -> None:
        super().__init__()
        self.records: list[dict] = []
        self._pending: dict | None = None

    def works_in(self, step: int) -> bool:
        self.current_step = int(step)
        return True

    def capture_routes(self, li: int, ids: torch.Tensor, scores: torch.Tensor, sizes: list[int]) -> None:
        picks = []
        start = 0
        for size in sizes:
            end = start + int(size)
            n = min(4, int(size))
            if n:
                picks.append(torch.linspace(start, end - 1, n, device=ids.device).round().long())
            start = end
        selected = torch.cat(picks).unique(sorted=True)
        self._selected = selected
        self._pending = {
            "layer": int(li), "step": int(self.current_step), "sizes": [int(x) for x in sizes],
            "tokens": selected.cpu().to(torch.int16),
            "route_ids": ids.index_select(1, selected).cpu().to(torch.int16),
            "route_scores": scores.index_select(1, selected).cpu().to(torch.float16),
            "output_rows": [],
        }

    def begin_layer(self, li: int, device, num_experts: int, d_expert: int) -> None:
        super().begin_layer(li, device, num_experts, d_expert)
        if self._pending is None or self._pending["layer"] != li:
            raise RuntimeError(f"PURGE route capture missing before layer {li}")

    def output(self, values: torch.Tensor, head: int, first: int, counts: list[int], tokens: torch.Tensor) -> None:
        if self._pending is None or not tokens.numel():
            return
        mask = torch.isin(tokens, self._selected)
        if not bool(mask.any()):
            return
        per_expert = torch.tensor(counts, device=tokens.device, dtype=torch.long)
        experts = torch.repeat_interleave(torch.arange(first, first + len(counts), device=tokens.device), per_expert)
        self._pending["output_rows"].append({
            "head": int(head), "tokens": tokens[mask].cpu().to(torch.int16),
            "experts": experts[mask].cpu().to(torch.int16),
            "values": values[mask].detach().to(torch.float16).cpu(),
        })

    def end_layer(self) -> None:
        super().end_layer()
        if self._pending is not None:
            self.records.append(self._pending)
            self._pending = None

    def save(self, path: Path, info: dict) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"format": "magi2_purge_capture_v1", "info": info, "records": self.records}, path)


def main() -> int:
    faulthandler.enable()
    faulthandler.register(signal.SIGUSR1, all_threads=True)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--text-encoder", required=True)
    ap.add_argument("--prompts", default="")
    ap.add_argument("--width", type=int, default=320)
    ap.add_argument("--height", type=int, default=320)
    ap.add_argument("--seconds", type=float, default=5.0)
    ap.add_argument("--fps", type=float, default=12.5)
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--seed", type=int, default=420)
    ap.add_argument("--capture", action="store_true", help="Record top-10 expert outputs for PURGE reconstruction.")
    args = ap.parse_args()
    prompts = ([x.strip() for x in Path(args.prompts).read_text(encoding="utf-8-sig").splitlines() if x.strip()]
               if args.prompts else PROMPTS[:1])
    sys.path.insert(0, str(REPO.parent))
    if (REPO.parents[1] / "folder_paths.py").is_file():
        sys.path.insert(0, str(REPO.parents[1]))
        sys.argv = sys.argv[:1]
        importlib.import_module("folder_paths")
    importlib.import_module(REPO.name)
    paths, pipeline = (importlib.import_module(f"{REPO.name}.backend.{name}") for name in ("paths", "pipeline"))
    code = paths.find_magi2_code_dir()
    recorder = PurgeCaptureRecorder() if args.capture else RouteStatsRecorder()
    started = time.time()
    for n, prompt in enumerate(prompts, 1):
        cond = pipeline.encode_text(Path(args.text_encoder), prompt, code)
        pipeline.sample_latents(
            {"model_path": Path(args.model), "code_dir": code, "swap": pipeline.SwapConfig(), "experts_profile": recorder},
            cond, args.width, args.height, args.seconds, args.fps, args.steps, 8, args.seed + n,
        )
        recorder.save(Path(args.output), {"model": Path(args.model).name, "prompts": prompts[:n], "width": args.width,
                       "height": args.height, "seconds": args.seconds, "fps": args.fps,
                       "steps": args.steps, "seed": args.seed, "elapsed_seconds": time.time() - started})
        print(f"[{n}/{len(prompts)}] saved {args.output}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

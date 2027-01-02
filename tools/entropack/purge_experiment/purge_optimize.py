#!/usr/bin/env python3
"""PURGE Stage-1 quadratic initialization from top-K+2 MAGI-2 route captures."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch


def pairwise_q(ids: np.ndarray, scores: np.ndarray, outputs: np.ndarray, weights: np.ndarray):
    """Vectorized exact single/pair deletion losses for a head's calibration rows."""
    n, rank_count = ids.shape
    k = rank_count - 2
    rank = np.arange(rank_count)
    single_idx = np.asarray([[r for r in rank if r != deleted][:k] for deleted in rank], dtype=np.int64)
    pairs = [(i, j) for i in range(rank_count) for j in range(i + 1, rank_count)]
    pair_idx = np.asarray([[r for r in rank if r != i and r != j][:k] for i, j in pairs], dtype=np.int64)
    f = outputs.astype(np.float32, copy=False)
    gate = scores.astype(np.float32, copy=False)
    base_w = gate[:, :k] / np.maximum(gate[:, :k].sum(axis=1, keepdims=True), 1e-12)
    base = (f[:, :k] * base_w[:, :, None]).sum(axis=1)
    one_gate = gate[:, single_idx]
    one_gate = one_gate / np.maximum(one_gate.sum(axis=2, keepdims=True), 1e-12)
    one_y = (f[:, single_idx, :] * one_gate[:, :, :, None]).sum(axis=2)
    one = ((one_y - base[:, None, :]) ** 2).sum(axis=2) * weights[:, None]
    both_gate = gate[:, pair_idx]
    both_gate = both_gate / np.maximum(both_gate.sum(axis=2, keepdims=True), 1e-12)
    both_y = (f[:, pair_idx, :] * both_gate[:, :, :, None]).sum(axis=2)
    both = ((both_y - base[:, None, :]) ** 2).sum(axis=2) * weights[:, None]
    q = np.zeros((256, 256), dtype=np.float64)
    for r in range(rank_count):
        np.add.at(q, (ids[:, r], ids[:, r]), one[:, r])
    for pi, (i, j) in enumerate(pairs):
        val = 0.5 * (both[:, pi] - one[:, i] - one[:, j])
        np.add.at(q, (ids[:, i], ids[:, j]), val)
        np.add.at(q, (ids[:, j], ids[:, i]), val)
    signal = float((((base * base).sum(axis=1)) * weights).sum())
    return q, signal


def optimize(capture: dict, prune_fraction: float) -> tuple[torch.Tensor, dict]:
    import osqp
    from scipy import sparse

    if capture.get("format") != "magi2_purge_capture_v1":
        raise ValueError("capture is not a MAGI-2 PURGE capture")
    experts, heads, k = 256, 16, 8
    deleted = int(round(experts * prune_fraction))
    kept = experts - deleted
    if not (0 < deleted < experts - k - 2):
        raise ValueError("prune fraction must leave at least top_k+2 experts")
    layers = sorted({int(r["layer"]) for r in capture["records"]})
    masks = torch.ones((max(layers) + 1, heads, experts), dtype=torch.bool)
    report = {"format": "magi2_purge_stage1_v1", "prune_fraction": prune_fraction, "experts_kept_per_head": kept,
              "experts_pruned_per_head": deleted, "modality_weights": {"video": 1 / 3, "audio": 1 / 3, "text": 1 / 3},
              "layers": {}}

    for li in layers:
        records = sorted((r for r in capture["records"] if int(r["layer"]) == li), key=lambda r: int(r["step"]))
        by_head: list[list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]]] = [[] for _ in range(heads)]
        for rec in records:
            ids = rec["route_ids"].long()  # [heads, samples, K+2]
            scores = rec["route_scores"].float()
            tokens = rec["tokens"].long()
            sizes = rec["sizes"]
            ends = (int(sizes[0]), int(sizes[0] + sizes[1]))
            modality = torch.bucketize(tokens, torch.tensor(ends), right=True)
            counts = torch.bincount(modality, minlength=3).clamp_min(1)
            per_record_weight = torch.tensor([1 / (3 * int(counts[m])) for m in modality], dtype=torch.float64)
            n, rank = ids.shape[1], ids.shape[2]
            out_dim = int(rec["output_rows"][0]["values"].shape[-1])
            outputs = torch.full((heads, n, rank, out_dim), float("nan"), dtype=torch.float16)
            tok_to_pos = {int(t): i for i, t in enumerate(tokens.tolist())}
            for block in rec["output_rows"]:
                h = int(block["head"])
                bt = block["tokens"].long().tolist()
                be = block["experts"].long().tolist()
                vals = block["values"]
                for row, (token, expert) in enumerate(zip(bt, be)):
                    pos = tok_to_pos.get(token)
                    if pos is None:
                        continue
                    ranks = (ids[h, pos] == expert).nonzero().flatten()
                    if ranks.numel():
                        outputs[h, pos, int(ranks[0])] = vals[row]
            if torch.isnan(outputs).any():
                missing = int(torch.isnan(outputs[..., 0]).sum())
                raise ValueError(f"layer {li}: capture lacks {missing} expert outputs")
            for h in range(heads):
                by_head[h].append((ids[h], scores[h], outputs[h], per_record_weight))

        layer_info = {"heads": {}}
        for h in range(heads):
            ids = torch.cat([item[0] for item in by_head[h]], dim=0).numpy().astype(np.int64)
            scores = torch.cat([item[1] for item in by_head[h]], dim=0).numpy().astype(np.float32)
            outputs = torch.cat([item[2] for item in by_head[h]], dim=0).numpy().astype(np.float32)
            weights = torch.cat([item[3] for item in by_head[h]], dim=0).numpy().astype(np.float64) / max(len(records), 1)
            q, signal = pairwise_q(ids, scores, outputs, weights)
            sample_count = int(ids.shape[0])
            q /= max(signal, 1e-30)
            q = (q + q.T) * 0.5
            eig_min = float(np.linalg.eigvalsh(q).min())
            shift = max(0.0, -eig_min + 1e-8)
            pmat = sparse.csc_matrix(2.0 * (q + np.eye(experts) * shift))
            amat = sparse.vstack((sparse.csc_matrix(np.ones((1, experts))), sparse.eye(experts, format="csc")), format="csc")
            lo = np.concatenate(([deleted], np.zeros(experts)))
            hi = np.concatenate(([deleted], np.ones(experts)))
            solver = osqp.OSQP()
            solver.setup(P=pmat, q=np.zeros(experts), A=amat, l=lo, u=hi, verbose=False,
                         eps_abs=1e-5, eps_rel=1e-5, max_iter=10000, polishing=True)
            solved = solver.solve()
            if solved.x is None:
                raise RuntimeError(f"OSQP failed for layer {li}, head {h}: {solved.info.status}")
            selected = np.argsort(solved.x)[-deleted:]
            masks[li, h, torch.from_numpy(selected)] = False
            deleted_top = np.isin(ids, selected)
            survivor_count = (~deleted_top).sum(axis=1)
            valid = survivor_count >= k
            order = np.argsort(deleted_top, axis=1, kind="stable")[:, :k]
            rows = np.arange(ids.shape[0])[:, None]
            pick_gate = scores[rows, order]
            pick_gate = pick_gate / np.maximum(pick_gate.sum(axis=1, keepdims=True), 1e-12)
            selected_y = (outputs[rows, order] * pick_gate[:, :, None]).sum(axis=1)
            base_gate = scores[:, :k] / np.maximum(scores[:, :k].sum(axis=1, keepdims=True), 1e-12)
            base_y = (outputs[:, :k] * base_gate[:, :, None]).sum(axis=1)
            token_errors = ((selected_y - base_y) ** 2).sum(axis=1)
            token_signal = (base_y ** 2).sum(axis=1)
            exact_error = float((token_errors[valid] * weights[valid]).sum())
            exact_signal = float((token_signal[valid] * weights[valid]).sum())
            covered_weight = float(weights[valid].sum())
            total_weight = float(weights.sum())
            layer_info["heads"][str(h)] = {"tokens": sample_count, "qp_status": solved.info.status,
                "minimum_eigenvalue_before_shift": eig_min, "spectral_shift": shift,
                "surrogate_loss_fraction": float(solved.info.obj_val), "signal_energy": signal,
                "top10_exact_coverage": covered_weight / max(total_weight, 1e-30),
                "top10_exact_reconstruction_error_fraction": exact_error / max(exact_signal, 1e-30)}
        report["layers"][str(li)] = layer_info

    return masks, report


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--capture", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--report", required=True)
    ap.add_argument("--prune-fraction", type=float, default=0.25)
    args = ap.parse_args()
    capture = torch.load(args.capture, map_location="cpu", weights_only=False)
    masks, report = optimize(capture, args.prune_fraction)
    out = Path(args.output)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"format": "magi2_purge_mask_v1", "keep_mask": masks}, out)
    Path(args.report).write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"saved {out} and {args.report}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

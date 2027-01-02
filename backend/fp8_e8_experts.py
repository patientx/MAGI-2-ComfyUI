"""SM120 Blackwell FP8-E8 fused MoE expert path for EntroPack E8+rANS slabs.

In EntroPack E8 checkpoints, each weight is ``w = s_row * q_E8``, where the raw
lattice coordinates ``q_E8`` are small half-integers (typically ``|q_E8| <= 4.5``
on ``W_gate_up`` and ``<= 15`` on ``W_down``). Every half-integer up to ``+-8.0``
and integer up to ``+-16.0`` is bit-exact in ``float8_e4m3fn``.

This module:
  1. Decodes raw ``q_E8`` directly into ``float8_e4m3fn`` using EntroPack's
     existing ``kStoreF8E4M3`` CUDA unpacker with unit scales (no CuPy, no
     Hadamard weight rotation, half the temporary slab memory of BF16).
  2. Builds expert tile tables on GPU with zero per-slab CPU syncs.
  3. Fuses token gather + dynamic per-token FP8 quantization.
  4. Ultra-fuses ``W_gate_up`` FP8 grouped GEMM + ``SwiGLU7`` + static-scale
     FP8 quantization (using the exact ``[-42, +56] * 8 -> [-336, +448]`` bound,
     eliminating the ``[M, 4096]`` intermediate tensor and separate SwiGLU).
  5. Fuses ``W_down`` FP8 grouped GEMM + ``router_weight * s_row`` + direct
     FP32 ``tl.atomic_add`` scatter (eliminating ``slab_out`` and ``index_add_``).
  6. Overlaps slab ``k+1`` decode on a secondary CUDA stream with slab ``k``
     Tensor Core compute, using ``record_stream`` for caching-allocator safety.

Safety for non-SM120 users:
  ``usable(device)`` returns ``False`` on CPU, AMD ROCm, missing Triton/FP8,
  missing EntroPack lattice CUDA decoder, and any GPU below compute capability
  12.0 (Blackwell) unless ``MAGI2_FP8_E8_ALLOW_SM89=1`` is explicitly set on
  compute capability >= 8.9 (Ada/Hopper).
"""

from __future__ import annotations

import os
from types import SimpleNamespace
from typing import Any

import torch
from torch import Tensor

from . import card_memory, rocm_guard

try:
    import triton
    import triton.language as tl
except Exception:
    triton = None
    tl = None


def usable(device: torch.device) -> bool:
    """Return True iff the SM120 FP8-E8 MoE path is safe to use on ``device``."""
    if os.environ.get("MAGI2_FP8_E8_MOE", "").strip().lower() in ("0", "false", "off", "no"):
        return False
    if rocm_guard.on_rocm() or triton is None or tl is None or not hasattr(tl, "float8e4nv"):
        return False
    if device.type != "cuda" or not torch.cuda.is_available():
        return False
    try:
        major, minor = torch.cuda.get_device_capability(device)
    except Exception:
        return False
    allow_sm89 = os.environ.get("MAGI2_FP8_E8_ALLOW_SM89", "").strip().lower() in ("1", "true", "on", "yes")
    min_cc = (8, 9) if allow_sm89 else (12, 0)
    if (major, minor) < min_cc:
        return False
    try:
        from entropack.schemes.lattice_rans import cuda as _lr_cuda  # noqa: F401
        from entropack.schemes.lattice_rans.format import LatticeBuffers  # noqa: F401
    except Exception:
        return False
    return True


if triton is not None:

    @triton.jit
    def _gpu_tile_prefix_kernel(
        Counts,
        TokStart,
        TileStart,
        NumTilesOut,
        E: tl.constexpr,
        E_PAD: tl.constexpr,
        BM: tl.constexpr,
    ):
        idx = tl.arange(0, E_PAD)
        mask = idx < E
        c = tl.load(Counts + idx, mask=mask, other=0)
        nt = (c + BM - 1) // BM
        tok_end = tl.cumsum(c, axis=0)
        tile_end = tl.cumsum(nt, axis=0)
        tl.store(TokStart + idx, tok_end - c, mask=mask)
        tl.store(TileStart + idx, tile_end - nt, mask=mask)
        if tl.program_id(0) == 0:
            tl.store(NumTilesOut, tl.sum(nt, axis=0))

    @triton.jit
    def _gpu_tile_fill_kernel(
        Counts,
        TokStart,
        TileStart,
        Tiles,
        BM: tl.constexpr,
        BLOCK_T: tl.constexpr,
    ):
        e = tl.program_id(0)
        c = tl.load(Counts + e)
        nt = (c + BM - 1) // BM
        t0 = tl.load(TokStart + e)
        s0 = tl.load(TileStart + e)
        end = t0 + c
        for base in range(0, nt, BLOCK_T):
            k = base + tl.arange(0, BLOCK_T)
            m = k < nt
            out_idx = s0 + k
            tl.store(Tiles + out_idx * 3 + 0, t0 + k * BM, mask=m)
            tl.store(Tiles + out_idx * 3 + 1, end, mask=m)
            tl.store(Tiles + out_idx * 3 + 2, e, mask=m)

    @triton.jit
    def _fused_gather_fp8_quant_kernel(
        X_in,
        TokIdx,
        X_fp8,
        S_act,
        M,
        K: tl.constexpr,
    ):
        m = tl.program_id(0)
        if m >= M:
            return
        src_row = tl.load(TokIdx + m).to(tl.int64)
        cols = tl.arange(0, K)
        x = tl.load(X_in + src_row * K + cols).to(tl.float32)
        amax = tl.max(tl.abs(x), axis=0)
        scale = tl.maximum(amax / 448.0, 1e-12)
        q = tl.clamp(x * (1.0 / scale), -448.0, 448.0).to(tl.float8e4nv)
        tl.store(X_fp8 + m.to(tl.int64) * K + cols, q)
        tl.store(S_act + m, scale)

    @triton.jit
    def _fp8_grouped_gemm_gu_fused_swiglu7_kernel(
        X_fp8,
        S_act,
        W_fp8,
        S_row,
        Hid_fp8,
        Tiles,
        NumTiles,
        D: tl.constexpr,
        K: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
        GROUP_M: tl.constexpr,
        STATIC_SCALE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        num_m = tl.load(NumTiles)
        num_n = D // BN
        if pid >= num_m * num_n:
            return
        num_pid_in_group = GROUP_M * num_n
        group_id = pid // num_pid_in_group
        first_m = group_id * GROUP_M
        group_size_m = tl.minimum(num_m - first_m, GROUP_M)
        in_group = pid % num_pid_in_group
        tile_m = first_m + (in_group % group_size_m)
        tile_n = in_group // group_size_m

        start = tl.load(Tiles + tile_m * 3 + 0)
        end = tl.load(Tiles + tile_m * 3 + 1)
        expert = tl.load(Tiles + tile_m * 3 + 2)

        row = start + tl.arange(0, BM)
        col = tile_n * BN + tl.arange(0, BN)
        row_mask = row < end
        kk = tl.arange(0, BK)

        w_gate_base = W_fp8 + expert.to(tl.int64) * (2 * D * K)
        w_up_base = w_gate_base + D * K
        acc_g = tl.zeros((BM, BN), tl.float32)
        acc_u = tl.zeros((BM, BN), tl.float32)
        for t in range(0, K // BK):
            offs_k = t * BK + kk
            a = tl.load(X_fp8 + row[:, None].to(tl.int64) * K + offs_k[None, :], mask=row_mask[:, None], other=0.0)
            bg = tl.load(w_gate_base + col[:, None].to(tl.int64) * K + offs_k[None, :])
            bu = tl.load(w_up_base + col[:, None].to(tl.int64) * K + offs_k[None, :])
            acc_g = tl.dot(a, tl.trans(bg), acc_g)
            acc_u = tl.dot(a, tl.trans(bu), acc_u)

        s_a = tl.load(S_act + row, mask=row_mask, other=0.0)
        sr_base = S_row + expert.to(tl.int64) * (2 * D)
        sr_g = tl.load(sr_base + col)
        sr_u = tl.load(sr_base + D + col)

        gate = tl.minimum(acc_g * (s_a[:, None] * sr_g[None, :]), 7.0)
        up = tl.clamp(acc_u * (s_a[:, None] * sr_u[None, :]), -7.0, 7.0)
        v = gate * tl.sigmoid(1.702 * gate) * (up + 1.0)
        q = tl.clamp(v * STATIC_SCALE, -448.0, 448.0).to(tl.float8e4nv)
        tl.store(Hid_fp8 + row[:, None].to(tl.int64) * D + col[None, :], q, mask=row_mask[:, None])

    @triton.jit
    def _fp8_grouped_gemm_dn_scatter_kernel(
        Hid_fp8,
        RouterWt,
        TokIdx,
        W_fp8,
        S_row,
        Out,
        Tiles,
        NumTiles,
        N: tl.constexpr,
        K: tl.constexpr,
        BM: tl.constexpr,
        BN: tl.constexpr,
        BK: tl.constexpr,
        GROUP_M: tl.constexpr,
        INV_STATIC_SCALE: tl.constexpr,
    ):
        pid = tl.program_id(0)
        num_m = tl.load(NumTiles)
        num_n = N // BN
        if pid >= num_m * num_n:
            return
        num_pid_in_group = GROUP_M * num_n
        group_id = pid // num_pid_in_group
        first_m = group_id * GROUP_M
        group_size_m = tl.minimum(num_m - first_m, GROUP_M)
        in_group = pid % num_pid_in_group
        tile_m = first_m + (in_group % group_size_m)
        tile_n = in_group // group_size_m

        start = tl.load(Tiles + tile_m * 3 + 0)
        end = tl.load(Tiles + tile_m * 3 + 1)
        expert = tl.load(Tiles + tile_m * 3 + 2)

        row = start + tl.arange(0, BM)
        col = tile_n * BN + tl.arange(0, BN)
        row_mask = row < end
        kk = tl.arange(0, BK)

        w_base = W_fp8 + expert.to(tl.int64) * (N * K)
        acc = tl.zeros((BM, BN), tl.float32)
        for t in range(0, K // BK):
            offs_k = t * BK + kk
            a = tl.load(Hid_fp8 + row[:, None].to(tl.int64) * K + offs_k[None, :], mask=row_mask[:, None], other=0.0)
            b = tl.load(w_base + col[:, None].to(tl.int64) * K + offs_k[None, :])
            acc = tl.dot(a, tl.trans(b), acc)

        row_scale = tl.load(RouterWt + row, mask=row_mask, other=0.0) * INV_STATIC_SCALE
        s_r = tl.load(S_row + expert.to(tl.int64) * N + col)
        out = acc * (row_scale[:, None] * s_r[None, :])
        tok = tl.load(TokIdx + row, mask=row_mask, other=0).to(tl.int64)
        tl.atomic_add(Out + tok[:, None] * N + col[None, :], out, mask=row_mask[:, None])


class FP8E8ExpertRunner:
    """Per-reader state (streams, LatticeBuffers cache, reusable GPU scratch) for SM120 FP8-E8 MoE."""

    def __init__(self, device: torch.device, overlap_decode: bool = True) -> None:
        from entropack.schemes.lattice_rans import cuda as lr_cuda
        from entropack.schemes.lattice_rans.format import LatticeBuffers

        self.device = device
        self._lr_cuda = lr_cuda
        self._LatticeBuffers = LatticeBuffers
        self._ones_cache: dict[tuple[tuple[int, ...], torch.dtype], Tensor] = {}
        self._lb_cache: dict[str, tuple[int, Any, Tensor, tuple[int, int]]] = {}
        # Slabs that only pass through: their small tables stay on the card with the decoder's plan, so that the next
        # step does not have to read them back and wait. Only the plan and the tables, a few kB for each slab.
        self._plans: dict[str, tuple[Tensor, Tensor, Tensor]] = {}
        self._plan_bytes = 0
        self._overlap_decode = bool(overlap_decode)
        self._decode_stream = torch.cuda.Stream(device=device) if self._overlap_decode else None
        self._dec_done = [torch.cuda.Event(enable_timing=False), torch.cuda.Event(enable_timing=False)]
        self._run_done = [torch.cuda.Event(enable_timing=False), torch.cuda.Event(enable_timing=False)]
        self._scratch: dict[str, Any] = {
            "tok_start": torch.empty(64, dtype=torch.int32, device=device),
            "tile_start": torch.empty(64, dtype=torch.int32, device=device),
            "num_tiles": torch.empty(1, dtype=torch.int32, device=device),
            "tiles": torch.empty((4096, 3), dtype=torch.int32, device=device),
            "x_fp8": None,
            "s_act": None,
            "hid_fp8": None,
            "head_accum": None,
        }

    def clear_cache(self) -> None:
        self._lb_cache.clear()
        self._ones_cache.clear()
        self._plans.clear()
        self._plan_bytes = 0
        for k in ("x_fp8", "s_act", "hid_fp8", "head_accum"):
            self._scratch[k] = None

    def _ensure_scratch(self, m_rows: int, cs: int, D: int, d_expert: int, bm: int) -> int:
        sc = self._scratch
        max_tiles = (m_rows // bm) + cs + 8
        if sc["tiles"].shape[0] < max_tiles:
            sc["tiles"] = torch.empty((max_tiles, 3), dtype=torch.int32, device=self.device)
        if sc["tok_start"].shape[0] < cs:
            sc["tok_start"] = torch.empty(cs, dtype=torch.int32, device=self.device)
            sc["tile_start"] = torch.empty(cs, dtype=torch.int32, device=self.device)
        if sc["x_fp8"] is None or sc["x_fp8"].shape[0] < m_rows or sc["x_fp8"].shape[1] != D or sc["hid_fp8"].shape[1] != d_expert:
            alloc_m = max(m_rows, 65536)
            sc["x_fp8"] = torch.empty((alloc_m, D), dtype=torch.float8_e4m3fn, device=self.device)
            sc["s_act"] = torch.empty((alloc_m,), dtype=torch.float32, device=self.device)
            sc["hid_fp8"] = torch.empty((alloc_m, d_expert), dtype=torch.float8_e4m3fn, device=self.device)
        return max_tiles

    def decode_slab_fp8(self, reader, key: str, blob_gpu: Tensor) -> tuple[Tensor, Tensor]:
        """Decode an EntroPack E8 slab straight into unscaled float8_e4m3fn + fp32 row scales."""
        ptr = int(blob_gpu.data_ptr())
        hit = self._lb_cache.get(key)
        if hit is not None and hit[0] == ptr:
            _, lb, s_row, shape = hit
            keep = False
        else:
            parsed = reader._ep_meta_cache.get(key)
            if parsed is not None and reader._ct_views_fn is not None:
                meta, offset, shape, _dt = parsed
                b = reader._ct_views_fn(blob_gpu, meta, offset)
            else:
                ct = reader._ep.CompressedTensor.from_state_dict({"entropack_quant_state": blob_gpu})
                b = ct.buffers
                shape = tuple(ct.shape)
            s_row = b["scales"]
            s_key = (tuple(s_row.shape), s_row.dtype)
            ones = self._ones_cache.get(s_key)
            if ones is None:
                ones = torch.ones_like(s_row)
                self._ones_cache[s_key] = ones
            in_vram = key in reader._vram_cache and int(reader._vram_cache[key].data_ptr()) == ptr
            keep = not in_vram and key not in self._plans
            if in_vram:
                tables = (b["stream_meta"], b["freq_tables"], b["layout"])
            else:
                tables = self._plans.get(key) or tuple(b[k].clone() for k in ("stream_meta", "freq_tables", "layout"))
            lb = self._LatticeBuffers(
                payload=b["payload"],
                offsets=b["offsets"],
                states=b["states"],
                stream_meta=tables[0],
                freq_tables=tables[1],
                scales=ones,
                layout=tables[2],
            )
            if in_vram:
                self._lb_cache[key] = (ptr, lb, s_row, shape)
            else:
                # The scales are a view of the slot this slab arrived in. The next slab for that slot is copied over it
                # while the card may still calculate with these scales, so they need their own place.
                s_row = s_row.clone()
        q_fp8 = self._lr_cuda.decode(
            lb, shape=shape, dtype=torch.float8_e4m3fn, threads_per_block=None, l2_prefetch=True
        )
        if keep:
            from .entropack_ops import _plan_bytes

            size = _plan_bytes(SimpleNamespace(buffers={"layout": tables[2]})) + sum(t.nbytes for t in tables)
            if self._plan_bytes + size <= reader._decode_budget:
                self._plans[key] = tables
                self._plan_bytes += size
        return q_fp8, s_row

    def run_chunk(
        self,
        xh: Tensor,
        out_h: Tensor,
        c_toks: Tensor,
        c_wts: Tensor,
        c_counts_gpu: Tensor,
        w_gu_fp8: Tensor,
        s_gu: Tensor,
        w_dn_fp8: Tensor,
        s_dn: Tensor,
        e_len: int,
        D: int,
        d_expert: int,
    ) -> None:
        """Execute fused FP8-E8 gate_up+SwiGLU7 -> down+atomic_add for one slab or expert slice."""
        m_rows = int(c_toks.numel())
        if m_rows == 0:
            return
        bm = 64
        max_tiles = self._ensure_scratch(m_rows, e_len, D, d_expert, bm)
        sc = self._scratch
        e_pad = triton.next_power_of_2(max(1, e_len))
        _gpu_tile_prefix_kernel[(1,)](
            c_counts_gpu, sc["tok_start"], sc["tile_start"], sc["num_tiles"],
            E=e_len, E_PAD=e_pad, BM=bm, num_warps=1,
        )
        _gpu_tile_fill_kernel[(e_len,)](
            c_counts_gpu, sc["tok_start"], sc["tile_start"], sc["tiles"],
            BM=bm, BLOCK_T=64, num_warps=2,
        )
        x_fp8 = sc["x_fp8"][:m_rows]
        s_act = sc["s_act"][:m_rows]
        hid_fp8 = sc["hid_fp8"][:m_rows]

        _fused_gather_fp8_quant_kernel[(m_rows,)](xh, c_toks, x_fp8, s_act, m_rows, K=D, num_warps=4)
        _fp8_grouped_gemm_gu_fused_swiglu7_kernel[(max_tiles * (d_expert // 64),)](
            x_fp8, s_act, w_gu_fp8, s_gu, hid_fp8,
            sc["tiles"], sc["num_tiles"],
            D=d_expert, K=D, BM=bm, BN=64, BK=128, GROUP_M=8, STATIC_SCALE=8.0,
            num_warps=4, num_stages=3,
        )
        _fp8_grouped_gemm_dn_scatter_kernel[(max_tiles * (D // 128),)](
            hid_fp8, c_wts, c_toks, w_dn_fp8, s_dn, out_h,
            sc["tiles"], sc["num_tiles"],
            N=D, K=d_expert, BM=bm, BN=128, BK=128, GROUP_M=8, INV_STATIC_SCALE=0.125,
            num_warps=8, num_stages=3,
        )

    def run_layer(
        self,
        reader,
        li: int,
        x_heads: list[Tensor],
        probs: Tensor,
        ids: Tensor,
        active_heads: list[int],
        head_start: int,
        num_experts: int,
        top_k: int,
        d_expert: int = 2048,
        out_buf: Tensor | None = None,
    ) -> Tensor:
        """Execute all active routed MoE experts for layer ``li`` in native SM120 FP8-E8."""
        S = x_heads[0].shape[0]
        lH = probs.shape[0]
        D = x_heads[0].shape[1]
        in_place_out = out_buf is not None
        out = out_buf if in_place_out else torch.zeros(S, lH, D, dtype=torch.float32, device=self.device)
        gu_prefix = f"block.layers.{li}.mlp.moe_mlp.W_gate_up"
        dn_prefix = f"block.layers.{li}.mlp.moe_mlp.W_down"
        cs = reader.chunk_experts
        slabs_per_head = num_experts // cs

        flat_ids = ids.flatten(1)
        sorted_ids, order = flat_ids.sort(dim=1, stable=True)
        edges = torch.arange(num_experts + 1, device=ids.device, dtype=ids.dtype)
        boundaries = torch.searchsorted(sorted_ids, edges.repeat(lH, 1))
        counts_gpu_all = boundaries.diff(dim=1).to(torch.int32)
        counts_by_head = counts_gpu_all.tolist()
        tokens = order // top_k
        weights = probs.flatten(1).gather(1, order).float()
        del sorted_ids, order

        active_jobs: list[tuple[str, str, int, Tensor, Tensor, list[int], Tensor]] = []
        for pos, h in enumerate(active_heads):
            global_h = head_start + h
            sorted_toks, sorted_wts = tokens[h], weights[h]
            counts = counts_by_head[h]
            cur_tok = 0
            for local_s in range(slabs_per_head):
                e0 = local_s * cs
                slab_counts = counts[e0 : e0 + cs]
                slab_tok_total = sum(slab_counts)
                if slab_tok_total == 0:
                    continue
                global_slab_idx = global_h * slabs_per_head + local_s
                gu_key = f"{gu_prefix}.ep_slab_{global_slab_idx:03d}"
                dn_key = f"{dn_prefix}.ep_slab_{global_slab_idx:03d}"
                active_jobs.append((
                    gu_key, dn_key, pos,
                    sorted_toks[cur_tok : cur_tok + slab_tok_total],
                    sorted_wts[cur_tok : cur_tok + slab_tok_total],
                    slab_counts,
                    counts_gpu_all[h, e0 : e0 + cs].contiguous(),
                ))
                cur_tok += slab_tok_total

        if not active_jobs:
            if in_place_out:
                out.zero_()
            return out

        compute_stream = torch.cuda.current_stream(self.device)
        use_ov = self._decode_stream is not None and len(active_jobs) >= 2
        decoded: dict[int, tuple[Tensor, Tensor, Tensor, Tensor]] = {}

        def _stage_and_decode(ji: int, stream: torch.cuda.Stream) -> None:
            gk, dk = active_jobs[ji][0], active_jobs[ji][1]
            slot = ji & 1
            # Copy on the reader's own stream, so that a slab arrives while the one before it is being decoded. The slot is
            # free as soon as the slab that was in it is decoded.
            copier = reader._copy_stream or stream
            if copier is not stream:
                copier.wait_event(self._dec_done[slot])
            g_v, g_blob = reader._stage_slab_h2d(gk, ("gu", slot), stream=copier)
            d_v, d_blob = reader._stage_slab_h2d(dk, ("dn", slot), stream=copier)
            if copier is not stream:
                stream.wait_event(copier.record_event())
            with torch.cuda.stream(stream):
                if not g_v and reader.vram_cache_bytes > 0:
                    g_blob = reader._maybe_cache_vram_slab(gk, g_blob)
                if not d_v and reader.vram_cache_bytes > 0:
                    d_blob = reader._maybe_cache_vram_slab(dk, d_blob)
                if any(k not in self._lb_cache and k not in self._plans for k in (gk, dk)):
                    stream.synchronize()
                w_gu_fp8, s_gu = self.decode_slab_fp8(reader, gk, g_blob)
                w_dn_fp8, s_dn = self.decode_slab_fp8(reader, dk, d_blob)
                w_gu_fp8 = w_gu_fp8.reshape(cs, 2 * d_expert, D)
                s_gu = s_gu.reshape(cs, 2 * d_expert)
                w_dn_fp8 = w_dn_fp8.reshape(cs, D, d_expert)
                s_dn = s_dn.reshape(cs, D)
                self._dec_done[slot].record(stream)
            decoded[ji] = (w_gu_fp8, s_gu, w_dn_fp8, s_dn)

        if use_ov:
            assert self._decode_stream is not None
            _stage_and_decode(0, self._decode_stream)

        out_h = self._scratch.get("head_accum")
        if out_h is None or out_h.shape != (S, D):
            out_h = torch.zeros((S, D), dtype=torch.float32, device=self.device)
            self._scratch["head_accum"] = out_h

        written_heads: set[int] = set()
        _max_slab_toks = 131072
        cur_pos = -1
        xh: Tensor | None = None

        for ji, (gu_key, dn_key, pos, slab_toks, slab_wts, slab_counts, slab_counts_gpu) in enumerate(active_jobs):
            try:
                if not reader._queue_ahead(dn_key):
                    ahead_keys: list[str] = []
                    for j2 in range(ji + 1, min(len(active_jobs), ji + 1 + max(1, reader.prefetch_ahead // 2))):
                        ahead_keys.append(active_jobs[j2][0])
                        ahead_keys.append(active_jobs[j2][1])
                    if ahead_keys:
                        reader.prefetch_slabs(ahead_keys)

                if use_ov:
                    slot = ji & 1
                    compute_stream.wait_event(self._dec_done[slot])
                    w_gu_fp8, s_gu, w_dn_fp8, s_dn = decoded.pop(ji)
                    w_gu_fp8.record_stream(compute_stream)
                    s_gu.record_stream(compute_stream)
                    w_dn_fp8.record_stream(compute_stream)
                    s_dn.record_stream(compute_stream)
                    if ji + 1 < len(active_jobs):
                        assert self._decode_stream is not None
                        if ji > 0:
                            # PyTorch reuses the memory of a slab (100 MB) only after the card is done with it. Without
                            # this wait we ask for new memory for every slab, far ahead of the card, until it is full.
                            self._run_done[1 - slot].synchronize()
                        if ji % 8 == 0 and card_memory.over_limit(self.device, 0.5):
                            # Only what is in use now stays. Everything before this slab is finished first.
                            torch.cuda.synchronize(self.device)
                            torch.cuda.empty_cache()
                        _stage_and_decode(ji + 1, self._decode_stream)
                else:
                    g_v, g_blob = reader._stage_slab_h2d(gu_key, "gu")
                    d_v, d_blob = reader._stage_slab_h2d(dn_key, "dn")
                    if not g_v and reader.vram_cache_bytes > 0:
                        g_blob = reader._maybe_cache_vram_slab(gu_key, g_blob)
                    if not d_v and reader.vram_cache_bytes > 0:
                        d_blob = reader._maybe_cache_vram_slab(dn_key, d_blob)
                    w_gu_fp8, s_gu = self.decode_slab_fp8(reader, gu_key, g_blob)
                    w_dn_fp8, s_dn = self.decode_slab_fp8(reader, dn_key, d_blob)
                    w_gu_fp8 = w_gu_fp8.reshape(cs, 2 * d_expert, D)
                    s_gu = s_gu.reshape(cs, 2 * d_expert)
                    w_dn_fp8 = w_dn_fp8.reshape(cs, D, d_expert)
                    s_dn = s_dn.reshape(cs, D)

                h = active_heads[pos]
                if pos != cur_pos:
                    cur_pos = pos
                    xh = x_heads[pos].contiguous()
                    out_h.zero_()
                assert xh is not None

                slab_tok_total = int(slab_toks.numel())
                if slab_tok_total <= _max_slab_toks:
                    self.run_chunk(
                        xh, out_h, slab_toks, slab_wts, slab_counts_gpu,
                        w_gu_fp8, s_gu, w_dn_fp8, s_dn, cs, D, d_expert,
                    )
                else:
                    e_off = 0
                    tok_off = 0
                    while e_off < cs:
                        e_end = e_off
                        c_tot = 0
                        while e_end < cs and (e_end == e_off or c_tot + slab_counts[e_end] <= _max_slab_toks):
                            c_tot += slab_counts[e_end]
                            e_end += 1
                        if c_tot > 0:
                            self.run_chunk(
                                xh, out_h,
                                slab_toks[tok_off : tok_off + c_tot],
                                slab_wts[tok_off : tok_off + c_tot],
                                slab_counts_gpu[e_off:e_end].contiguous(),
                                w_gu_fp8[e_off:e_end], s_gu[e_off:e_end],
                                w_dn_fp8[e_off:e_end], s_dn[e_off:e_end],
                                e_end - e_off, D, d_expert,
                            )
                            tok_off += c_tot
                        e_off = e_end

                if ji + 1 == len(active_jobs) or active_jobs[ji + 1][2] != pos:
                    out[:, h].copy_(out_h.to(out.dtype) if in_place_out else out_h)
                    written_heads.add(h)

                del w_gu_fp8, s_gu, w_dn_fp8, s_dn
                if use_ov:
                    self._run_done[ji & 1].record(compute_stream)
            except BaseException:
                if use_ov and self._decode_stream is not None:
                    try:
                        self._decode_stream.synchronize()
                    except Exception:
                        pass
                raise

        if in_place_out:
            for h in range(lH):
                if h not in written_heads:
                    out[:, h].zero_()
        return out

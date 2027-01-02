"""Tests for SM120 FP8-E8 fused MoE experts.

Verifies that non-SM120 GPUs (Turing/Ampere/Ada default/ROCm/CPU) are strictly
guarded and never break, and verifies SM120 CUDA numerical parity when run on
Blackwell hardware.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend import fp8_e8_experts, rocm_guard
from backend.pipeline import SwapConfig


def _load_pkg():
    sys.path.insert(0, str(ROOT.parent))
    name = "magi2_fp8_e8_test_pkg"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(
        name, ROOT / "__init__.py", submodule_search_locations=[str(ROOT)]
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_nodes_and_swap_config_expose_fp8_sm120_without_changing_default():
    mod = _load_pkg()
    opt = mod.NODE_CLASS_MAPPINGS["MAGI2LoadModel"].INPUT_TYPES()["optional"]
    choices, cfg = opt["entropack_compute"]
    assert "FP8 (SM120 E8)" in choices
    assert cfg["default"] == "BF16 (Exact)"
    assert SwapConfig().entropack_compute == "BF16 (Exact)"
    assert SwapConfig(entropack_compute="FP8 (SM120 E8)").entropack_compute == "FP8 (SM120 E8)"


def test_non_sm120_and_cpu_and_rocm_are_strictly_guarded(monkeypatch):
    # CPU is never eligible
    assert fp8_e8_experts.usable(torch.device("cpu")) is False

    # AMD ROCm is never eligible
    monkeypatch.setattr(rocm_guard, "on_rocm", lambda: True)
    assert fp8_e8_experts.usable(torch.device("cuda", 0)) is False
    monkeypatch.setattr(rocm_guard, "on_rocm", lambda: False)

    # Pre-Blackwell NVIDIA cards (Turing 7.5, Ampere 8.0/8.6, Ada 8.9, Hopper 9.0) are off by default
    monkeypatch.delenv("MAGI2_FP8_E8_ALLOW_SM89", raising=False)
    monkeypatch.delenv("MAGI2_FP8_E8_MOE", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    for cc in ((7, 5), (8, 0), (8, 6), (8, 9), (9, 0)):
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d, c=cc: c)
        assert fp8_e8_experts.usable(torch.device("cuda", 0)) is False

    # Explicit kill switch disables even on sm_120
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _d: (12, 0))
    monkeypatch.setenv("MAGI2_FP8_E8_MOE", "0")
    assert fp8_e8_experts.usable(torch.device("cuda", 0)) is False


def test_exact_mode_falls_back_cleanly_without_kitchen(monkeypatch):
    from backend import attention

    monkeypatch.setattr(attention, "find_spec", lambda name: None)
    assert attention.exact_mode() == "Flash H8"

    monkeypatch.setattr(attention, "find_spec", lambda name: object() if name == "sageattention" else None)
    assert attention.exact_mode() == "SageAttention"


@pytest.mark.skipif(
    not (torch.cuda.is_available() and fp8_e8_experts.usable(torch.device("cuda", 0))),
    reason="Requires NVIDIA SM120 Blackwell GPU with Triton and EntroPack",
)
def test_fp8_e8_chunk_kernel_parity_on_sm120():
    from backend import w4a8_ops

    dev = torch.device("cuda", 0)
    torch.manual_seed(123)
    E, S, M, D, d_expert = 8, 512, 1024, 512, 2048
    xh = torch.randn(S, D, device=dev, dtype=torch.bfloat16) * 0.5
    # Synthetic E8-like half-integer weights in [-4.5, +4.5] + fp32 row scales
    q_gu = (torch.randint(-9, 10, (E, 2 * d_expert, D), device=dev, dtype=torch.float32) * 0.5)
    q_dn = (torch.randint(-9, 10, (E, D, d_expert), device=dev, dtype=torch.float32) * 0.5)
    s_gu = torch.rand(E, 2 * d_expert, device=dev, dtype=torch.float32) * 0.02 + 0.005
    s_dn = torch.rand(E, D, device=dev, dtype=torch.float32) * 0.02 + 0.005

    w_gu_bf16 = (q_gu * s_gu[:, :, None]).to(torch.bfloat16)
    w_dn_bf16 = (q_dn * s_dn[:, :, None]).to(torch.bfloat16)
    w_gu_fp8 = q_gu.to(torch.float8_e4m3fn)
    w_dn_fp8 = q_dn.to(torch.float8_e4m3fn)

    counts = [M // E] * E
    toks = torch.randint(0, S, (M,), device=dev, dtype=torch.int64)
    wts = torch.rand(M, device=dev, dtype=torch.float32) * 0.5 + 0.1

    # BF16 reference
    tab, bm = w4a8_ops._build_tile_table(counts, dev)
    gu_ref = w4a8_ops._grouped_mm_triton(xh.index_select(0, toks), w_gu_bf16, tab, bm)
    hid_ref = w4a8_ops._swiglu7_fast(gu_ref).to(torch.bfloat16)
    dn_ref = w4a8_ops._grouped_mm_triton(hid_ref, w_dn_bf16, tab, bm)
    out_ref = torch.zeros(S, D, device=dev, dtype=torch.float32)
    out_ref.index_add_(0, toks, dn_ref.float() * wts[:, None])

    # SM120 FP8-E8 fused runner
    runner = fp8_e8_experts.FP8E8ExpertRunner(dev, overlap_decode=False)
    out_fp8 = torch.zeros(S, D, device=dev, dtype=torch.float32)
    runner.run_chunk(
        xh, out_fp8, toks, wts, torch.tensor(counts, dtype=torch.int32, device=dev),
        w_gu_fp8, s_gu, w_dn_fp8, s_dn, E, D, d_expert,
    )
    cos = torch.nn.functional.cosine_similarity(out_fp8.flatten(), out_ref.flatten(), dim=0).item()
    rel = ((out_fp8 - out_ref).norm() / out_ref.norm()).item()
    assert cos > 0.999, f"Expected cos > 0.999, got {cos}"
    assert rel < 0.05, f"Expected rel < 0.05, got {rel}"


@pytest.mark.skipif(
    not (torch.cuda.is_available() and importlib.util.find_spec("comfy_kitchen") is not None),
    reason="Requires CUDA and comfy_kitchen",
)
def test_single_call_kitchen_gqa_parity():
    import comfy_kitchen as ck
    from backend.attention import grouped

    if not callable(getattr(ck, "int8_attention_is_available", None)) or not ck.int8_attention_is_available():
        pytest.skip("comfy_kitchen int8_attention unavailable")
    dev = torch.device("cuda", 0)
    torch.manual_seed(7)
    n = 1025
    q, k, v = [torch.randn(n + 7, h, 128, device=dev, dtype=torch.bfloat16) * 0.5 for h in (16, 2, 2)]
    sinks = torch.zeros(16, device=dev, dtype=torch.float32)
    ref = grouped(q, k, v, sinks, n, "Flash H8").float()
    got = grouped(q, k, v, sinks, n, "Kitchen Attention")
    assert not got[n:].any()
    cos = torch.nn.functional.cosine_similarity(got[:n].float().flatten(), ref[:n].flatten(), dim=0).item()
    rel = ((got[:n].float() - ref[:n]).norm() / ref[:n].norm()).item()
    assert cos > 0.9995, f"Expected cos > 0.9995, got {cos}"
    assert rel < 0.03, f"Expected rel < 0.03, got {rel}"


def test_scales_of_a_passing_slab_survive_the_next_one():
    """A slab that does not stay in VRAM sits in a slot which the next slab overwrites: its scales need their own place."""
    from types import SimpleNamespace

    slot = torch.zeros(64, dtype=torch.float32)
    decoded = []

    def views(blob, _meta, _offset):
        return {
            "payload": blob[:8], "offsets": blob[8:16], "states": blob[16:24], "stream_meta": blob[24:32],
            "freq_tables": blob[32:40], "scales": blob[40:44], "layout": blob[48:56],
        }

    def decode(buffers, **_kw):
        decoded.append(buffers)
        return torch.zeros(4, 8)

    runner = object.__new__(fp8_e8_experts.FP8E8ExpertRunner)
    runner._ones_cache, runner._lb_cache, runner._plans, runner._plan_bytes = {}, {}, {}, 0
    runner._LatticeBuffers, runner._lr_cuda = SimpleNamespace, SimpleNamespace(decode=decode)
    reader = SimpleNamespace(
        _ep_meta_cache={k: ({}, 0, (4, 8), torch.bfloat16) for k in "ab"}, _ct_views_fn=views, _vram_cache={}, _decode_budget=1 << 20,
    )
    slot.fill_(1.0)
    _, first = runner.decode_slab_fp8(reader, "a", slot)
    slot.fill_(2.0)
    _, second = runner.decode_slab_fp8(reader, "b", slot)
    assert first.tolist() == [1.0] * 4 and second.tolist() == [2.0] * 4
    slot.fill_(1.0)
    runner.decode_slab_fp8(reader, "a", slot)
    assert decoded[2].layout is decoded[0].layout  # the plan of the decoder hangs on it
    assert decoded[2].payload.data_ptr() == slot.data_ptr() and not runner._lb_cache


def test_auto_uses_fp8_only_for_a_layer_that_is_completely_in_vram():
    from types import SimpleNamespace

    from backend.entropack_ops import EntroPackSlabReader

    keys = [f"block.layers.5.mlp.moe_mlp.{w}.ep_slab_{k:03d}" for w in ("W_gate_up", "W_down") for k in range(8, 24)]
    reader = SimpleNamespace(chunk_experts=32, _vram_cache=dict.fromkeys(keys))
    check = EntroPackSlabReader._all_in_vram
    assert check(reader, 5, [1, 2], 256)
    assert not check(reader, 5, [0, 1], 256) and not check(reader, 6, [1], 256)
    del reader._vram_cache[keys[-1]]
    assert check(reader, 5, [1], 256) and not check(reader, 5, [1, 2], 256)

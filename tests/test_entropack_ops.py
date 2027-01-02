"""Lightweight CPU tests for EntroPack discovery & lazy-import safety."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from backend.entropack_ops import is_entropack_dir
from backend.paths import _is_lora_name, _is_magi_name


def test_is_entropack_dir(tmp_path: Path) -> None:
    assert not is_entropack_dir(tmp_path)
    idx = tmp_path / "model.safetensors.index.json"
    idx.write_text(json.dumps({"metadata": {"format": "qtip_tcq_2bit"}, "weight_map": {}}))
    assert not is_entropack_dir(tmp_path)
    idx.write_text(json.dumps({"metadata": {"format": "magi2_entropack_v1"}, "weight_map": {}}))
    assert is_entropack_dir(tmp_path)


def test_paths_recognize_entropack() -> None:
    assert _is_magi_name("entropack_2.3b_sharded")
    assert _is_magi_name("entropack_3.4b_sharded")
    assert not _is_lora_name("entropack_2.3b.safetensors")
    assert _is_lora_name("magi2_dmd2_v3.safetensors")
    assert not _is_lora_name("magi2_refiner_distill_1step_lora.safetensors")


def test_pread_matches_safetensors_and_prefetch(tmp_path: Path) -> None:
    import types
    import torch
    from safetensors import safe_open
    from safetensors.torch import save_file
    import backend.entropack_ops as eo

    t1 = torch.arange(0, 4096, dtype=torch.uint8)
    t2 = torch.randn(32, 64, dtype=torch.bfloat16)
    shard = tmp_path / "model-00001-of-00001.safetensors"
    save_file({"k1": t1, "k2": t2}, str(shard), metadata={"entropack_meta": json.dumps({"ok": True})})
    idx = tmp_path / "model.safetensors.index.json"
    idx.write_text(
        json.dumps(
            {
                "metadata": {"format": "magi2_entropack_v1", "target_bpp": 2.3, "non_moe_bpp": 6.0},
                "weight_map": {"k1": shard.name, "k2": shard.name},
            }
        )
    )

    orig_imp = eo._import_entropack
    eo._import_entropack = lambda: types.SimpleNamespace(EntroPackLossyConfig=lambda **kw: kw)
    try:
        r = eo.EntroPackSlabReader(tmp_path, device="cpu", ram_cache_bytes=16 * 1024, pin_memory=False, io_threads=4)
        r.prefetch_slabs(["k1", "k2"])
        got1 = r._read_slab_cpu("k1")
        got2 = r._read_slab_cpu("k2")
        with safe_open(str(shard), framework="pt", device="cpu") as f:
            assert torch.equal(got1, f.get_tensor("k1"))
            assert torch.equal(got2, f.get_tensor("k2"))
        r.close()
    finally:
        eo._import_entropack = orig_imp


def test_hardware_profile_and_compressed_vram_cache(tmp_path: Path) -> None:
    import types
    import torch
    from safetensors.torch import save_file
    import backend.entropack_ops as eo

    prof = eo.detect_hardware_profile("cpu")
    assert prof.recommended_io_threads >= 4
    assert prof.cpu_threads >= 1

    t1 = torch.arange(0, 2048, dtype=torch.uint8)
    shard = tmp_path / "model-00001-of-00001.safetensors"
    save_file({"k1": t1}, str(shard), metadata={"entropack_meta": json.dumps({})})
    idx = tmp_path / "model.safetensors.index.json"
    idx.write_text(
        json.dumps(
            {
                "metadata": {"format": "magi2_entropack_v1", "target_bpp": 2.3, "non_moe_bpp": 6.0},
                "weight_map": {"k1": shard.name},
            }
        )
    )
    orig_imp = eo._import_entropack
    eo._import_entropack = lambda: types.SimpleNamespace(
        EntroPackLossyConfig=lambda **kw: kw,
        CompressedTensor=types.SimpleNamespace(from_state_dict=lambda sd: sd["entropack_quant_state"]),
        decompress=lambda ct, cfg: ct.float(),
    )
    try:
        r = eo.EntroPackSlabReader(tmp_path, device="cpu", ram_cache_bytes=0, vram_cache_bytes=4096, pin_memory=False)
        out1 = r.decode_slab_gpu("k1", role="gu")
        out2 = r.decode_slab_gpu("k1", role="gu")
        assert torch.equal(out1, out2)
        st = r.stats()
        assert st["ssd_reads"] == 1
        assert st["vram_hits"] == 1
        r.clear_vram_cache()
        assert r.stats()["vram_used_bytes"] == 0
        r.close()
    finally:
        eo._import_entropack = orig_imp


def test_telemetry_simulations_and_svg(tmp_path: Path) -> None:
    from backend.entropack_telemetry import EntroPackTelemetry

    tel = EntroPackTelemetry(
        enabled=True,
        target_bpp=3.4,
        total_steps=8,
        moe_total_bytes=200 * 1024**3,
    )
    tel.begin_step(1)
    tel.add(ssd_ms=40000, ssd_bytes=150 * 10**9)
    tel.end_step(52000)
    svg = tmp_path / "sim.svg"
    rep = tel.format_report(save_svg_path=svg)
    assert "Current (live)" in rep
    names = [p.name for p in tel.simulate()]
    assert names[0] == "Current (live)" and set(names[1:]) == {"With Per-Expert 3b", "With Per-Expert 2.2b", "With all experts in RAM"}
    assert tel.simulate()[-1].step_s == 12.0  # what is left without the waiting
    assert svg.is_file() and "<polyline" in svg.read_text(encoding="utf-8")


def test_the_panel_tells_the_card_from_the_disk() -> None:
    from backend.entropack_telemetry import EntroPackTelemetry

    seen: list[dict] = []
    tel = EntroPackTelemetry(enabled=True, target_bpp=3.4, moe_total_bytes=200 * 1024**3, attention="Default", tokens=115_000, sim_cb=seen.append)
    tel.begin_step(2)
    tel.add(ssd_ms=1000, ssd_bytes=150 * 10**9)
    tel.end_step(100_000)
    assert seen[-1]["ssd_mb_s"] == 1500.0 and len(seen[-1]["sims"]) == 1 and "Spark" in seen[-1]["tip"]
    tel.begin_step(3)
    tel.add(ssd_ms=60_000, ssd_bytes=150 * 10**9)
    tel.end_step(100_000)
    names = [sim["name"] for sim in seen[-1]["sims"]]
    assert "60%" in seen[-1]["tip"] and "10 GB more RAM" in seen[-1]["tip"]
    assert len(names) == 4 and names[-1] == "With all experts in RAM" and all("Per-Expert" in name for name in names[1:3]), names


def test_live_metrics_payload_includes_hardware_and_model_summary() -> None:
    from backend.entropack_telemetry import EntroPackTelemetry

    seen: list[dict] = []
    tel = EntroPackTelemetry(
        enabled=True,
        target_bpp=3.4,
        model_name="entropack_perexpert_3.4b_sharded",
        model_size_bytes=216_500_000_000,
        ram_total_bytes=96 * 1024**3,
        ram_available_bytes=73 * 1024**3,
        vram_total_bytes=32 * 1024**3,
        vram_cache_bytes=0,
        ram_cache_bytes=54 * 1024**3,
        compute_mode="INT8 (Fast)",
        attention="Mamad Attention",
        sampler_name="unipc2_bh2_logsnr",
        speed_mode="Exact",
        lora_summary="magi2_dmd2 (0.8)",
        tokens=173_659,
        sim_cb=seen.append,
    )
    tel.begin_step(1)
    tel.end_step(132_200)
    p = seen[-1]
    assert p["model_name"] == "entropack_perexpert_3.4b_sharded"
    assert p["model_size_gb"] == 216.5
    assert p["ram_total_gb"] == 96.0
    assert p["vram_total_gb"] == 32.0
    assert p["ram_cache_gb"] == 54.0
    assert p["compute_mode"] == "INT8 (Fast)"
    assert p["lora_summary"] == "magi2_dmd2 (0.8)"
    assert p["tokens"] == 173_659


def test_step_stats_with_a_reader_that_reports_other_things() -> None:
    from types import SimpleNamespace

    from backend.entropack_ops import EntroPackMagi2Wrapper

    wrapper = EntroPackMagi2Wrapper.__new__(EntroPackMagi2Wrapper)
    wrapper.reader = SimpleNamespace(stats=lambda: {"ram_hits": 7, "ssd_reads": 9, "picks": {"2.3b": 4}})
    wrapper._stats_before = {"ram_hits": 5, "ssd_reads": 2, "picks": {"2.3b": 1}}
    assert wrapper._step_stats() == {"disk_bytes": 0, "ram_hits": 2, "ssd_reads": 7}


def test_time_left_follows_the_recent_steps() -> None:
    from backend.times import remaining

    assert remaining([], 0.5, 0.02, 8) is None
    assert remaining([], 60.0, 0.25, 8) == 180.0 + 7 * 240.0
    assert remaining([237.0], 1.0, 0.02, 8) == 236.0 + 6 * 237.0  # only the slow one is known yet
    assert remaining([237.0], 44.0, 0.5, 8) == 44.0 + 6 * 88.0
    assert remaining([237.0, 88.0, 73.0], 0.0, 0.0, 8) == 5 * 88.0
    assert remaining([1.0] * 8, 0.0, 0.0, 8) == 0.0


def test_single_file_entropack_reader(tmp_path: Path) -> None:
    import types
    import torch
    from safetensors.torch import save_file
    import backend.entropack_ops as eo

    t1 = torch.arange(0, 1024, dtype=torch.uint8)
    sf = tmp_path / "magi2_entropack_2.3b.safetensors"
    save_file(
        {"k1": t1},
        str(sf),
        metadata={
            "entropack_format": "magi2_entropack_v1",
            "target_bpp": "2.3",
            "non_moe_bpp": "6.0",
            "chunk_experts": "64",
            "entropack_meta": json.dumps({}),
        },
    )
    assert eo.is_entropack_dir(sf)
    orig_imp = eo._import_entropack
    eo._import_entropack = lambda: types.SimpleNamespace(EntroPackLossyConfig=lambda **kw: kw)
    try:
        r = eo.EntroPackSlabReader(sf, device="cpu", ram_cache_bytes=0, pin_memory=False)
        assert r.is_single_file
        assert torch.equal(r._read_slab_cpu("k1"), t1)
        r.close()
    finally:
        eo._import_entropack = orig_imp


def test_hardware_aware_router_bias(tmp_path: Path) -> None:
    import types
    import torch
    from safetensors.torch import save_file
    import backend.entropack_ops as eo

    t1 = torch.zeros(128, dtype=torch.uint8)
    sf = tmp_path / "model-00001-of-00001.safetensors"
    hot_key = "block.layers.10.mlp.moe_mlp.W_gate_up.ep_slab_001"
    save_file({hot_key: t1}, str(sf), metadata={"entropack_meta": json.dumps({})})
    idx = tmp_path / "model.safetensors.index.json"
    idx.write_text(
        json.dumps(
            {
                "metadata": {"format": "magi2_entropack_v1", "chunk_experts": 64, "target_bpp": 2.3},
                "weight_map": {hot_key: sf.name},
            }
        )
    )
    orig_imp = eo._import_entropack
    eo._import_entropack = lambda: types.SimpleNamespace(EntroPackLossyConfig=lambda **kw: kw)
    try:
        r = eo.EntroPackSlabReader(tmp_path, device="cpu", ram_cache_bytes=1024, pin_memory=False, cache_affinity_bias=0.1)
        r._ram_cache[hot_key] = t1
        logits = torch.zeros(1, 1, 128)
        # Near-tie: cold expert 0 slightly ahead (0.49 vs 0.46) -> hot expert 64 wins!
        logits[0, 0, 0] = 0.49
        logits[0, 0, 64] = 0.46
        biased = r.bias_router_logits(logits, 10, 0, 128)
        assert int(biased[0, 0].argmax()) == 64
        # Confident cold expert (0.90 vs 0.10) -> cold expert 0 still wins!
        logits[0, 0, 0] = 0.90
        logits[0, 0, 64] = 0.10
        biased2 = r.bias_router_logits(logits, 10, 0, 128)
        assert int(biased2[0, 0].argmax()) == 0
        # Bias=0.0 is strictly exact no-op
        r.cache_affinity_bias = 0.0
        assert torch.equal(r.bias_router_logits(logits, 10, 0, 128), logits)
        r.close()
    finally:
        eo._import_entropack = orig_imp


def test_keep_in_ram_reuses_slabs_zero_ssd(tmp_path: Path):
    import json
    import types
    import torch
    from safetensors.torch import save_file
    from backend import entropack_ops as eo
    from backend import kept_ram

    key = "block.layers.2.mlp.moe_mlp.W_gate_up.ep_slab_000"
    t = torch.arange(32, dtype=torch.uint8)
    save_file({key: t}, str(tmp_path / "model-00001-of-00001.safetensors"))
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"format": "magi2_entropack_v1", "target_bpp": 2.3, "non_moe_bpp": 6.0, "chunk_experts": 64},
                "weight_map": {key: "model-00001-of-00001.safetensors"},
            }
        )
    )
    orig_imp = eo._import_entropack
    eo._import_entropack = lambda: types.SimpleNamespace(EntroPackLossyConfig=lambda **kw: kw)
    prev_keep = kept_ram.KEEP
    try:
        kept_ram.drop()
        kept_ram.KEEP = True
        r1 = eo.EntroPackSlabReader(tmp_path, device="cpu", ram_cache_bytes=1024, pin_memory=False)
        got1 = r1._read_slab_cpu(key)
        assert r1.ssd_reads == 1 and r1.ram_hits == 0
        r1.close()
        assert kept_ram.held() == 32

        r2 = eo.EntroPackSlabReader(tmp_path, device="cpu", ram_cache_bytes=1024, pin_memory=False)
        got2 = r2._read_slab_cpu(key)
        assert r2.ssd_reads == 0 and r2.ram_hits == 1
        assert torch.equal(got1, got2)
        r2.close()

        kept_ram.KEEP = False
        kept_ram.drop()
        assert kept_ram.held() == 0
    finally:
        kept_ram.KEEP = prev_keep
        kept_ram.drop()
        eo._import_entropack = orig_imp


def test_mlps_in_parts_are_the_same() -> None:
    from types import SimpleNamespace

    import torch

    from backend import long_video
    from backend.native import transformer as T

    torch.manual_seed(0)
    mlp = T.MLP(64, 96, 3)
    for p in mlp.parameters():
        torch.nn.init.normal_(p, std=0.1)
    ctx = SimpleNamespace(sizes=[5000, 200, 0])
    x = torch.randn(5200, 64, dtype=torch.bfloat16)
    with torch.no_grad():
        assert torch.allclose(long_video.dense_mlp_forward(mlp, x.clone(), ctx).float(), mlp(x, ctx).float(), atol=1e-2)


def test_moe_layer_in_parts_is_the_same() -> None:
    from types import SimpleNamespace

    import torch

    from backend import long_video
    from backend.native import transformer as T

    torch.manual_seed(0)
    moe = SimpleNamespace(num_heads=2, num_experts=4, top_k=2, route_scale=1.0, expert_intermediate_size=16,
                          split_merge_intermediate_size=64, shared_expert_intermediate_size=32, modality_specific_expert_intermediate_size=32)
    layer = T.MoELayer(SimpleNamespace(hidden_size=64, moe_config=moe))
    for p in layer.parameters():
        torch.nn.init.normal_(p, std=0.1)
    layer.moe_mlp = torch.nn.Identity()
    ctx = SimpleNamespace(sizes=[5000, 200, 0])
    x = torch.randn(5200, 64, dtype=torch.bfloat16)
    with torch.no_grad():
        assert torch.allclose(long_video.moe_mlp_forward(layer, x.clone(), ctx).float(), layer(x, ctx).float(), atol=1e-2)


def test_another_model_drops_the_kept_one(monkeypatch) -> None:
    import torch

    from backend import kept_ram

    monkeypatch.setattr(kept_ram, "KEEP", True)
    slabs = {"x": torch.zeros(100, dtype=torch.uint8), "y": torch.zeros(100, dtype=torch.uint8)}
    kept_ram.put_ep("a", slabs, {}, {})
    assert list(kept_ram.take_ep("a", 150)[0]) == ["x"] and kept_ram.held() == 0
    kept_ram.put_ep("a", slabs, {}, {})
    assert kept_ram.take_ep("b", 1000) is None and kept_ram.held() == 0


def test_ram_cache_static_pin_avoids_lru_thrash(tmp_path: Path) -> None:
    import types
    import torch
    from safetensors.torch import save_file
    from backend import entropack_ops as eo

    keys = [f"s{i}" for i in range(4)]
    tensors = {k: torch.full((64,), i, dtype=torch.uint8) for i, k in enumerate(keys)}
    shard = tmp_path / "model-00001-of-00001.safetensors"
    save_file(tensors, str(shard))
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps(
            {
                "metadata": {"format": "magi2_entropack_v1", "target_bpp": 2.0, "non_moe_bpp": 6.0, "chunk_experts": 64},
                "weight_map": {k: shard.name for k in keys},
            }
        )
    )
    orig_imp = eo._import_entropack
    eo._import_entropack = lambda: types.SimpleNamespace(EntroPackLossyConfig=lambda **kw: kw)
    try:
        # Budget fits 3 of 4 slabs (192 / 256 bytes): static pin keeps s0, s1, s2 pinned across sweeps
        r = eo.EntroPackSlabReader(tmp_path, device="cpu", ram_cache_bytes=192, pin_memory=False)
        for _ in range(2):
            for k in keys:
                out = r._read_slab_cpu(k)
                assert torch.equal(out, tensors[k])
        # Sweep 1: 4 SSD reads (s0,s1,s2 cached; s3 uncached). Sweep 2: 3 RAM hits + 1 SSD read!
        assert r.ram_hits == 3
        assert r.ssd_reads == 5
        assert set(r._ram_cache.keys()) == {"s0", "s1", "s2"}
        r.close()
    finally:
        eo._import_entropack = orig_imp


def test_direct_reads_give_the_same_slabs(tmp_path: Path, monkeypatch) -> None:
    import types
    import torch
    from safetensors.torch import save_file
    from backend import entropack_ops as eo

    header = json.dumps({"shape": [2, 3], "dtype": "torch.float32"}).encode()
    keys = [f"s{i}" for i in range(6)]
    tensors = {}
    for i, k in enumerate(keys):  # odd sizes, so that no slab starts at a page of the file
        t = torch.randint(0, 256, ((3 << 20) + 1237 * i + 1,), dtype=torch.uint8)
        t[: 8 + len(header)] = torch.tensor(list(len(header).to_bytes(8, "little") + header), dtype=torch.uint8)
        tensors[k] = t
    shard = tmp_path / "model-00001-of-00001.safetensors"
    save_file(tensors, str(shard))
    (tmp_path / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"format": "magi2_entropack_v1", "target_bpp": 2.0, "non_moe_bpp": 6.0, "chunk_experts": 64},
                    "weight_map": {k: shard.name for k in keys}})
    )
    monkeypatch.setattr(eo, "_import_entropack", lambda: types.SimpleNamespace(EntroPackLossyConfig=lambda **kw: kw))

    def parse(blob):
        size = int(blob[:8].view(torch.uint64).item())  # like EntroPack: fails on memory that is not aligned
        return json.loads(bytes(blob[8 : 8 + size].tolist())), 8 + size

    for direct in (True, False):
        r = eo.EntroPackSlabReader(tmp_path, device="cpu", ram_cache_bytes=10 << 20, pin_memory=False, prefetch_ahead=2, direct_io=direct)
        r._ct_parse_fn, r._ct_parse_dtype_fn = parse, lambda name: torch.float32
        for _ in range(2):
            for i, k in enumerate(keys):
                r.prefetch_slabs(keys[i:])
                got = r._read_slab_cpu(k)
                assert torch.equal(got, tensors[k])
                r._cache_ep_meta_from_cpu(k, got)
        assert set(r._ep_meta_cache) == set(keys)
        assert r._ram_used == sum(t.numel() for t in r._ram_cache.values()) <= 10 << 20
        assert len(r._ram_cache) == 3 and r.ssd_reads == 6 + 3  # nothing is read twice in a step
        if direct:
            print("direct reads:", r._direct_io, len(r._direct_files))
        r.close()
        assert not r._direct_files


def test_batched_routing_skips_empty_slabs_and_preserves_head_order():
    import torch
    from backend.entropack_ops import EntroPackSlabReader

    reader = object.__new__(EntroPackSlabReader)
    reader.device = torch.device("cpu")
    reader.chunk_experts = 2
    reader.prefetch_ahead = 0
    reader._copy_stream = reader._grouped_mm = None
    reader._queue_ahead = lambda key: True
    seen = []

    def decode(key, role):
        slab = int(key.rsplit("_", 1)[1])
        if role == "gu":
            seen.append(slab)
            return torch.ones(2, 2, 1)
        return torch.arange(2 * slab + 1, 2 * slab + 3).float()

    reader.decode_slab_gpu = decode
    ids = torch.tensor([[[1, 0], [0, 1]], [[0, 1], [1, 0]], [[3, 0], [2, 3]]])
    probs = torch.tensor([[[.25, .75], [.5, .5]]]).expand_as(ids)
    inputs = [torch.tensor([[2.], [3.]]), torch.tensor([[4.], [5.]])]
    result = reader.run_layer_experts(0, inputs, probs, ids, [2, 0], 0, 4, 2, lambda x: x[:, :1], 1)
    assert seen == [4, 5, 0]
    expected = torch.zeros_like(result)
    for x, h in zip(inputs, [2, 0]):
        expected[:, h, 0] = x[:, 0] * ((ids[h] + 4 * h + 1) * probs[h]).sum(-1)
    torch.testing.assert_close(result, expected)

    # Written over its own input, as in a long video: head 1 gets no tokens, the last one lies outside of the model.
    x = torch.full((2, 3, 1), 9.0)
    for one, h in zip(inputs, [2, 0]):
        x[:, h] = one
    same = reader.run_layer_experts(0, [x[:, h] for h in (2, 0)], probs, ids, [2, 0], 0, 4, 2, lambda x: x[:, :1], 1, out_buf=x)
    assert same is x
    torch.testing.assert_close(same, expected)


def test_cache_budget_rechecked_on_every_run(tmp_path, monkeypatch):
    from types import SimpleNamespace
    import torch
    from backend import advisor, entropack_ops as eo, kept_ram, w4a8_ops

    gib = 1 << 30
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({
        "metadata": {"format": "magi2_entropack_v1"}, "weight_map": {},
    }))
    monkeypatch.setattr(kept_ram, "_ep_state", {})
    monkeypatch.setattr(kept_ram, "_packs", {})
    monkeypatch.setattr(kept_ram, "KEEP", True)
    monkeypatch.setattr(eo, "_import_entropack", lambda: SimpleNamespace(EntroPackLossyConfig=lambda **kw: kw))
    monkeypatch.setattr(advisor, "_detect_ram", lambda: (64, 60))
    model = SimpleNamespace(block=SimpleNamespace(layers=[]), reset_buffers=lambda: None,
                            pre_adapter=SimpleNamespace(rope=SimpleNamespace(to_empty=lambda **kw: None)))

    def run(free, requested=0):
        monkeypatch.setattr(w4a8_ops, "_really_free_bytes", lambda: free)
        return eo.EntroPackMagi2Wrapper(model, tmp_path, torch.device("cpu"), ram_cache_gb=requested)

    first = run(60 * gib)
    assert first.ram_cache_bytes == 40 * gib
    first.reader._ram_cache.update(a=torch.zeros(64, dtype=torch.uint8), b=torch.zeros(64, dtype=torch.uint8))
    first.reader._non_moe_cpu["raw"] = torch.zeros(256, dtype=torch.uint8)
    first.close()

    # Free memory has fallen. Only reusable slabs count toward the new cap.
    second = run(20 * gib - 32)
    assert second.ram_cache_bytes == 96
    assert second.reader._ram_used == 64
    second.keep_ram_free(64)
    assert second.reader.ram_cache_bytes == 32
    assert not second.reader._ram_cache and second.reader._ram_used == 0
    second.close()

    for free, requested, expected in [(40, 0, 20), (32, 48, 20), (32, 4, 4), (8, 24, 0), (0, 0, 0)]:
        wrapper = run(free * gib, requested)
        assert wrapper.reader.ram_cache_bytes == expected * gib
        wrapper.close()


def test_per_slab_bpp_from_shard_and_single_file_meta(tmp_path, monkeypatch):
    import types
    import torch
    from safetensors.torch import save_file
    import backend.entropack_ops as eo

    gu_prefix = "block.layers.2.mlp.moe_mlp.W_gate_up"
    ep_meta = {
        gu_prefix: {
            "kind": "moe_entropack",
            "chunk_experts": 32,
            "chunks": [
                {"target_bpp": 4.0, "actual_bpp": 4.01},
                {"target_bpp": 1.4, "actual_bpp": 1.42},
            ],
        }
    }
    tensors = {
        f"{gu_prefix}.ep_slab_000": torch.arange(0, 256, dtype=torch.uint8),
        f"{gu_prefix}.ep_slab_001": torch.arange(0, 128, dtype=torch.uint8),
    }
    shard = tmp_path / "model-00004-of-00041.safetensors"
    save_file(tensors, str(shard), metadata={"entropack_meta": json.dumps(ep_meta)})
    idx = tmp_path / "model.safetensors.index.json"
    idx.write_text(
        json.dumps(
            {
                "metadata": {
                    "format": "magi2_entropack_v1",
                    "target_bpp": 2.2,
                    "non_moe_bpp": 6.0,
                    "chunk_experts": 32,
                    "per_slab_bpp_mode": True,
                },
                "weight_map": {k: shard.name for k in tensors},
            }
        )
    )
    monkeypatch.setattr(eo, "_import_entropack", lambda: types.SimpleNamespace(EntroPackLossyConfig=lambda **kw: kw))

    r = eo.EntroPackSlabReader(tmp_path, device="cpu", ram_cache_bytes=0, pin_memory=False)
    assert r.chunk_experts == 32
    assert r.is_mixed_bpp is True
    assert r._cfg_for_key(f"{gu_prefix}.ep_slab_000")["target_bpp"] == 4.0
    assert r._cfg_for_key(f"{gu_prefix}.ep_slab_001")["target_bpp"] == 1.4
    assert r._cfg_for_key("non_moe_key", is_non_moe=True)["target_bpp"] == 6.0
    r.close()

    # Single-file variant
    sf = tmp_path / "magi2_entropack_perexpert_2.2b.safetensors"
    save_file(
        tensors,
        str(sf),
        metadata={
            "entropack_format": "magi2_entropack_v1",
            "target_bpp": "2.2",
            "non_moe_bpp": "6.0",
            "chunk_experts": "32",
            "per_slab_bpp_mode": "true",
            "entropack_meta": json.dumps(ep_meta),
        },
    )
    r2 = eo.EntroPackSlabReader(sf, device="cpu", ram_cache_bytes=0, pin_memory=False)
    assert r2.chunk_experts == 32
    assert r2.is_mixed_bpp is True
    assert r2._cfg_for_key(f"{gu_prefix}.ep_slab_000")["target_bpp"] == 4.0
    assert r2._cfg_for_key(f"{gu_prefix}.ep_slab_001")["target_bpp"] == 1.4
    r2.close()


def test_entropack_loads_when_another_node_replaced_numpy_bool():
    pytest.importorskip("cupy")
    pytest.importorskip("entropack")
    code = ("import numpy as np; np.bool = bool\n"
            "from backend.entropack_ops import _import_entropack\n"
            "_import_entropack(); import cupy; assert str(np.dtype('?')) == 'bool'")
    root = Path(__file__).resolve().parents[1]
    done = subprocess.run([sys.executable, "-W", "ignore", "-c", code], cwd=root, capture_output=True, text=True)
    assert done.returncode == 0, done.stderr[-800:]


def test_setting_tips_only_when_they_help() -> None:
    from backend.entropack_telemetry import EntroPackTelemetry

    def tips(compute: str, attention: str, tokens: int, int8: bool = True, vram_gb: int = 14) -> str:
        tel = EntroPackTelemetry(enabled=True, target_bpp=3.4, moe_total_bytes=188 * 1024**3, supports_int8_tc=int8,
                                 vram_cache_bytes=vram_gb * 1024**3, compute_mode=compute)
        tel.attention, tel.tokens = attention, tokens
        return " ".join(tel.setting_tips())

    assert tips("INT8 (Compact E8)", "Mamad Attention", 15900) == ""
    assert "INT8 (Fast)" in tips("BF16 (Exact)", "Mamad Attention", 15900)
    assert tips("BF16 (Exact)", "Flash H8", 15900, int8=False) == ""
    assert "FP8 is slower" in tips("FP8 (SM120 E8)", "Spark", 15900)
    assert tips("FP8 (SM120 E8)", "Spark", 15900, vram_gb=120) == ""
    assert "Mamad Attention" in tips("INT8 (Fast)", "Default", 15900)
    assert "Spark" in tips("INT8 (Fast)", "Mamad Attention", 90000)

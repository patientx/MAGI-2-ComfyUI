"""The refiner's block attention against the same thing written plainly, with a mask."""
import pytest
import torch
from backend import refiner as R


def weights(index, width=R.WIDTH):
    m, lin = (3 if index in R.MIXED else 1), {}
    g = torch.Generator().manual_seed(index)
    def matrix(o, i): return torch.randn(m * o, i, generator=g).bfloat16() / i ** 0.5
    names = {"attention.pre_norm": width, "attention.q_norm": R.DIM, "attention.k_norm": R.DIM, "mlp.pre_norm": width}
    lin.update({n + ".weight": torch.randn(m * d, generator=g) * 0.1 for n, d in names.items()})
    for n, o, i in (("attention.linear_qkv", 6144, 4096), ("attention.linear_g", 32, 4096),
                    ("attention.linear_proj", 4096, 4096), ("mlp.up_gate_proj", 64, 4096), ("mlp.down_proj", 4096, 32)):
        lin[n + ".weight"] = matrix(o, i)
    return lin


def plain(layer, x, video, cos, sin, order, shape):
    out = []
    kind_of = lambda i: R.VIDEO if i < video else R.TEXT
    qs, ks, vs, gs = [], [], [], []
    for a, b in ((0, video), (video, len(x))):
        kind = kind_of(a)
        h = layer.norm("attention.pre_norm", x[a:b], kind).bfloat16()
        q, k, v = (h @ layer.part("attention.linear_qkv", kind).T).split([4096, 1024, 1024], 1)
        qs.append(layer.norm("attention.q_norm", q.view(-1, 32, 128), kind))
        ks.append(layer.norm("attention.k_norm", k.reshape(-1, 8, 128), kind)); vs.append(v.reshape(-1, 8, 128).float())
        gs.append((h @ layer.part("attention.linear_g", kind).T).float().sigmoid())
    q, k, v, gate = (torch.cat(z) for z in (qs, ks, vs, gs))
    q, k = R._turn(q, cos, sin), R._turn(k, cos, sin)
    t, h, w = shape
    at = torch.stack([order // (h * w) // 8, order // w % h // 4, order % w // 4], 1)
    mask = torch.ones(len(x), len(x), dtype=torch.bool)
    mask[:video, :video] = ((at[:, None] - at[None]).abs() <= 2).all(-1)
    k, v = k.repeat_interleave(4, 1), v.repeat_interleave(4, 1)
    y = torch.nn.functional.scaled_dot_product_attention(*(z.float().transpose(0, 1) for z in (q, k, v)), attn_mask=mask)
    y = (y.transpose(0, 1) * gate[..., None]).reshape(len(x), -1).bfloat16()
    return torch.cat([y[a:b] @ layer.part("attention.linear_proj", kind_of(a)).T for a, b in ((0, video), (video, len(x)))])


def test_blocks_match_a_plain_mask():
    for index, shape in ((2, (19, 13, 18)), (0, (9, 14, 10))):   # uneven edges on purpose
        t, h, w = shape
        blocks, video = R.Blocks(*shape), t * h * w
        assert sorted(torch.cat([q.flatten() for q, _ in blocks.groups]).tolist()) == list(range(video))
        assert torch.equal(blocks.order[blocks.back], torch.arange(video))
        x = torch.randn(video + 7, R.WIDTH, generator=torch.Generator().manual_seed(3))
        cos, sin = R.positions(*shape, blocks, 7)
        layer = R.Layer(weights(index), index)
        a = layer.attention(x.clone(), video, cos, sin, blocks, 20000) - x
        b = plain(layer, x, video, cos, sin, blocks.order, shape).float()
        assert (a - b).norm() / b.norm() < 0.02, (index, float((a - b).norm() / b.norm()))


def test_start_noise():
    keep, noise = R.start_noise(220)
    assert abs(keep - 0.839) < 1e-3 and abs(keep ** 2 + noise ** 2 - 1) < 1e-9
    z = R.enlarge(torch.randn(1, 48, 5, 4, 6), 8, 12)
    assert z.shape == (1, 48, 9, 8, 12)


def test_whole_stage(tmp_path):
    from safetensors.torch import save_file
    g = torch.Generator().manual_seed(1)
    names = {}
    small = {i: weights(i) for i in (0, 2)}
    for i in range(R.LAYERS):
        names.update({f"block.layers.{i}.{k}": v.clone() for k, v in small[0 if i in R.MIXED else 2].items() if "linear_qkv" not in k and "linear_proj" not in k})
    r = lambda *s: torch.randn(*s, generator=g) / s[-1] ** 0.5
    names.update({"pre_adapter.video_embedder.weight": r(4096, 48), "pre_adapter.video_embedder.bias": r(4096),
                  "pre_adapter.text_embedder.weight": r(4096, 5120), "pre_adapter.text_embedder.bias": r(4096),
                  "post_adapter.final_norm_video.weight": r(4096), "post_adapter.final_linear_video.weight": r(48, 4096)})
    save_file(names, str(tmp_path / "a.safetensors"))
    low = {}
    for i in range(R.LAYERS):
        m = (3,) if i in R.MIXED else ()
        low[f"block.layers.{i}.attention.linear_g.lora_A.student_low"] = r(*m, 4, 4096)
        low[f"block.layers.{i}.attention.linear_g.lora_B.student_low"] = r(*m, 32, 4)
    torch.save(low, tmp_path / "adapters.pt")
    layers, ends = R.load(str(tmp_path), str(tmp_path / "adapters.pt"), "cpu")
    want = names["block.layers.0.attention.linear_g.weight"].float().view(3, 32, 4096)[1] + low["block.layers.0.attention.linear_g.lora_B.student_low"][1] @ low["block.layers.0.attention.linear_g.lora_A.student_low"][1]
    assert torch.allclose(layers[0]["attention.linear_g.weight"].float().view(3, 32, 4096)[1], want, atol=2e-3)
    for i in range(R.LAYERS):   # shared between layers: the test stays small
        layers[i].update({k: v for k, v in small[0 if i in R.MIXED else 2].items() if "linear_qkv" in k or "linear_proj" in k})
    clip = torch.randn(48, 3, 4, 6)
    out = R.refine({"video_lat": clip, "video_lats": [clip], "audio_lat": "kept", "fps": 12.5}, [torch.randn(5, 5120)],
                   (layers, ends), 192, 128, 7, "cpu")
    assert out["video_lat"].shape == (48, 5, 8, 12) and out["video_lat"].isfinite().all()
    assert out["fps"] == 25.0 and out["audio_lat"] == "kept" and (out["width"], out["height"]) == (192, 128)
    bare, _ = R.load(str(tmp_path / "a.safetensors"), "", "cpu")
    assert torch.equal(bare[0]["attention.linear_g.weight"], names["block.layers.0.attention.linear_g.weight"])
    more = R.refine({"video_lat": clip, "fps": 12.5}, [torch.randn(5, 5120)], (layers, ends), 192, 128, 7, "cpu",
                    steps=2, guidance=2.0, negative=torch.randn(9, 5120))["video_lat"]
    assert more.shape == (48, 5, 8, 12) and more.isfinite().all() and not torch.equal(more, out["video_lat"])


def test_trained_size():
    assert R.trained_size(896, 512) == (1920, 1088) and R.trained_size(512, 896) == (1088, 1920)
    assert R.trained_size(672, 384) == (1440, 816) and R.trained_size(640, 352) == (1360, 752)


def test_int8_file_gives_nearly_the_same_weights(tmp_path):
    """The packed file against the shards, with and without the one-step LoRA, and what the node lists."""
    import json
    import pytest
    from safetensors.torch import save_file
    from backend import refiner_quant as Q
    from build_refiner import build
    g, r = torch.Generator().manual_seed(2), lambda *s: torch.randn(*s, generator=g)
    shards, out = tmp_path / "shards", tmp_path / "out"
    shards.mkdir()
    name = "block.layers.0.attention.linear_g.weight"
    tensors = {name: r(96, 4000).bfloat16(), "block.layers.0.mlp.pre_norm.weight": r(64), "post_adapter.final_linear_video.weight": r(8, 16),
               **{f"block.layers.{i}.mlp.pre_norm.weight": r(8) for i in range(1, R.LAYERS)}}
    save_file(tensors, str(shards / "a.safetensors"))
    (shards / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {k: "a.safetensors" for k in tensors}}))
    for kind in (False, True):
        build(shards, out / f"magi2_refiner_{'int8' if kind else 'bf16'}.safetensors", "cpu", kind)
    low = {name.replace(".weight", f".lora_{k}.student_low"): t for k, t in (("A", r(3, 4, 4000) / 60), ("B", r(3, 32, 4) / 10))}
    torch.save(low, tmp_path / "adapters.pt")
    for adapter in ("", str(tmp_path / "adapters.pt")):
        full, small = (R.load(str(out / f"magi2_refiner_{k}.safetensors"), adapter, "cpu") for k in ("bf16", "int8"))
        a, b = full[0][0]["attention.linear_g.weight"], small[0][0]["attention.linear_g.weight"]
        assert isinstance(b, Q.PackedWeight) and b.q.dtype == torch.int8
        assert 0 < (a.float() - b.to("cpu").float()).norm() / a.float().norm() < 0.01
        assert torch.equal(full[0][0]["mlp.pre_norm.weight"], small[0][0]["mlp.pre_norm.weight"])
    with pytest.raises(ValueError, match="Multiple refiner"):
        R.load(str(out), "", "cpu")
    with pytest.raises(ValueError, match="new file"):
        build(shards, out / "magi2_refiner_int8.safetensors", "cpu", True)


def test_every_file_of_the_download_folder_is_listed(tmp_path, monkeypatch):
    from backend import paths
    folder = tmp_path / "magi2_refiner"
    folder.mkdir()
    for name in ("magi2_refiner_bf16.safetensors", "magi2_refiner_int8_convrot.safetensors"):
        (folder / name).touch()
    monkeypatch.setattr(paths, "_folder_roots", lambda kinds: [tmp_path])
    singles = ["magi2_refiner/magi2_refiner_bf16.safetensors", "magi2_refiner/magi2_refiner_int8_convrot.safetensors"]
    assert R.choices(False) == singles
    (folder / "model.safetensors.index.json").touch()
    assert R.choices(False) == singles + ["magi2_refiner"]


def test_the_lists_hold_only_what_fits(tmp_path, monkeypatch):
    from backend import paths
    models, loras = tmp_path / "diffusion_models", tmp_path / "loras"
    for file in (models / "magi2_refiner_int8_convrot.safetensors", loras / "adapters.pt", loras / "other_refiner_lora.safetensors"):
        file.parent.mkdir(exist_ok=True)
        file.touch()
    monkeypatch.setattr(paths, "_folder_roots", lambda kinds: [tmp_path / k for k in kinds if (tmp_path / k).exists()])
    assert R.choices(False) == ["magi2_refiner_int8_convrot.safetensors"]
    assert R.choices(True) == ["adapters.pt"]   # saved from the browser, without its folder
    assert R.where("adapters.pt") == str(loras / "adapters.pt")
    (loras / R.DEFAULT_ADAPTER).touch()
    assert R.DEFAULT_ADAPTER in R.choices(True) and R.DEFAULT_ADAPTER not in R.choices(False)


def test_resolve_size_and_fit_box():
    assert R.resolve_size(896, 512, "Trained size (about 2.1x)") == (1920, 1088)
    assert R.resolve_size(1280, 720, "Exactly 2x") == (2560, 1440)
    assert R.resolve_size(1280, 720, "Same size (2x FPS only)") == (1280, 720)
    assert R.resolve_size(896, 512, "2560 x 1440") == (2560, 1440)
    assert R.resolve_size(512, 896, "2560 x 1440") == (1440, 2560)
    assert R.resolve_size(1280, 544, "2560 x 1440") == (2560, 1088)
    assert R.resolve_size(1280, 720, "3840 x 2160") == (3840, 2160)
    assert R.resolve_size(720, 1280, "3840 x 2160") == (2160, 3840)


def test_blend_shares_partition_of_unity():
    for total, count, overlap, edge in ((160, 2, 16, 4), (240, 4, 16, 4), (192, 3, 16, 0)):
        spans = R.split_side(total, count, block=4, overlap=overlap)
        assert len(spans) >= 2
        shares = R.blend_shares(spans, edge=edge)
        acc = torch.zeros(total)
        for (a, b), w in zip(spans, shares):
            assert w.shape == (b - a,)
            acc[a:b] += w
        assert torch.allclose(acc, torch.ones(total), atol=1e-6), (spans, acc)


def test_plan_cuts_and_execution_ways():
    # 1088p (5s) fits on a 32 GB GPU without tiling
    t_s, h_s, w_s = R.plan_cuts(33, 68, 120, free_vram=28e9, free_ram=60e9)
    assert t_s == [(0, 33)] and h_s == [(0, 68)] and w_s == [(0, 120)]

    # 4K (5s) with tight RAM auto-splits spatially
    t_s, h_s, w_s = R.plan_cuts(33, 135, 240, free_vram=10e9, free_ram=16e9)
    assert len(h_s) * len(w_s) > 1

    # Explicit picture_parts=4 on 1440p splits into at least 4 spatial tiles
    t_s, h_s, w_s = R.plan_cuts(33, 90, 160, free_vram=28e9, free_ram=60e9, picture_parts=4)
    assert len(h_s) * len(w_s) >= 4

    # Explicit picture_parts=1 keeps frame whole
    t_s, h_s, w_s = R.plan_cuts(33, 135, 240, free_vram=10e9, free_ram=16e9, picture_parts=1)
    assert h_s == [(0, 135)] and w_s == [(0, 240)]

    # Low VRAM on >1088p plane exposes row-streamed KV fallback
    ways = R.execution_ways(33 * 90 * 160, 90 * 160, free_vram=8e9, row_width=160)
    assert any(kv == "rows" for _, kv, _, _ in ways)


def test_work_engine_matches_flat_predict_across_memory_modes():
    g = torch.Generator().manual_seed(11)
    r = lambda *s: torch.randn(*s, generator=g) / s[-1] ** 0.5
    ends = {
        "pre_adapter.video_embedder.weight": r(4096, 48),
        "pre_adapter.video_embedder.bias": r(4096),
        "pre_adapter.text_embedder.weight": r(4096, 5120),
        "pre_adapter.text_embedder.bias": r(4096),
        "post_adapter.final_norm_video.weight": r(4096),
        "post_adapter.final_linear_video.weight": r(48, 4096),
    }
    w0, w2 = weights(0), weights(2)
    get_layer = lambda i: w0 if i in R.MIXED else w2
    latent = torch.randn(1, 48, 5, 9, 10, generator=g)   # uneven edges on purpose
    text = torch.randn(6, 5120, generator=g)

    ref = R.predict(latent, text, ends, get_layer, dtype=torch.float32)
    outputs = []
    for way in (
        ("card", "card", 8, 4096),
        ("cpu", "card", 4, 128),
        ("cpu", "cpu", 2, 64),
        ("cpu", "rows", 2, 64),
    ):
        got = R.predict_tile(latent, text, ends, get_layer, device="cpu", way=way)
        rel = float((got - ref).norm() / ref.norm())
        assert rel < 0.01, (way, rel)  # 30 BF16 layers with different key ordering match to <1%
        outputs.append(got)
    # All four memory modes must produce identical outputs to each other.
    for other in outputs[1:]:
        assert torch.allclose(outputs[0], other, atol=1e-5, rtol=1e-5)


def test_refine_tiled_and_flexible_fps(monkeypatch):
    g = torch.Generator().manual_seed(19)
    r = lambda *s: torch.randn(*s, generator=g) / s[-1] ** 0.5
    ends = {
        "pre_adapter.video_embedder.weight": r(4096, 48),
        "pre_adapter.video_embedder.bias": r(4096),
        "pre_adapter.text_embedder.weight": r(4096, 5120),
        "pre_adapter.text_embedder.bias": r(4096),
        "post_adapter.final_norm_video.weight": r(4096),
        "post_adapter.final_linear_video.weight": r(48, 4096),
    }
    w0, w2 = weights(0), weights(2)
    layers = [w0 if i in R.MIXED else w2 for i in range(R.LAYERS)]
    clip = torch.randn(48, 3, 4, 6, generator=g)

    # Verify non-12.5fps input doubles cleanly (25 -> 50 fps) and progress callback fires
    calls = []
    out = R.refine(
        {"video_lat": clip, "video_lats": [clip], "audio_lat": "kept", "fps": 25.0},
        [torch.randn(4, 5120, generator=g)],
        (layers, ends),
        *R.resolve_size(96, 64, "Same size (2x FPS only)"),
        123,
        device="cpu",
        progress=lambda d, tot: calls.append((d, tot)),
    )
    assert (out["width"], out["height"], out["audio_lat"]) == (96, 64, "kept")
    assert out["fps"] == 50.0 and out["video_lat"].shape == (48, 5, 4, 6)
    assert calls[-1] == (R.LAYERS, R.LAYERS)

    # Verify spatial tiling path (with smaller overlap for fast CPU test) and OOM auto-split recovery
    monkeypatch.setattr(R, "SIDE_OVERLAP", 4)
    monkeypatch.setattr(R, "SIDE_EDGE", 1)
    seen_places = []
    orig_predict_tile = R.predict_tile

    def spy_predict_tile(tile, words, e, layer_fn, device="cuda", way=None, tick=None, place=None):
        seen_places.append((tile.shape[-2:], place))
        if tile.shape[-1] == 12:
            raise torch.OutOfMemoryError("simulated OOM on whole frame")
        return orig_predict_tile(tile, words, e, layer_fn, device=device, way=way, tick=tick, place=place)

    monkeypatch.setattr(R, "predict_tile", spy_predict_tile)
    clip_big = torch.randn(48, 2, 12, 12, generator=g)
    out2 = R.refine(
        {"video_lat": clip_big, "video_lats": [clip_big], "audio_lat": "kept", "fps": 12.5},
        [torch.randn(3, 5120, generator=g)],
        (layers, ends),
        192,
        192,
        7,
        device="cpu",
        picture_parts=1,
    )
    assert out2["video_lat"].shape == (48, 3, 12, 12) and out2["video_lat"].isfinite().all()
    # Whole-frame attempts exhausted all memory ways, then auto-split into 2 overlapping spatial tiles
    tiled_places = [p for shape, p in seen_places if shape != (12, 12)]
    assert len(tiled_places) == 2 and tiled_places[0] != tiled_places[1]


def tiny(monkeypatch, tile=None):
    """``refine`` with a stand-in for the 30 layers: the direction depends on the latent and on the text."""
    def predict_tile(tile_x, words, ends, layer, device="cuda", way=None, tick=None, place=None):
        if tile:
            tile(tile_x)
        for i in range(R.LAYERS):
            tick(i)
        return torch.sin(3 * tile_x) + 0.5 * tile_x + words.float().mean()
    monkeypatch.setattr(R, "predict_tile", predict_tile)
    clip = torch.randn(48, 2, 12, 12, generator=torch.Generator().manual_seed(4))
    text = [torch.full((3, 5120), 0.2)]

    def run(**more):
        calls = []
        out = R.refine({"video_lat": clip, "fps": 12.5}, text, ([], {}), 192, 192, 7, "cpu",
                       progress=lambda d, total: calls.append((d, total)), **more)["video_lat"]
        return out, calls
    start = R.enlarge(clip[None], 12, 12, torch.Generator("cpu").manual_seed(7))
    return run, start


def official(x, direction, steps, shift):
    """All steps in one go. The test of the solver below compares this with numbers of the official code."""
    from backend.unipc_rf import UniPC2
    solver, levels = UniPC2(), R.schedule(steps, shift)
    for a, b in zip(levels, levels[1:]):
        x = solver.advance(x, direction(x), a, b)
    return x


def test_automatic_settings():
    import pytest
    assert R.settings(True) == (1, 1.0, 5.0, [])
    assert R.settings(False) == (5, 2.0, 5.0, [])
    assert R.settings(False, 8, 1.0, 3.0) == (8, 1.0, 3.0, [])
    assert "one-step LoRA" in R.settings(True, 4)[3][0] and "guidance" in R.settings(True, 1, 2.0)[3][0]
    assert "more than 1 step" in R.settings(False, 1)[3][0]
    for bad in ((-1, 0, 0), (0, 0.5, 0), (0, -1, 0), (0, 0, -1)):
        with pytest.raises(ValueError, match="guidance"):
            R.settings(False, *bad)


def test_schedule_and_solver_match_the_official_ones():
    # printed by FlowUniPCMultistepScheduler of SandAI-org/MAGI-2-preview (shift 5)
    want = [0.9998, 0.952154, 0.882093, 0.768935, 0.555247, 0.0]
    assert torch.allclose(torch.tensor(R.schedule(5, 5.0)), torch.tensor(want), atol=1e-6)
    end = official(torch.linspace(-2, 2, 7), lambda x: torch.sin(3 * x) + 0.5 * x, 5, 5.0)
    assert torch.allclose(end, torch.tensor([-1.718314, -1.473762, 0.148373, 0, -0.148373, 1.473762, 1.718314]), atol=2e-6)


def test_the_default_is_the_old_single_step(monkeypatch):
    run, x = tiny(monkeypatch)
    want = x.clone()
    want -= (torch.sin(3 * x) + 0.5 * x + torch.full((3, 5120), 0.2).mean()) * torch.ones(1)
    out, calls = run()
    assert torch.equal(out, want[0]) and calls == [(i + 1, R.LAYERS) for i in range(R.LAYERS)]
    assert torch.equal(run(steps=1, guidance=1.0, shift=9.0)[0], out)


def test_several_steps_and_guidance(monkeypatch):
    import pytest
    run, x = tiny(monkeypatch)
    base = lambda z: torch.sin(3 * z) + 0.5 * z
    out, calls = run(steps=4, shift=3.0)
    assert torch.allclose(out, official(x, lambda z: base(z) + 0.2, 4, 3.0)[0], atol=1e-5)
    assert calls == [(i + 1, 4 * R.LAYERS) for i in range(4 * R.LAYERS)]

    no = torch.full((9, 5120), -0.1)   # another length than the prompt
    out, calls = run(steps=3, guidance=2.0, negative=no)
    assert torch.allclose(out, official(x, lambda z: base(z) + 0.5, 3, 5.0)[0], atol=1e-5)   # -0.1 + 2 * (0.2 + 0.1)
    assert calls[-1] == (6 * R.LAYERS, 6 * R.LAYERS)
    assert torch.allclose(run(guidance=2.0, negative=no)[0], (x - base(x) - 0.5)[0], atol=1e-5)
    with pytest.raises(ValueError, match="negative"):
        run(guidance=2.0)


def test_several_steps_keep_the_tiles_found_after_an_oom(monkeypatch):
    monkeypatch.setattr(R, "SIDE_OVERLAP", 4)
    monkeypatch.setattr(R, "SIDE_EDGE", 1)
    whole = []

    def tile(x):
        if x.shape[-1] == 12 and x.shape[-2] == 12:
            whole.append(1)
            raise torch.OutOfMemoryError("simulated")
    run, x = tiny(monkeypatch, tile)
    out, calls = run(steps=3, picture_parts=1)
    assert torch.allclose(out, official(x, lambda z: torch.sin(3 * z) + 0.5 * z + 0.2, 3, 5.0)[0], atol=1e-4)
    first = len(whole)
    assert first == len(R.execution_ways(3 * 144, 144, float("inf"), 12))   # tried in the first step only
    assert calls[-1] == (3 * 2 * R.LAYERS, 3 * 2 * R.LAYERS)


def test_several_steps_can_be_stopped(monkeypatch):
    import pytest
    run, _ = tiny(monkeypatch)

    class Stop(Exception):
        pass

    def progress(done, total):
        if done == 2 * R.LAYERS + 5:
            raise Stop
    with pytest.raises(Stop):
        R.refine({"video_lat": torch.randn(48, 2, 4, 4), "fps": 12.5}, [torch.ones(3, 5120)], ([], {}), 64, 64, 7, "cpu",
                 progress=progress, steps=5)


def node(monkeypatch):
    """The node, with everything heavy replaced. Returns a function that gives what reached each stage."""
    import importlib.util
    import sys
    import types
    from pathlib import Path
    root = Path(__file__).resolve().parents[1]
    name = "magi2_refiner_node_test"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, root / "__init__.py", submodule_search_locations=[str(root)])
        sys.modules[name] = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(sys.modules[name])
    nodes = importlib.import_module(name + ".nodes")
    stage, pipeline = (importlib.import_module(f"{name}.backend.{m}") for m in ("refiner", "pipeline"))
    nothing = lambda *a, **k: None
    mm = types.SimpleNamespace(get_torch_device=lambda: torch.device("cpu"), unload_all_models=nothing, soft_empty_cache=nothing,
                               throw_exception_if_processing_interrupted=nothing)
    utils = types.SimpleNamespace(ProgressBar=lambda n: types.SimpleNamespace(update_absolute=nothing))
    for key, value in (("comfy", types.SimpleNamespace(model_management=mm, utils=utils)), ("comfy.model_management", mm), ("comfy.utils", utils)):
        monkeypatch.setitem(sys.modules, key, value)
    seen = {}
    monkeypatch.setattr(nodes, "resolve_asset", lambda *a: "encoder")
    monkeypatch.setattr(nodes, "find_magi2_code_dir", nothing)
    monkeypatch.setattr(pipeline, "encode_plain", lambda path, prompts, code: seen.update(plain=prompts) or [f"plain {p}" for p in prompts])
    monkeypatch.setattr(pipeline, "encode_text", lambda path, prompt, code: {"text": f"chat {prompt}"})
    monkeypatch.setattr(stage, "where", lambda n: f"/{n}")
    monkeypatch.setattr(stage, "load", lambda model, adapter, device: seen.update(adapter=adapter) or "weights")

    def refine(samples, texts, *args, **more):
        seen.update(texts=texts, **{k: more[k] for k in ("steps", "guidance", "shift", "negative")})
        return {"video_lat": torch.zeros(48, 1, 2, 2), "fps": 25.0}
    monkeypatch.setattr(stage, "refine", refine)

    def run(lora, **more):
        seen.clear()
        nodes.MAGI2Refiner().refine({"fps": 12.5, "width": 64, "height": 64}, {"text": "chat cat", "prompt": "cat"},
                                    "model", lora, "Exactly 2x", 1, **more)
        return dict(seen)
    return nodes.MAGI2Refiner, stage, run


def test_node_without_the_lora(monkeypatch, capsys):
    cls, stage, run = node(monkeypatch)
    old = run("one.safetensors")
    assert old == {"plain": ["cat"], "adapter": "/one.safetensors", "texts": ["plain cat"], "steps": 1, "guidance": 1.0, "shift": 5.0, "negative": None}
    assert "Warning" not in capsys.readouterr().out
    new = run("none")
    assert new == {"plain": ["cat", stage.OFFICIAL_NEGATIVE], "adapter": "", "texts": ["plain cat"], "steps": 5, "guidance": 2.0, "shift": 5.0,
                   "negative": f"plain {stage.OFFICIAL_NEGATIVE}"}
    assert run("none", negative_prompt="dog", text="Same as the Sampler")["negative"] == "chat dog"
    assert run("none", steps=8, guidance=1.0)["plain"] == ["cat"]
    capsys.readouterr()
    run("one.safetensors", steps=4)
    assert "Warning: the one-step LoRA" in capsys.readouterr().out


def test_node_keeps_its_old_fields_in_place(monkeypatch):
    cls, stage, _ = node(monkeypatch)
    monkeypatch.setattr(stage, "choices", lambda lora: ["a.safetensors"])
    fields = cls.INPUT_TYPES()
    assert list(fields["required"]) == ["samples", "positive", "refiner", "one_step_lora", "size", "seed"]
    assert list(fields["optional"]) == ["noise", "text", "enabled", "seconds_at_once", "picture_parts",
                                        "steps", "guidance", "shift", "negative_prompt"]
    assert fields["required"]["one_step_lora"][0] == ["a.safetensors", "none"]   # the first one stays the default
    assert [fields["optional"][k][1]["default"] for k in ("steps", "guidance", "shift", "negative_prompt")] == [0, 0.0, 0.0, ""]


def test_a_workflow_may_name_another_folder(tmp_path, monkeypatch):
    """The file directly in diffusion_models, or in the folder magi2_refiner of an earlier download: both names open both."""
    from backend import paths

    monkeypatch.setattr(paths, "_folder_roots", lambda kinds: [tmp_path])
    name = "magi2_refiner_int8_convrot.safetensors"
    for place in (tmp_path / name, tmp_path / "magi2_refiner" / name):
        place.parent.mkdir(exist_ok=True)
        place.touch()
        for asked in (name, f"magi2_refiner/{name}"):
            assert R.where(asked) == str(place)
        place.unlink()
    with pytest.raises(FileNotFoundError, match="models/diffusion_models"):
        R.where(name)

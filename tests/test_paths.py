"""Model discovery: automatic text encoder choice and unreadable folders."""
import importlib.util
import os
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location(
    "magi2_paths", Path(__file__).resolve().parent.parent / "backend" / "paths.py"
)
paths = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(paths)


@pytest.fixture
def root(tmp_path, monkeypatch):
    monkeypatch.setattr(paths, "_folder_roots", lambda categories: [tmp_path])
    return tmp_path


def _tokenizer_dir(path):
    path.mkdir()
    for name in ("config.json", "tokenizer.json"):
        (path / name).write_text("{}")
    return path


def test_auto_ignores_other_qwen_sizes(root):
    (root / "qwen3.5_9b_w4a8_gptq.safetensors").touch()
    want = root / "qwen3.5_27b_w4a8_int.safetensors"
    want.touch()
    assert paths.resolve_asset("text_encoder", "auto") == want


def test_auto_accepts_renamed_27b_file(root):
    (root / "qwen3.5_27b_other.safetensors").touch()
    want = root / "my_Qwen3.5-27B-W4A8.safetensors"
    want.touch()
    assert paths.resolve_asset("text_encoder", "auto") == want


def test_auto_needs_weights_not_only_tokenizer(root):
    (root / "qwen3.5_9b_w4a8_gptq.safetensors").touch()
    folder = _tokenizer_dir(root / "text_encoder")
    with pytest.raises(FileNotFoundError, match="27B"):
        paths.resolve_asset("text_encoder", "auto")
    (folder / "model-00001-of-00002.safetensors").touch()
    assert paths.resolve_asset("text_encoder", "auto") == folder


def test_other_sizes_can_still_be_selected_by_name(root):
    other = root / "qwen3.5_9b_w4a8_gptq.safetensors"
    other.touch()
    assert paths.resolve_asset("text_encoder", other.name) == other


def test_the_text_encoder_file_is_enough(root):
    """Nobody has to download the tokenizer and config files."""
    weights = root / "qwen3.5_27b_w4a8_int.safetensors"
    weights.touch()
    assert paths.find_tokenizer_dir(weights, root) == paths.BUNDLED_TOKENIZER


def test_files_of_another_model_next_to_the_text_encoder_are_not_used(root):
    weights = _tokenizer_dir(root / "encoders") / "qwen3.5_27b_w4a8_int.safetensors"
    weights.touch()
    assert paths.find_tokenizer_dir(weights, root) == paths.BUNDLED_TOKENIZER
    mine = _tokenizer_dir(root / "mine")
    assert paths.find_tokenizer_dir(weights, root, str(mine)) == mine


def test_bundled_files_read_text_and_pictures():
    transformers = pytest.importorskip("transformers")
    image = pytest.importorskip("PIL.Image").new("RGB", (64, 64), "red")
    config = transformers.AutoConfig.from_pretrained(str(paths.BUNDLED_TOKENIZER), local_files_only=True)
    assert config.text_config.hidden_size == 5120
    processor = transformers.AutoProcessor.from_pretrained(str(paths.BUNDLED_TOKENIZER), local_files_only=True)
    content = [{"type": "image", "image": image}, {"type": "text", "text": "A fox in the snow"}]
    text = processor.apply_chat_template([{"role": "user", "content": content}], tokenize=False)
    out = processor(text=[text], images=[image], return_tensors="pt")
    assert (out["input_ids"] == processor.tokenizer.convert_tokens_to_ids("<|image_pad|>")).any()
    assert processor.tokenizer.decode(processor.tokenizer("A fox in the snow")["input_ids"]) == "A fox in the snow"


@pytest.mark.skipif(not hasattr(os, "geteuid") or os.geteuid() == 0, reason="needs a non-root POSIX user")
def test_unreadable_folder_is_skipped(root):
    locked = root / "lost+found"
    locked.mkdir()
    model = root / "w4a8_sharded"
    model.mkdir()
    (model / "model.safetensors.index.json").write_text("{}")
    locked.chmod(0)
    try:
        assert paths.discover_models("model") == {"w4a8_sharded": model}
        assert paths.discover_models("text_encoder") == {}
    finally:
        locked.chmod(0o700)


def test_lora_list_names_no_missing_file(root):
    assert not any(name.endswith(".safetensors") for name in paths.choices_for("lora"))
    for skip in (
        "audio_latent_stats.safetensors",
        "qwen3.5_27b_w4a8_int.safetensors",
        "magi2_qtip_2bit.safetensors",
        "magi2_w4a8_int.safetensors",
        "magi2_lf_non_moe_w6a8.safetensors",
    ):
        (root / skip).touch()
    assert not any(name.endswith(".safetensors") for name in paths.choices_for("lora"))
    (root / "mine.safetensors").touch()
    (root / "magi2_dmd2_v3_g0020.safetensors").touch()
    assert paths.choices_for("lora") == ["magi2_dmd2_v3_g0020.safetensors", "mine.safetensors"]


def test_files_under_another_name_or_deeper(tmp_path, monkeypatch):
    """A yaml that says diffusion_models or checkpoints, or a folder too many, still finds everything."""
    disk = tmp_path / "disk" / "MAGI-2"
    (disk / "qtip_2bit_sharded").mkdir(parents=True)
    (disk / "qtip_2bit_sharded" / "model.safetensors.index.json").write_text("{}")
    (disk / "turbo_vae").mkdir()
    for name in ("qwen3.5_27b_w4a8_int.safetensors", "qwen_image_dit.safetensors", "turbo_vae/config.json", "turbo_vae/model.safetensors"):
        (disk / name).touch()
    (disk / "loras").mkdir()
    (disk / "loras" / "magi2_dmd2.safetensors").touch()
    monkeypatch.setattr(paths, "_folder_roots", lambda cats: [tmp_path / "disk"] if "checkpoints" in cats else [tmp_path / "none"])
    assert list(paths.discover_models("model")) == ["qtip_2bit_sharded"]
    assert list(paths.discover_models("text_encoder")) == ["qwen3.5_27b_w4a8_int.safetensors"]
    assert list(paths.discover_models("video_decoder")) == ["turbo_vae"]
    assert "magi2_dmd2.safetensors" in paths.choices_for("lora")


def test_loras_in_subfolders(root, monkeypatch):
    import sys
    import types

    files = {n: root / n for n in ("top.safetensors", "magi2/fast.safetensors", "magi2/deep/qwen_x.safetensors")}
    for path in files.values():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.touch()
    fake = types.SimpleNamespace(
        get_filename_list=lambda kind: list(files) if kind == "loras" else [],
        get_full_path=lambda kind, name: str(files[name]),
    )
    monkeypatch.setitem(sys.modules, "folder_paths", fake)
    (root / "loras" / "mine").mkdir(parents=True)
    (root / "loras" / "mine" / "own.safetensors").touch()
    assert paths.choices_for("lora") == ["magi2/fast.safetensors", os.path.join("mine", "own.safetensors"), "top.safetensors"]
    assert paths.resolve_asset("lora", "magi2/fast.safetensors") == files["magi2/fast.safetensors"]


def test_refused_pinned_memory_uses_normal_ram(monkeypatch):
    import torch

    spec = importlib.util.spec_from_file_location("magi2_pread", Path(paths.__file__).with_name("pread_safetensors.py"))
    pread = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pread)
    real = torch.empty

    def limited(*args, pin_memory=False, **kwargs):
        if pin_memory:
            raise RuntimeError("CUDA error: out of memory")
        return real(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", limited)
    assert pread._empty_pinned((4, 2), torch.uint8, True).shape == (4, 2)


def _make_prog_dir(base, *, ternary=False, two_bit=False, four_bit=False):
    base.mkdir(parents=True, exist_ok=True)
    if ternary:
        d = base / "lf_experts_ternary_sharded"
        d.mkdir(exist_ok=True)
        (d / "model.safetensors.index.json").write_text("{}")
    if two_bit:
        d = base / "lf_experts_2bit_sharded"
        d.mkdir(exist_ok=True)
        (d / "model.safetensors.index.json").write_text("{}")
    if four_bit:
        d = base / "lf_experts_2bit_to_4bit_sharded"
        d.mkdir(exist_ok=True)
        (d / "model.safetensors.index.json").write_text("{}")
    return base


def test_lf_progressive_dropdown_discovery_and_auto_resolve(root):
    prog = _make_prog_dir(root / "lf_progressive", ternary=True)
    w6 = prog / "magi2_lf_non_moe_w6a8.safetensors"
    w6.touch()
    qtip = root / "qtip_2bit_sharded"
    qtip.mkdir()
    (qtip / "model.safetensors.index.json").write_text("{}")

    models = paths.discover_models("model")
    assert models["qtip_2bit_sharded"] == qtip
    assert models["lf_progressive/magi2_lf_non_moe_w6a8.safetensors"] == w6
    assert "lf_progressive/magi2_lf_non_moe_w6a8.safetensors" in paths.choices_for("model")
    assert paths.choices_for("progressive_experts") == ["Auto", "Off", "lf_progressive"]

    # Standard QTIP stays Off under Auto/Auto
    assert paths.resolve_progressive_experts(qtip, "Auto", "Auto") == (None, "Off")
    # non_moe auto-finds lf_progressive and selects 1.60 bpw when only ternary is present
    assert paths.resolve_progressive_experts(w6, "Auto", "Auto") == (str(prog.resolve()), "1.60 bpw (Ternary 94GB, Fast)")
    # Adding 2bit + 4bit upgrades Auto bpw to 2.25 bpw
    _make_prog_dir(prog, two_bit=True, four_bit=True)
    assert paths.resolve_progressive_experts(w6, "lf_progressive", "Auto") == (
        str(prog.resolve()),
        "2.25 bpw (2+4-bit Max Quality)",
    )
    # Backwards-compat: empty selection + external custom directory
    ext = _make_prog_dir(root / "ext_ssd_experts", two_bit=True)
    assert paths.resolve_progressive_experts(w6, str(ext), "Auto") == (
        str(ext.resolve()),
        "2.0 bpw (2-bit Pure, 118GB)",
    )
    assert paths.resolve_progressive_experts(qtip, "", "Off") == (None, "Off")


def test_every_published_model_file_is_in_the_list(root):
    files = [f"entropack_{size}_unified.safetensors" for size in ("1.7b", "2b", "2.3b", "3b", "3.4b")]
    (root / "sub").mkdir()
    for name in files[:4]:
        (root / name).touch()
    (root / "sub" / files[4]).touch()
    (root / "some_other_model.safetensors").touch()
    found = paths.discover_models("model")
    assert sorted(found) == sorted(files)
    assert paths.resolve_asset("model", files[4]) == root / "sub" / files[4]


@pytest.fixture
def models(tmp_path, monkeypatch):
    """ComfyUI's models folder with one file in each folder."""
    monkeypatch.setattr(paths, "_folder_roots", lambda cats: [tmp_path / c for c in cats])
    for name in ("diffusion_models/magi2_qtip_2bit", "vae/magi2_video_vae", "vae/flux_vae", "audio_vae/magi2_audio_vae", "audio_vae/other"):
        (tmp_path / name).parent.mkdir(exist_ok=True)
        (tmp_path / f"{name}.safetensors").touch()
    (tmp_path / "vae" / "Wan2.2_VAE.pth").touch()
    return tmp_path


def test_one_file_in_each_folder_is_enough(models):
    """``auto`` and the names in older workflows all lead to the file that is there."""
    for kind, file, old in (("video_decoder", "vae/magi2_video_vae", "turbo_vae"), ("audio_decoder", "audio_vae/magi2_audio_vae", "ear_vae")):
        for name in ("auto", old, f"{file.split('/')[1]}.safetensors"):
            assert name in paths.choices_for(kind)
            assert paths.resolve_asset(kind, name) == models / f"{file}.safetensors"
    assert "qtip_2bit_sharded" in paths.choices_for("model")
    assert paths.resolve_asset("model", "qtip_2bit_sharded") == models / "diffusion_models/magi2_qtip_2bit.safetensors"


def test_decoders_are_no_models_and_no_loras(models):
    assert list(paths.discover_models("model")) == ["magi2_qtip_2bit.safetensors"]
    for folder in ("magi2", "loras"):
        (models / folder).mkdir()
        for name in ("magi2_video_vae", "magi2_audio_vae"):
            (models / folder / f"{name}.safetensors").touch()
    assert list(paths.discover_models("model")) == ["magi2_qtip_2bit.safetensors"]
    assert not paths.discover_models("lora")


def test_folders_of_an_earlier_download_still_work(models):
    for name in ("vae/magi2_video_vae", "audio_vae/magi2_audio_vae"):
        (models / f"{name}.safetensors").unlink()
    assert paths.resolve_asset("video_decoder", "auto") == models / "vae" / "Wan2.2_VAE.pth"
    with pytest.raises(FileNotFoundError, match="models/audio_vae"):
        paths.resolve_asset("audio_decoder", "auto")
    for name in ("vae/turbo_vae/config.json", "vae/turbo_vae/model.safetensors", "vae/ear_vae/pretrained_weight/ear_vae_44k.pyt"):
        (models / name).parent.mkdir(parents=True, exist_ok=True)
        (models / name).touch()
    assert paths.resolve_asset("video_decoder", "auto") == models / "vae" / "turbo_vae"
    assert paths.resolve_asset("audio_decoder", "auto") == models / "vae" / "ear_vae"


def test_the_download_has_no_subfolders(tmp_path):
    import sys

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import download_models

    plan = download_models._build_plan(tmp_path, True, "qtip2", "single", "auto", skip_te=False, skip_aux=False)
    assert all(item["kind"] == "file" and "/" not in item["filename"] for item in plan)
    assert {Path(item["local_dir"]).relative_to(tmp_path).as_posix() for item in plan} == {
        "diffusion_models", "text_encoders", "vae", "audio_vae", "vae_approx"}


def test_an_older_yaml_without_the_audio_folder(tmp_path, monkeypatch):
    """Models on another disk, and an extra_model_paths.yaml that names vae but not audio_vae."""
    comfy, disk = tmp_path / "ComfyUI", tmp_path / "disk"
    monkeypatch.setattr(paths, "_folder_roots", lambda cats: [r / c for c in cats for r in ((disk, comfy) if c == "vae" else (comfy,))])
    want = disk / "audio_vae" / "magi2_audio_vae.safetensors"
    want.parent.mkdir(parents=True)
    want.touch()
    assert paths.resolve_asset("audio_decoder", "ear_vae") == want

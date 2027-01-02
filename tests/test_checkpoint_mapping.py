"""Checkpoints must load when the system cannot map them: Windows error 1455, a small paging file (issue #15)."""
import sys
from pathlib import Path

import pytest
import safetensors
import torch
from safetensors.torch import save_file

from backend import pread_safetensors as P

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools" / "entropack"))


@pytest.fixture
def no_mapping(monkeypatch):
    def fail(*args, **kwargs):
        raise OSError(1455, "The paging file is too small for this operation to complete")

    monkeypatch.setattr(safetensors, "safe_open", fail)
    monkeypatch.setattr(safetensors.torch, "safe_open", fail)
    monkeypatch.setattr(P.mmap, "mmap", fail)


@pytest.fixture
def file(tmp_path):
    tensors = {"a": torch.randn(6, 3, 5), "b": torch.randn(4, 8).bfloat16(), "c": torch.tensor(2.5), "d": torch.empty(0, 4),
               "e": torch.arange(7, dtype=torch.int8)}
    save_file(tensors, str(tmp_path / "x.safetensors"), metadata={"k": "v"})
    return tmp_path / "x.safetensors", tensors


def check(path, tensors):
    with P.open_safetensors(path) as f:
        assert f.metadata() == {"k": "v"} and set(f.keys()) == set(tensors)
        view = f.get_slice("a")
        assert list(view.get_shape()) == [6, 3, 5] and torch.equal(view[2:5], tensors["a"][2:5])
    loaded = P.load_tensors(path)
    for name, want in tensors.items():
        assert torch.equal(loaded[name], want) and loaded[name].dtype == want.dtype
        loaded[name].mul_(1)   # memory that can be written


def test_same_tensors_with_a_mapping(file):
    check(*file)


def test_same_tensors_without_a_mapping(file, no_mapping, capsys):
    check(*file)
    assert "could not be mapped" in capsys.readouterr().out


def test_a_missing_file_is_still_missing(tmp_path):
    with pytest.raises(FileNotFoundError):
        P.open_safetensors(tmp_path / "none.safetensors")


def test_lora_and_refiner_without_a_mapping(tmp_path, no_mapping, monkeypatch):
    from backend import refiner as R
    from backend.lora import load_lora_entries

    a, b = torch.randn(2, 8), torch.randn(4, 2)
    save_file({"block.layers.2.x.lora_A": a, "block.layers.2.x.lora_B": b}, str(tmp_path / "lora.safetensors"), metadata={"lora_alpha": "4"})
    got = load_lora_entries([{"path": tmp_path / "lora.safetensors", "strength": 1.0}])["block.layers.2.x"][0]
    assert torch.equal(got[0], a.bfloat16()) and torch.equal(got[1], b.bfloat16()) and got[2] == 2.0

    name = "block.layers.2.attention.linear_g"
    weights = {f"block.layers.{i}.mlp.pre_norm.weight": torch.randn(8) for i in range(R.LAYERS)}
    weights.update({name + ".weight": torch.randn(4, 8), "post_adapter.final_linear_video.weight": torch.randn(4, 8)})
    save_file(weights, str(tmp_path / "refiner.safetensors"))
    low = {name + ".lora_A.student_low": a, name + ".lora_B.student_low": b}
    save_file(low, str(tmp_path / "low.safetensors"))
    torch.save(low, tmp_path / "low.pt")
    real, maps = torch.load, []

    def load(*args, mmap=False, **kwargs):
        maps.append(mmap)
        if mmap:
            raise RuntimeError("Couldn't open file mapping, error code: <1455>")
        return real(*args, **kwargs)

    monkeypatch.setattr(torch, "load", load)
    for adapter in ("low.safetensors", "low.pt"):
        layers, ends = R.load(str(tmp_path / "refiner.safetensors"), str(tmp_path / adapter), "cpu")
        assert torch.allclose(layers[2]["attention.linear_g.weight"], weights[name + ".weight"] + b @ a)
        assert torch.equal(ends["post_adapter.final_linear_video.weight"], weights["post_adapter.final_linear_video.weight"])
    assert maps == [True, False]


def test_expert_order_without_a_mapping(tmp_path, no_mapping):
    from backend import experts_profile as sp

    ids = P.load_tensors(sp.IDS_FILE)["ids"].float()
    router = torch.zeros(ids[0].shape[0] * ids[0].shape[1], 32)
    router[:, :sp.COLUMNS] = ids[0].reshape(-1, sp.COLUMNS)
    save_file({f"block.layers.2.{sp.ROUTER}": router}, str(tmp_path / "model.safetensors"))
    sp.expert_order(tmp_path / "model.safetensors")


def test_the_entropack_tools_without_a_mapping(file, no_mapping):
    import common

    with common.open_weights(file[0]) as f:
        assert torch.equal(f.get_slice("b")[1:3], file[1]["b"][1:3])


def test_no_other_code_maps_a_checkpoint():
    root = Path(__file__).resolve().parents[1]
    for path in [*root.glob("*.py"), *(root / "backend").rglob("*.py"), *(root / "tools").rglob("*.py")]:
        if path.parent.name == "purge_experiment":  # lab scripts, not used by the nodes
            continue
        text = path.read_text(encoding="utf-8")
        assert path.name == "pread_safetensors.py" or ("import safe_open" not in text and "import load_file" not in text), path

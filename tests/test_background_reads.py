"""ComfyUI runs nodes in inference mode, which holds for its own thread only. A background reader that writes into a buffer
of the main thread has to enter it as well: without that a run stops as soon as the experts no longer fit in RAM."""

from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pytest
import torch
from safetensors.torch import save_file

from backend import w4a8_ops
from backend.pread_safetensors import PreadSafetensors
from backend.w4a8_ops import StreamingMagi2Wrapper

PARTS = {"weight": torch.int8, "weight_s_rel": torch.float32, "weight_s_channel": torch.float32}


@pytest.mark.parametrize("direct_io", [False, True])
def test_a_buffer_goes_from_the_main_thread_to_the_background_reader(tmp_path, monkeypatch, direct_io):
    monkeypatch.setattr(w4a8_ops, "alloc_exact_pinned", lambda shape, dtype, **_: torch.empty(shape, dtype=dtype))  # no card needed
    tensors = {f"{bank}.{part}": (torch.arange(8 * 64).view(8, 64) % 100).to(dtype) for bank in ("up", "down") for part, dtype in PARTS.items()}
    save_file(tensors, str(tmp_path / "m.safetensors"))
    reader = PreadSafetensors(tmp_path / "m.safetensors", direct_io=direct_io)
    if direct_io and not reader.has_direct_io:
        pytest.skip("no direct reads on this disk")
    wrapper = SimpleNamespace(reader=reader, prefetch=True, device=torch.device("cpu"), _pinned_stage=[], _direct_stage=[])

    def load(first, last):
        return StreamingMagi2Wrapper._load_moe_batch_cpu(wrapper, "up", "down", None, first, last, 0)

    with torch.inference_mode(), ThreadPoolExecutor(max_workers=1) as pool:
        assert torch.equal(load(0, 4)["gu_q"], tensors["up.weight"][:4])
        assert torch.equal(pool.submit(load, 4, 8).result()["dn_sr"], tensors["down.weight_s_rel"][4:])
        assert torch.equal(load(0, 4)["gu_sc"], tensors["up.weight_s_channel"][:4])
    reader.close()

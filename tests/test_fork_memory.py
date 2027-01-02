"""Locked memory of the model must not be copied when another extension forks ComfyUI."""

import os
import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from backend.pread_safetensors import _alloc_exact_pinned_u8

SIZE = 64 << 20


@unittest.skipUnless(sys.platform == "linux" and torch.cuda.is_available(), "Linux and CUDA required")
class ForkTests(unittest.TestCase):
    def test_a_forked_process_does_not_get_the_locked_memory(self):
        data = _alloc_exact_pinned_u8(SIZE)
        data.fill_(7)
        start = data.data_ptr()
        reader, writer = os.pipe()
        child = os.fork()
        if child == 0:
            try:
                with open("/proc/self/maps") as f:
                    spans = [[int(x, 16) for x in line.split()[0].split("-")] for line in f]
                os.write(writer, b"1" if any(a <= start < b for a, b in spans) else b"0")
            finally:
                os._exit(0)
        os.close(writer)
        self.assertEqual(os.read(reader, 1), b"0")
        os.waitpid(child, 0)
        os.close(reader)
        self.assertTrue(bool((data == 7).all()))  # still whole here
        self.assertTrue(bool((data.to("cuda") == 7).all()))  # and the card can read it


if __name__ == "__main__":
    unittest.main()

"""The scheduler list follows ComfyUI, and a scheduler that fails is never replaced by another one in silence."""

import importlib.util
import sys
import types
import unittest
from pathlib import Path
from unittest import mock

import torch

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("magi2_schedulers_test", ROOT / "__init__.py", submodule_search_locations=[str(ROOT)])
package = importlib.util.module_from_spec(spec)
sys.modules[spec.name] = package
spec.loader.exec_module(package)
nodes = package.NODE_CLASS_MAPPINGS
build_video_sigmas = importlib.import_module(f"{spec.name}.backend.samplers").build_video_sigmas


def comfy(**handlers):
    samplers = types.ModuleType("comfy.samplers")
    samplers.SCHEDULER_NAMES = list(handlers)
    samplers.calculate_sigmas = lambda ms, name, steps: handlers[name](ms, steps)
    sampling = types.ModuleType("comfy.model_sampling")
    sampling.CONST = type("CONST", (), {})
    sampling.ModelSamplingDiscreteFlow = type("Flow", (), {"set_parameters": lambda self, **kw: None})
    package = types.ModuleType("comfy")
    package.samplers, package.model_sampling = samplers, sampling
    return mock.patch.dict(sys.modules, {"comfy": package, "comfy.samplers": samplers, "comfy.model_sampling": sampling})


class SchedulerTests(unittest.TestCase):
    def test_list_has_ours_first_and_then_those_of_comfyui(self):
        with comfy(simple=None, kl_optimal=None, from_an_extension=None):
            for node in (nodes["MAGI2Sampler"], nodes["MAGI2W4A8Sampler"]):
                inputs = node.INPUT_TYPES()
                choices = {**inputs["required"], **inputs.get("optional", {})}["scheduler"][0]
                self.assertEqual(choices[0], "magi2_shifted")
                self.assertEqual(choices[-2:], ["kl_optimal", "from_an_extension"])
                self.assertEqual(len(choices), len(set(choices)))

    def test_a_failing_scheduler_is_an_error(self):
        def fails(ms, steps):
            raise RuntimeError("no")
        with comfy(good=lambda ms, steps: torch.linspace(1, 0, steps + 1), bad=fails, nan=lambda ms, steps: torch.full((5,), float("nan"))):
            self.assertEqual(build_video_sigmas(4, "good").tolist(), [1, .75, .5, .25, 0])
            for name in ("bad", "nan"):
                with self.assertRaisesRegex(ValueError, name):
                    build_video_sigmas(4, name)
        with mock.patch.dict(sys.modules, {"comfy": None}), self.assertRaisesRegex(ValueError, "needs ComfyUI"):
            build_video_sigmas(4, "from_an_extension")


if __name__ == "__main__":
    unittest.main()

"""Unit tests for PR-2: Swap, Stages, Scheduler Invariants, and TritonKernelAdapter."""

from __future__ import annotations

import functools
import sys
import tempfile
import types
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from sglang.srt.live_update import stages, swap
from sglang.srt.live_update.kernels import KernelBuild, TritonKernelAdapter
from sglang.srt.live_update.source_tree import SourceTree
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _load_temp_module(mod_name: str, file_path: str, src: str) -> types.ModuleType:
    mod = types.ModuleType(mod_name)
    mod.__file__ = file_path
    sys.modules[mod_name] = mod
    exec(compile(src, file_path, "exec", dont_inherit=True), mod.__dict__)
    return mod


class TestLiveUpdateSwapAndStages(CustomTestCase):
    def test_swap_body_import_helper_verify_and_rollback(self):
        old_src = (
            "class Calc:\n"
            "    def compute(self, x):\n"
            "        return x + 1\n"
        )
        new_src = (
            "import math\n"
            "def _scale(v):\n"
            "    return math.floor(v) * 2\n"
            "class Calc:\n"
            "    def compute(self, x):\n"
            "        return _scale(x)\n"
        )
        mod_name = "sglang.srt._test_swap_mod"
        try:
            mod = _load_temp_module(mod_name, "/tmp/_test_swap_mod.py", old_src)
            inst = mod.Calc()
            self.assertEqual(inst.compute(3.9), 4.9)

            rep = swap.apply(mod, old_src, new_src)
            swap.verify(mod, new_src, targets=rep.functions)
            self.assertEqual(inst.compute(3.9), 6)

            swap.rollback(rep)
            swap.verify(mod, old_src)
            self.assertEqual(inst.compute(3.9), 4.9)
            self.assertFalse(hasattr(mod, "_scale"))
        finally:
            sys.modules.pop(mod_name, None)

    def test_swap_rejects_mismatched_live_fingerprint_even_at_same_lineno(self):
        src_a = "def f(x):\n    return x + 1\n"
        src_b = "def f(x):\n    return x + 99\n"
        src_c = "def f(x):\n    return x + 2\n"
        mod_name = "sglang.srt._test_fp_mod"
        try:
            # Module actually runs src_b at line 1, caller lies that old_src is src_a!
            mod = _load_temp_module(mod_name, "/tmp/_test_fp_mod.py", src_b)
            with self.assertRaises(swap.Refused):
                swap.apply(mod, src_a, src_c)
        finally:
            sys.modules.pop(mod_name, None)

    def test_model_signature_detects_in_place_parameter_mutation(self):
        model = torch.nn.Linear(4, 4, bias=True)
        sig = stages.capture_module_tree_signature(model)
        stages.verify_module_tree_signature(model, sig)

        with torch.no_grad():
            model.weight[0, 0] += 5.0
        with self.assertRaises(stages.WeightCorruptedError):
            stages.verify_module_tree_signature(model, sig)

    def test_scheduler_invariants_reject_graph_coverage_collapse_and_limit_drift(self):
        pool = SimpleNamespace(size=1024, page_size=16, k_buffer=torch.zeros(8))
        runner = SimpleNamespace(
            eager_runner=object(),
            req_to_token_pool=pool,
            token_to_kv_pool=pool,
            token_to_kv_pool_allocator=object(),
            prefill_cuda_graph_runner=SimpleNamespace(capture_num_tokens=[64, 2048]),
            decode_cuda_graph_runner=SimpleNamespace(capture_bs=[1, 512]),
        )
        sched = SimpleNamespace(
            tp_worker=SimpleNamespace(model_runner=runner),
            max_total_num_tokens=4096,
            max_prefill_tokens=2048,
            max_running_requests=512,
            max_queued_requests=1024,
            max_req_len=4096,
            max_req_input_len=4095,
            chunked_prefill_size=2048,
        )
        before = stages.capture_scheduler_invariants(sched)
        stages.verify_scheduler_invariants(before, stages.capture_scheduler_invariants(sched), graph_changed=True)

        # Coverage shrink (2048 -> 64) must fail!
        runner.prefill_cuda_graph_runner.capture_num_tokens = [64]
        after_shrunk = stages.capture_scheduler_invariants(sched)
        with self.assertRaises(RuntimeError):
            stages.verify_scheduler_invariants(before, after_shrunk, graph_changed=True)

        # Middle-bucket loss ([1, 2, 4, 8] -> [8]) must also fail!
        runner.decode_cuda_graph_runner.capture_bs = [1, 2, 4, 8]
        before_mid = stages.capture_scheduler_invariants(sched)
        runner.decode_cuda_graph_runner.capture_bs = [8]
        with self.assertRaises(RuntimeError):
            stages.verify_scheduler_invariants(before_mid, stages.capture_scheduler_invariants(sched), graph_changed=True)
        runner.decode_cuda_graph_runner.capture_bs = [1, 512]

        # Restore coverage, mutate chunked_prefill_size -> must fail!
        runner.prefill_cuda_graph_runner.capture_num_tokens = [64, 2048]
        sched.chunked_prefill_size = 1024
        with self.assertRaises(RuntimeError):
            stages.verify_scheduler_invariants(before, stages.capture_scheduler_invariants(sched), graph_changed=False)

    def test_lru_cache_clearing_and_triton_adapter_logical_prepare_and_bounded_state(self):
        mod_name = "sglang.srt.layers._test_triton_mod"
        jit_mod_name = "sglang.srt._mock_triton_jit"

        class JITFunction:
            def __init__(self, fn):
                self.fn = fn
                self._fn_name = fn.__name__
                self.cache = {"k": 1}
                self._hash = "old"

        jit_mod = types.ModuleType(jit_mod_name)
        jit_mod.JITFunction = JITFunction
        sys.modules[jit_mod_name] = jit_mod

        with tempfile.TemporaryDirectory() as tmp:
            pkg = Path(tmp) / "sglang"
            rel = "srt/layers/_test_triton_mod.py"
            fp = pkg / rel
            fp.parent.mkdir(parents=True, exist_ok=True)
            src0 = (
                "from sglang.srt._mock_triton_jit import JITFunction\n"
                "@JITFunction\n"
                "def kern(x):\n"
                "    return x + 1\n"
            )
            fp.write_text(src0, encoding="utf-8")
            tree = SourceTree(str(pkg))
            d0 = tree.digest()

            mod = _load_temp_module(mod_name, str(fp), src0)

            @functools.lru_cache(maxsize=4)
            def _memo(v):
                return v * 2

            mod._memo = _memo
            self.assertEqual(_memo(3), 6)
            self.assertGreaterEqual(stages.clear_sglang_lru_caches(), 1)
            self.assertEqual(_memo.cache_info().currsize, 0)

            try:
                adapter = TritonKernelAdapter()
                # Prepare directly from in-memory logical view (no disk clone!)
                src1 = (
                    "from sglang.srt._mock_triton_jit import JITFunction\n"
                    "@JITFunction\n"
                    "def kern(x):\n"
                    "    return x + 10\n"
                )
                view = tree.stage_for_plan({rel: src1.encode("utf-8")}, d0)
                builds = adapter.prepare(view, [rel])
                self.assertEqual(len(builds), 1)
                tree.write({rel: src1}, d0)
                undo_builds = adapter.activate(builds)
                adapter.verify(builds)
                self.assertEqual(mod.kern.fn(5), 15)
                self.assertIsNone(mod.kern._hash)

                # Rollback restores original kernel body
                adapter.activate(undo_builds)
                self.assertEqual(mod.kern.fn(5), 6)
            finally:
                sys.modules.pop(mod_name, None)
                sys.modules.pop(jit_mod_name, None)


if __name__ == "__main__":
    unittest.main()

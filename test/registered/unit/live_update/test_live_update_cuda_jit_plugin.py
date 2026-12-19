"""Unit tests for PR-5: Optional CudaJitKernelAdapter plugin (proxy swap, SHA256 verify, undo)."""

from __future__ import annotations

import hashlib
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import msgspec

from sglang.srt.live_update import cuda_jit_adapter as cja
from sglang.srt.live_update.kernels import KernelBuild
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class TestCudaJitPlugin(CustomTestCase):
    def setUp(self):
        cja._RUNTIME.active.clear()
        cja._RUNTIME.resident.clear()
        cja._RUNTIME.proxies.clear()
        cja._RUNTIME.baseline_digests.clear()
        cja._RUNTIME.extra_loads = 0

    def test_proxy_atomic_activate_sha256_guard_and_rollback(self):
        with tempfile.TemporaryDirectory() as tmp:
            so0 = Path(tmp) / "k0.so"
            so1 = Path(tmp) / "k1.so"
            so0.write_bytes(b"binary-v0")
            so1.write_bytes(b"binary-v1")
            sha0 = hashlib.sha256(b"binary-v0").hexdigest()
            sha1 = hashlib.sha256(b"binary-v1").hexdigest()
            sid = "spec_demo_01"
            d0 = f"bk0:dk0:{sha0}"
            d1 = f"bk1:dk1:{sha1}"

            mf0 = cja.JitManifest(
                spec_id=sid, spec_json="{}", deps=(("kernels/jit/csrc/argmax.cuh", "h0"),),
                digest=d0, so_path=str(so0), binary_sha256=sha0, exports=("run_k",),
            )
            mf0_path = cja._write_manifest(Path(tmp) / "records" / "cuda_jit" / f"{sid}_v0.json", mf0)
            kb0 = KernelBuild(name=f"cuda_jit:{sid}", path=str(so0), digest=d0, family="cuda_jit", is_baseline=True)
            mod0 = SimpleNamespace(run_k=lambda x: x + 1)
            mod1 = SimpleNamespace(run_k=lambda x: x + 100)

            cja._RUNTIME.active[sid] = cja._ActiveBinding(module=mod0, build=kb0, manifest=mf0, manifest_path=str(mf0_path))
            cja._RUNTIME.resident[(sid, d0)] = cja._RUNTIME.active[sid]
            cja._RUNTIME.baseline_digests[sid] = d0
            proxy = cja._LiveJitModuleProxy(sid)
            fn_ref = proxy.run_k
            self.assertEqual(fn_ref(5), 6)

            # Write valid sidecar manifest for so1
            mf1 = msgspec.structs.replace(mf0, digest=d1, so_path=str(so1), binary_sha256=sha1)
            cja._write_manifest(cja._sidecar_path(so1), mf1)

            adapter = cja.CudaJitKernelAdapter(module_loader=lambda p: mod1 if p == str(so1) else mod0)

            # Tampered SHA256 in digest must be rejected BEFORE loading!
            bad_kb = KernelBuild(name=f"cuda_jit:{sid}", path=str(so1), digest=f"bk1:dk1:{'0'*64}", family="cuda_jit")
            with self.assertRaises(RuntimeError):
                adapter.activate([bad_kb])

            # Valid activate swaps underlying module through existing proxy callable!
            good_kb = KernelBuild(name=f"cuda_jit:{sid}", path=str(so1), digest=d1, family="cuda_jit")
            undo = adapter.activate([good_kb])
            adapter.verify([good_kb])
            self.assertEqual(fn_ref(5), 105)

            # Rollback restores v0 AND baseline manifest_path without reloading!
            adapter.activate(undo)
            self.assertEqual(fn_ref(5), 6)
            self.assertEqual(cja._RUNTIME.active[sid].manifest_path, str(mf0_path))

            # Conflicting manifest paths across ranks must be rejected!
            with self.assertRaises(RuntimeError):
                cja.parse_manifest_tokens([
                    cja.CUDA_JIT_INVENTORY_TOKEN,
                    cja.make_manifest_token(sid, mf0_path),
                    cja.make_manifest_token(sid, cja._sidecar_path(so1)),
                ])


if __name__ == "__main__":
    unittest.main()

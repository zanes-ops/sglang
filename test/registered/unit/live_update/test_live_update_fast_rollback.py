"""Unit tests for PR-6: 1-slot GPU/TMS Graph Stash and 0-recapture FAST_UNDO."""

from __future__ import annotations

import tempfile
import types
import unittest
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import torch

from sglang.srt.live_update.kernels import KernelBuild
from sglang.srt.live_update.manager import (
    LiveUpdateManager,
    Plan,
    RankStep,
    RankStepReply,
    RankUpdater,
)
from sglang.srt.live_update.recorder import LiveEntry, ProcessRole, Stage, StageRecord
from sglang.srt.live_update.source_tree import SourceTree
from sglang.srt.live_update.stages import (
    capture_module_tree_signature,
    verify_module_tree_signature,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


class _StashableRankScheduler:
    def __init__(self, model: torch.nn.Module):
        self.model = model
        self.idle = True
        self.gate_closed = False
        self.allow_stash = True
        self.stashed_graph_epoch = ""
        self._stashed_sig: bytes = b""
        self.stashed_calls = 0
        self.restored_calls = 0
        self.released_keep_stash = 0
        self.released_full = 0
        self.recaptured = 0
        self.flushed = 0
        self.reentered = 0

    def is_fully_idle(self) -> bool:
        return self.idle

    def set_live_update_gate(self, closed: bool) -> None:
        self.gate_closed = closed

    def can_stash_cuda_graphs(self) -> bool:
        return self.allow_stash

    def stash_cuda_graphs(self, epoch: str, baseline_sig: bytes) -> None:
        self.stashed_graph_epoch = epoch
        self._stashed_sig = baseline_sig
        self.stashed_calls += 1

    def restore_stashed_cuda_graphs(self, expected_epoch: str) -> bytes:
        if self.stashed_graph_epoch != expected_epoch:
            raise RuntimeError(f"Epoch mismatch: {self.stashed_graph_epoch!r} != {expected_epoch!r}")
        sig = self._stashed_sig
        self.stashed_graph_epoch = ""
        self.restored_calls += 1
        return sig

    def release_cuda_graphs(self, *, evict_stash: bool = True) -> None:
        if evict_stash:
            self.stashed_graph_epoch = ""
            self.released_full += 1
        else:
            self.released_keep_stash += 1

    def flush_cache(self) -> bool:
        self.flushed += 1
        return True

    def init_all_attention_backends(self) -> None:
        return None

    def init_all_cuda_graphs(self) -> None:
        self.recaptured += 1

    def invalidate_cuda_graph_archive(self) -> None:
        return None

    def capture_model_signature(self) -> bytes:
        return capture_module_tree_signature(self.model)

    def verify_model_signature(self, baseline: bytes) -> None:
        verify_module_tree_signature(self.model, baseline)

    def request_event_loop_reentry(self) -> None:
        self.reentered += 1


class _StashSupervisor:
    def __init__(self, updaters: list[RankUpdater], http_rec: StageRecord, rank_recs: list[StageRecord]):
        self.updaters = updaters
        self.http_rec = http_rec
        self.rank_recs = rank_recs

    def expected_processes(self) -> Sequence[tuple[ProcessRole, int, int, int]]:
        return [
            (ProcessRole.HTTP, 0, 900, 0),
            *((ProcessRole.RANK, i, 1000 + i, 0) for i in range(len(self.updaters))),
        ]

    def collect_records(self, deadline_s: float = 30.0) -> list[StageRecord]:
        return [self.http_rec, *self.rank_recs]

    def run_rank_step(
        self,
        tx_id: str,
        step: RankStep,
        old_files: Optional[Mapping[str, Optional[str]]] = None,
        files: Optional[Mapping[str, Optional[str]]] = None,
        plan: Optional[Plan] = None,
        kernel_builds: Sequence[KernelBuild] = (),
        deadline_s: float = 120.0,
        stash_epoch: str = "",
    ) -> list[RankStepReply]:
        return [
            u.handle_step(
                tx_id=tx_id,
                step=step,
                old_files=old_files,
                files=files,
                plan=plan,
                kernel_builds=kernel_builds,
                stash_epoch=stash_epoch,
            )
            for u in self.updaters
        ]

    def warm_restart(self, **_: Any) -> None:
        raise AssertionError("warm_restart should not be invoked during live stash/FAST_UNDO tests")


class TestLiveUpdateFastRollback(CustomTestCase):
    def _build_env(self, tmp: str):
        pkg = Path(tmp) / "sglang"
        rel = "srt/layers/sampler.py"
        mod_rel = "srt/models/qwen3.py"
        src0 = "class Sampler:\n    def forward(self, x):\n        return x + 1\n"
        msrc0 = "class Qwen3:\n    def forward(self, x):\n        return x + 10\n"
        for p, s in ((rel, src0), (mod_rel, msrc0)):
            fp = pkg / p
            fp.parent.mkdir(parents=True, exist_ok=True)
            fp.write_text(s, encoding="utf-8")
        tree = SourceTree(str(pkg))

        http_rec = StageRecord(pid=900, role=ProcessRole.HTTP, coverage_complete=True, loaded_files=())
        entries = {
            f"{rel}::Sampler.forward": LiveEntry("rank", "serve", "request_local"),
            f"{mod_rel}::Qwen3.forward": LiveEntry("rank", "forward", "tensor_compute"),
        }
        rank_recs, scheds, updaters, rank_mods = [], [], [], []
        for r_idx in (0, 1):
            rmods: dict[str, types.ModuleType] = {}
            for p_rel, s in ((rel, src0), (mod_rel, msrc0)):
                m = types.ModuleType(f"sglang.{p_rel[:-3].replace('/', '.')}")
                m.__file__ = str(pkg / p_rel)
                exec(compile(s, m.__file__, "exec", dont_inherit=True), m.__dict__)
                rmods[p_rel] = m
            rank_mods.append(rmods)
            rec = StageRecord(
                pid=1000 + r_idx,
                role=ProcessRole.RANK,
                rank=r_idx,
                generation=0,
                coverage_complete=True,
                functions={
                    f"{rel}::Sampler.forward": {Stage.SERVE: ()},
                    f"{mod_rel}::Qwen3.forward": {Stage.GRAPHS: ()},
                },
                loaded_files=(rel, mod_rel),
                live_entries=entries,
            )
            rank_recs.append(rec)
            sc = _StashableRankScheduler(torch.nn.Linear(2, 2))
            scheds.append(sc)
            updaters.append(
                RankUpdater(
                    rank=r_idx,
                    pid=1000 + r_idx,
                    scheduler=sc,
                    generation=0,
                    snapshot_fn=lambda rc=rec: rc,
                    module_resolver=lambda rpath, d=rmods: d.get(rpath),
                )
            )
        sup = _StashSupervisor(updaters, http_rec, rank_recs)
        mgr = LiveUpdateManager(tree, sup, backend_certified=True, allow_live_runtime=True)
        return tree, rank_mods, scheds, mgr

    def test_1slot_graph_stash_zero_recapture_restore_and_unanimous_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            tree, rank_mods, scheds, mgr = self._build_env(tmp)
            q0 = rank_mods[0]["srt/models/qwen3.py"].Qwen3()
            q1 = rank_mods[1]["srt/models/qwen3.py"].Qwen3()
            d0 = tree.digest()

            # 1. MODEL_FORWARD commit stashes baseline graphs on both TP ranks and recaptures once
            msrc1 = "class Qwen3:\n    def forward(self, x):\n        return x + 500\n"
            com1 = mgr.commit(base_digest=d0, files={"srt/models/qwen3.py": msrc1})
            self.assertTrue(com1.success, com1.message)
            self.assertEqual(com1.graph_action, "recapture")
            self.assertEqual(q0.forward(3), 503)
            self.assertEqual(q1.forward(3), 503)
            self.assertEqual([s.stashed_calls for s in scheds], [1, 1])
            self.assertEqual([s.recaptured for s in scheds], [1, 1])

            # 2. Rollback uses 1-slot stash + FAST_UNDO -> 0 recaptures!
            rb1 = mgr.rollback()
            self.assertTrue(rb1.success, rb1.message)
            self.assertEqual(rb1.graph_action, "restore")
            self.assertEqual(rb1.tree_digest, d0)
            self.assertEqual(q0.forward(3), 13)
            self.assertEqual(q1.forward(3), 13)
            self.assertEqual([s.restored_calls for s in scheds], [1, 1])
            self.assertEqual([s.recaptured for s in scheds], [1, 1])  # Still 1: ZERO recaptures on rollback!

            # 3. Evict stash on Rank 1 ONLY -> rollback unanimously falls back to recapture across TP=2
            com2 = mgr.commit(base_digest=d0, files={"srt/models/qwen3.py": msrc1})
            self.assertTrue(com2.success)
            self.assertEqual([s.recaptured for s in scheds], [2, 2])
            scheds[1].stashed_graph_epoch = ""  # Simulate Rank 1 evicting stash
            rb2 = mgr.rollback()
            self.assertTrue(rb2.success, rb2.message)
            self.assertEqual(rb2.graph_action, "recapture")
            self.assertEqual(q0.forward(3), 13)
            self.assertEqual(q1.forward(3), 13)
            self.assertEqual([s.recaptured for s in scheds], [3, 3])  # Both ranks recaptured in lockstep

    def test_fast_undo_runtime_with_added_helper_and_import(self):
        with tempfile.TemporaryDirectory() as tmp:
            tree, rank_mods, scheds, mgr = self._build_env(tmp)
            s0 = rank_mods[0]["srt/layers/sampler.py"].Sampler()
            d0 = tree.digest()

            src_with_helper = (
                "import math\n"
                "def _helper(v):\n    return math.floor(v) + 70\n"
                "class Sampler:\n    def forward(self, x):\n        return _helper(x)\n"
            )
            com = mgr.commit(base_digest=d0, files={"srt/layers/sampler.py": src_with_helper})
            self.assertTrue(com.success, com.message)
            self.assertEqual(s0.forward(5.9), 75)

            rb = mgr.rollback()
            self.assertTrue(rb.success, rb.message)
            self.assertEqual(rb.graph_action, "undo")
            self.assertEqual(s0.forward(5.9), 6.9)
            self.assertFalse(hasattr(rank_mods[0]["srt/layers/sampler.py"], "_helper"))
            self.assertEqual([s.recaptured for s in scheds], [0, 0])


    def test_serving_headroom_guard_blocks_post_rebuild_oom(self):
        from types import SimpleNamespace
        from unittest.mock import patch
        from sglang.srt.live_update import stages

        runner = SimpleNamespace(
            sampling_prewarm_result=SimpleNamespace(sampling_headroom_bytes=2 << 30),
            post_capture_transient_bytes=3 << 30,
        )
        sched = SimpleNamespace(tp_worker=SimpleNamespace(model_runner=runner))
        with (
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.mem_get_info", return_value=(1 << 30, 80 << 30)),
            patch("sglang.srt.model_executor.runner_utils.pool.graph_pool_borrow_enabled", return_value=False),
        ):
            with self.assertRaisesRegex(RuntimeError, "GPU serving headroom short"):
                stages.verify_serving_headroom(sched)
        with (
            patch("torch.cuda.is_available", return_value=True),
            patch("torch.cuda.mem_get_info", return_value=(4 << 30, 80 << 30)),
            patch("sglang.srt.model_executor.runner_utils.pool.graph_pool_borrow_enabled", return_value=False),
        ):
            free_b, _ = stages.verify_serving_headroom(sched)
            self.assertEqual(free_b, 4 << 30)


if __name__ == "__main__":
    unittest.main()

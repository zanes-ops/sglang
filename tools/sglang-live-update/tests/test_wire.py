"""Keep the existing round-trip check with the optional package."""

import unittest

from sglang_live_update.plan import FunctionPlan, Plan
from sglang_live_update.records import StageRecord
from sglang_live_update.transactions import (
    LiveUpdateReply,
    PreparedUpdate,
    RankStep,
    RankStepReply,
)

from sglang.srt.live_update.lifecycle import API_VERSION, Level, ProcessRole, Stage
from sglang.srt.live_update.manager import LiveUpdateStatus


class TestWire(unittest.TestCase):
    def test_interface_structs_roundtrip_provenance_and_orthogonal_flags(self):
        """Provenance links, orthogonal plan flags, and reply fields stay msgspec-serializable."""
        import msgspec

        rec = StageRecord(
            base_digest="base",
            capability_epoch="epoch",
            api_version=API_VERSION,
            pid=123,
            role=ProcessRole.RANK,
            coverage_complete=True,
            monitoring_gap=True,
            functions={
                "srt/models/qwen3.py::Qwen3.forward": {
                    Stage.GRAPHS: ("ModelRunner.capture_bs",),
                    Stage.FWD: ("ModelRunner.forward",),
                }
            },
            code_as_data=("srt/models/qwen3.py::Qwen3.forward",),
            weight_manifest_version="gen-42",
            graph_archive_digest="arch-abc",
        )
        p = Plan(
            level=Level.MODEL_FORWARD,
            rerun=(Stage.GRAPHS,),
            functions=(
                FunctionPlan(
                    function="srt/models/qwen3.py::Qwen3.forward",
                    level=Level.MODEL_FORWARD,
                    stages={Stage.GRAPHS: ("ModelRunner.capture_bs",)},
                ),
            ),
            reload_weights=False,
            invalidate_graph_archive=True,
            reenter_event_loop=True,
        )
        prep = PreparedUpdate(
            tx_id="tx1",
            base_digest="d0",
            candidate_digest="d1",
            weight_digest="w0",
            forward_digest="f1",
            plan=p,
            loaded_kernels=("argmax_fp16",),
        )
        reply = LiveUpdateReply(
            success=True,
            tx_id=prep.tx_id,
            plan=p,
            status=LiveUpdateStatus(
                tree_digest="d1",
                rollback_depth=1,
                retained_versions=2,
                loaded_kernels={"k": "sha"},
            ),
            seconds={"commit": 0.5},
        )
        snap_reply = RankStepReply(
            rank=0,
            pid=123,
            generation=0,
            tx_id="tx0",
            step=RankStep.SNAPSHOT,
            ok=True,
            record=rec,
        )
        for obj, cls in (
            (rec, StageRecord),
            (p, Plan),
            (prep, PreparedUpdate),
            (snap_reply, RankStepReply),
            (reply, LiveUpdateReply),
        ):
            decoded = msgspec.convert(msgspec.to_builtins(obj), cls)
            self.assertEqual(decoded, obj)

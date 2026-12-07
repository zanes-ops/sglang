# SPDX-License-Identifier: Apache-2.0
"""Unit tests for the live code update interface and multi-rank state machine (#55337)."""

from __future__ import annotations

import asyncio
import subprocess
import sys
import tempfile
import unittest
from http import HTTPStatus
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple
from unittest.mock import MagicMock

import msgspec

from sglang.srt.environ import envs
from sglang.srt.live_update import (
    STAGE_MARKERS,
    AddedModuleFunction,
    ArchiveGraphAction,
    BackendLiveCapabilities,
    BusyEngineError,
    CodeDiffer,
    CodeSwapper,
    EngineUpdateState,
    EventLoopSupervisorHandoff,
    FunctionEdit,
    ImportBindingEdit,
    InvalidSourcePathError,
    KernelBuildArtifact,
    KernelUpdateAdapter,
    LiveGraphAction,
    LiveUpdateCoordinator,
    LiveUpdateEventLoopRestart,
    LiveUpdatePhase,
    NativeFileEdit,
    ProcessAction,
    ProcessIdentity,
    ProcessRole,
    ProcessStageReport,
    RankLiveUpdateExecutor,
    RefusalItem,
    SourceDiff,
    SourceTreeStore,
    StageMarkerSpec,
    StageRebuilder,
    StageRecorder,
    StaleBaseDigestError,
    StartupStage,
    SupervisorRecovery,
    SwapUndoHandle,
    WeightStorageCorruptedError,
    WhenBusyPolicy,
    WorkerControlTransport,
    WorkerStep,
    WorkerStepReply,
    build_update_plan,
    decode_worker_step_reply,
    digest_file_map,
    format_live_update_req_output,
    handle_scheduler_live_update_step,
    validate_candidate_files,
    verify_stage_markers,
)
from sglang.srt.managers.io_struct import LiveUpdateReqInput, LiveUpdateWorkerReqInput
from sglang.srt.runtime_context import override_platform, publish, reset_context
from sglang.srt.server_args import prepare_server_args
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=15, suite="base-a-test-cpu")


_CERTIFIED_BACKEND = BackendLiveCapabilities(
    backend_name="fa3",
    supports_graph_state_reset=True,
    supports_live_backend_rebuild=True,
)


class _FakeHandoff(EventLoopSupervisorHandoff):
    def __init__(self, supported: bool = True) -> None:
        self.supported = supported

    def is_supported(self) -> bool:
        return self.supported

    def arm_outer_loop_bounce(self, *, tx_id: str, on_outer_boundary) -> None:
        pass


class _InMemorySourceTree(SourceTreeStore):
    def __init__(
        self,
        initial: Mapping[str, bytes],
        *,
        weight_paths: Sequence[str] = ("srt/models/qwen3.py", "srt/layers/fp8.py"),
        forward_paths: Sequence[str] = ("srt/models/qwen3.py", "kernels/decode.cuh"),
    ) -> None:
        self._active_files: Dict[str, bytes] = dict(initial)
        self._revisions: Dict[str, Dict[str, bytes]] = {
            digest_file_map(self._active_files): dict(self._active_files)
        }
        self._staged: Dict[str, Dict[str, bytes]] = {}
        self._seq: int = 0
        self._weight_paths = tuple(weight_paths)
        self._forward_paths = tuple(forward_paths)
        self.fail_activate = False

    @property
    def staged_count(self) -> int:
        return len(self._staged)

    def active_digest(self) -> str:
        return digest_file_map(self._active_files)

    def has_revision(self, digest: str) -> bool:
        return digest in self._revisions

    def read_revision_files(
        self, digest: str, paths: Optional[Iterable[str]] = None
    ) -> Dict[str, bytes]:
        rev = self._revisions[digest]
        if paths is None:
            return dict(rev)
        return {p: rev[p] for p in paths if p in rev}

    def stage_candidate(
        self,
        *,
        base_digest: str,
        files: Mapping[str, bytes],
        deleted_files: Sequence[str] = (),
    ) -> tuple[str, str]:
        if base_digest != self.active_digest():
            raise StaleBaseDigestError(
                f"base_digest {base_digest!r} != active {self.active_digest()!r}"
            )
        merged = dict(self._active_files)
        for dpath in deleted_files:
            merged.pop(dpath, None)
        merged.update(files)
        self._seq += 1
        sid = f"stg-{self._seq}"
        self._staged[sid] = merged
        return digest_file_map(merged), sid

    def compute_weight_code_digest(self, *, staging_id: Optional[str] = None) -> str:
        tree = (
            self._staged[staging_id] if staging_id is not None else self._active_files
        )
        masked = {
            p: b"\n".join(
                ln
                for ln in tree[p].splitlines()
                if not ln.lstrip().startswith((b"def forward", b"#"))
            )
            for p in self._weight_paths
            if p in tree
        }
        return "w1:" + digest_file_map(masked)

    def compute_forward_code_digest(self, *, staging_id: Optional[str] = None) -> str:
        tree = (
            self._staged[staging_id] if staging_id is not None else self._active_files
        )
        masked = {
            p: b"\n".join(
                ln for ln in tree[p].splitlines() if not ln.lstrip().startswith(b"#")
            )
            for p in self._forward_paths
            if p in tree
        }
        return "f1:" + digest_file_map(masked)

    def promote_staged(
        self,
        *,
        expected_base_digest: str,
        staging_id: str,
        expected_candidate_digest: str,
    ) -> str:
        if expected_base_digest != self.active_digest():
            raise StaleBaseDigestError("base changed before promote")
        staged = self._staged.pop(staging_id)
        cand = digest_file_map(staged)
        if cand != expected_candidate_digest:
            raise RuntimeError("candidate digest mismatch on promote")
        self._active_files = dict(staged)
        self._revisions[cand] = dict(staged)
        return cand

    def discard_staged(self, *, staging_id: str) -> None:
        self._staged.pop(staging_id, None)

    def activate_revision(self, digest: str) -> str:
        if self.fail_activate:
            raise RuntimeError("disk permission error on activate_revision")
        if digest not in self._revisions:
            raise KeyError(f"Unknown revision {digest!r}")
        self._active_files = dict(self._revisions[digest])
        return digest


class _FakeDiffer(CodeDiffer):
    def __init__(self) -> None:
        self.override_diff: Optional[SourceDiff] = None

    def diff(
        self,
        *,
        base_digest: str,
        candidate_digest: str,
        old_files: Mapping[str, bytes],
        new_files: Mapping[str, bytes],
        deleted_files: Sequence[str] = (),
    ) -> SourceDiff:
        touched = tuple(sorted(set(new_files) | set(deleted_files)))
        if self.override_diff is not None:
            d = self.override_diff
            return SourceDiff(
                base_digest=base_digest,
                candidate_digest=candidate_digest,
                function_edits=d.function_edits,
                added_functions=d.added_functions,
                import_edits=d.import_edits,
                native_edits=d.native_edits,
                deleted_files=tuple(deleted_files) or d.deleted_files,
                refusals=d.refusals,
                affected_files=d.affected_files or touched,
            )

        fn_edits = []
        native_edits = []
        refusals = []
        changed_paths = []
        for path, body in sorted(new_files.items()):
            old_body = old_files.get(path)
            if old_body == body:
                continue
            changed_paths.append(path)
            if path.endswith((".cuh", ".cu")):
                native_edits.append(
                    NativeFileEdit(path=path, content_sha256="deadbeef")
                )
                continue
            old_non_comment = [
                ln
                for ln in (old_body or b"").splitlines()
                if not ln.lstrip().startswith(b"#")
            ]
            new_non_comment = [
                ln for ln in body.splitlines() if not ln.lstrip().startswith(b"#")
            ]
            if old_non_comment == new_non_comment:
                continue
            if b"SCALE =" in body and old_body is not None:
                refusals.append(
                    RefusalItem(
                        path=path, symbol="SCALE", detail="module constant changed"
                    )
                )
            else:
                fn_edits.append(FunctionEdit(path=path, qualname="Model.forward"))

        return SourceDiff(
            base_digest=base_digest,
            candidate_digest=candidate_digest,
            function_edits=tuple(fn_edits),
            native_edits=tuple(native_edits),
            deleted_files=tuple(deleted_files),
            refusals=tuple(refusals),
            affected_files=tuple(sorted(set(changed_paths) | set(deleted_files))),
        )


class _FakeRankSwapper(CodeSwapper):
    def __init__(self) -> None:
        self.events: List[str] = []
        self.fail_apply = False
        self.fail_rollback = False

    def check_preconditions(self, diff: SourceDiff) -> None:
        self.events.append("check_preconditions")

    def apply(
        self, *, diff: SourceDiff, new_files: Mapping[str, bytes]
    ) -> SwapUndoHandle:
        if self.fail_apply:
            raise RuntimeError("code swap failed on this rank")
        self.events.append("swap_apply")
        return SwapUndoHandle(
            base_digest=diff.base_digest,
            candidate_digest=diff.candidate_digest,
            swapped_count=len(diff.function_edits),
        )

    def rollback(self, handle: SwapUndoHandle) -> None:
        if self.fail_rollback:
            raise RuntimeError("local code rollback failed")
        self.events.append("swap_rollback")

    def verify_loaded_code(
        self, *, diff: SourceDiff, new_files: Mapping[str, bytes]
    ) -> None:
        self.events.append("verify_code")


class _FakeRankRebuilder(StageRebuilder):
    def __init__(self) -> None:
        self.events: List[str] = []
        self.busy_once = False
        self.corrupt_weights = False
        self.fail_verify = False
        self.raise_loop_bounce = False

    def quiesce_and_sync_streams(
        self, *, when_busy: WhenBusyPolicy, deadline_s: float
    ) -> None:
        if self.raise_loop_bounce:
            raise LiveUpdateEventLoopRestart("bouncing scheduler loop")
        if self.busy_once and when_busy == WhenBusyPolicy.REFUSE:
            self.busy_once = False
            raise BusyEngineError("engine has active requests")
        self.events.append(f"quiesce:{when_busy.value}")

    def resume_ingress(self) -> None:
        self.events.append("resume_ingress")

    def capture_model_signature(self) -> bytes:
        self.events.append("capture_sig")
        return b"sig-v0"

    def snapshot_replaceable_refs(self) -> object:
        return "refs-v0"

    def invalidate_saved_graph_archive(self) -> None:
        self.events.append("invalidate_archive")

    def release_all_graphs_and_hooks(self, *, stages: Sequence[StartupStage]) -> None:
        self.events.append("release_graphs")

    def flush_kv_cache(self) -> None:
        self.events.append("flush_kv")

    def rerun_stages(self, stages: Sequence[StartupStage]) -> None:
        self.events.append("rerun:" + ",".join(s.value for s in stages))

    def verify_post_rebuild(
        self,
        *,
        pre_signature: bytes,
        pre_refs: object,
        stages: Sequence[StartupStage],
    ) -> None:
        if self.corrupt_weights:
            raise WeightStorageCorruptedError("weight pointer mutated")
        if self.fail_verify:
            raise RuntimeError("post-rebuild check failed")
        self.events.append("verify_post_rebuild")


class _FakeKernels(KernelUpdateAdapter):
    def __init__(self) -> None:
        self.events: List[str] = []
        self.bound_digests: Dict[str, str] = {
            "jit://decode_attn_fp16": "sha256-baseline-v1"
        }
        self.return_empty_builds = False
        self.return_wrong_uri = False
        self.return_extra_target = False

    def resolve_affected_targets(
        self, native_edits: Sequence[NativeFileEdit]
    ) -> Tuple[Tuple[str, ...], Tuple[str, ...], bool]:
        return (("jit://decode_attn_fp16",), (), True)

    def snapshot_active_builds(
        self, targets: Sequence[str]
    ) -> Dict[str, KernelBuildArtifact]:
        return {
            t: KernelBuildArtifact(
                target_uri=t,
                family="sglang_jit",
                library_path="",
                binary_sha256=self.bound_digests.get(t, "sha256-baseline-v1"),
                dep_digest="dep-baseline",
                is_baseline=True,
            )
            for t in targets
        }

    def prepare_builds(
        self,
        *,
        staging_id: str,
        targets: Sequence[str],
        deadline_s: float,
    ) -> Dict[str, KernelBuildArtifact]:
        self.events.append("prepare_builds")
        if self.return_empty_builds:
            return {}
        out = {
            t: KernelBuildArtifact(
                target_uri="jit://wrong" if self.return_wrong_uri else t,
                family="sglang_jit",
                library_path=f"/tmp/{t.replace('://', '_')}.so",
                binary_sha256="sha256-new-kernel",
                dep_digest="dep-v2",
            )
            for t in targets
        }
        if self.return_extra_target:
            out["jit://extra"] = KernelBuildArtifact(
                target_uri="jit://extra",
                family="sglang_jit",
                library_path="/tmp/extra.so",
                binary_sha256="sha-extra",
                dep_digest="dep-extra",
            )
        return out

    def activate_builds(self, artifacts: Mapping[str, KernelBuildArtifact]) -> object:
        self.events.append("activate_builds")
        prev = dict(self.bound_digests)
        for uri, art in artifacts.items():
            self.bound_digests[uri] = art.binary_sha256
        return prev

    def rollback_builds(self, undo_token: object) -> None:
        self.events.append("rollback_builds")
        if isinstance(undo_token, dict):
            self.bound_digests = dict(undo_token)

    def verify_active_builds(
        self, artifacts: Mapping[str, KernelBuildArtifact]
    ) -> None:
        self.events.append("verify_builds")
        for uri, art in artifacts.items():
            actual = self.bound_digests.get(uri)
            if actual != art.binary_sha256:
                raise RuntimeError(
                    f"Kernel {uri} bound to {actual!r}, expected {art.binary_sha256!r}"
                )


class _FakeTransport(WorkerControlTransport):
    def __init__(
        self,
        http_report: ProcessStageReport,
        detok_report: ProcessStageReport,
        executors: Sequence[RankLiveUpdateExecutor],
    ) -> None:
        self.http_report = http_report
        self.detok_report = detok_report
        self.executors = list(executors)
        self.seen_tx_ids: List[Tuple[str, int]] = []
        self.drop_detok = False
        self.return_empty_on_steps: set[WorkerStep] = set()
        self.timeout_on_steps: set[WorkerStep] = set()

    def expected_participants(self) -> Sequence[ProcessIdentity]:
        return [
            self.http_report.identity,
            self.detok_report.identity,
            *(ex._identity for ex in self.executors),
        ]

    def local_http_report(self) -> ProcessStageReport:
        return self.http_report

    def collect_worker_reports(self, *, deadline_s: float) -> List[ProcessStageReport]:
        out: List[ProcessStageReport] = []
        if not self.drop_detok:
            out.append(self.detok_report)
        for ex in self.executors:
            rep = ex.execute_step(tx_id="probe", step=WorkerStep.REPORT_STAGES).report
            if rep is not None:
                out.append(rep)
        return out

    def run_rank_step(
        self,
        *,
        tx_id: str,
        step: WorkerStep,
        diff: Optional[SourceDiff] = None,
        files: Optional[Mapping[str, bytes]] = None,
        kernel_builds: Optional[Mapping[str, KernelBuildArtifact]] = None,
        kernel_targets: Sequence[str] = (),
        live_graph_action: LiveGraphAction = LiveGraphAction.KEEP,
        archive_graph_action: ArchiveGraphAction = ArchiveGraphAction.KEEP,
        stages_to_rerun: Sequence[StartupStage] = (),
        when_busy: WhenBusyPolicy = WhenBusyPolicy.REFUSE,
        deadline_s: float = 120.0,
    ) -> List[WorkerStepReply]:
        if step in self.timeout_on_steps:
            raise TimeoutError(f"simulated IPC timeout on {step.value}")
        if step in self.return_empty_on_steps:
            return []
        fmap = files if files is not None else {}
        kmap = kernel_builds if kernel_builds is not None else {}
        replies: List[WorkerStepReply] = []
        wire_req = LiveUpdateWorkerReqInput(
            tx_id=tx_id,
            step=step.value,
            diff_payload=msgspec.to_builtins(diff) if diff is not None else None,
            files={p: b.decode("utf-8") for p, b in fmap.items()},
            kernel_builds_payload={k: msgspec.to_builtins(v) for k, v in kmap.items()},
            kernel_targets=list(kernel_targets),
            live_graph_action=live_graph_action.value,
            archive_graph_action=archive_graph_action.value,
            stages_to_rerun=[s.value for s in stages_to_rerun],
            when_busy=when_busy.value,
            deadline_s=deadline_s,
        )
        for ex in self.executors:
            self.seen_tx_ids.append((tx_id, ex._identity.rank))
            wire_out = handle_scheduler_live_update_step(ex, wire_req)
            replies.append(decode_worker_step_reply(wire_out))
        return replies


class _FakeSupervisor(SupervisorRecovery):
    def __init__(self) -> None:
        self.restarts: List[Tuple[str, str, str, bool, bool]] = []
        self.recoveries: List[Tuple[str, bool]] = []
        self.fail_recovery = False

    def warm_restart(
        self,
        *,
        candidate_digest: str,
        candidate_weight_digest: str,
        candidate_forward_digest: str,
        reload_weights: bool,
        invalidate_graph_archive: bool,
        deadline_s: float,
    ) -> None:
        self.restarts.append(
            (
                candidate_digest,
                candidate_weight_digest,
                candidate_forward_digest,
                reload_weights,
                invalidate_graph_archive,
            )
        )

    def recover_previous_tree(
        self,
        *,
        previous_digest: str,
        reload_weights: bool,
        deadline_s: float,
        active_kernel_builds: Optional[Mapping[str, KernelBuildArtifact]] = None,
    ) -> None:
        if self.fail_recovery:
            raise RuntimeError("respawn timed out")
        self.recoveries.append((previous_digest, reload_weights))


def _default_reports() -> Tuple[
    ProcessStageReport, ProcessStageReport, ProcessStageReport, ProcessStageReport
]:
    http_rep = ProcessStageReport(
        identity=ProcessIdentity(role=ProcessRole.HTTP, rank=0, pid=100, generation=1),
        coverage_complete=True,
        registered_symbols=("srt/entrypoints/http_server.py::stop_profile_async",),
        loaded_files=(
            "srt/entrypoints/http_server.py",
            "srt/managers/io_struct.py",
            "srt/models/qwen3.py",
        ),
        function_stages={
            "srt/arg_groups/cuda_graph_hook.py::generate_bs": (StartupStage.BOOT,)
        },
    )
    detok_rep = ProcessStageReport(
        identity=ProcessIdentity(
            role=ProcessRole.DETOKENIZER, rank=0, pid=101, generation=1
        ),
        coverage_complete=True,
        loaded_files=("srt/managers/detokenizer_manager.py",),
        function_stages={
            "srt/managers/detokenizer_manager.py::Detokenizer.decode": (
                StartupStage.SERVE,
            )
        },
    )
    r0_rep = ProcessStageReport(
        identity=ProcessIdentity(
            role=ProcessRole.SCHEDULER_RANK, rank=0, pid=102, generation=1
        ),
        coverage_complete=True,
        loaded_files=("srt/models/qwen3.py", "srt/layers/fp8.py"),
        function_stages={
            "srt/models/qwen3.py::Model.forward": (
                StartupStage.GRAPHS,
                StartupStage.FORWARD,
            ),
            "srt/layers/attn.py::Attn.init_state": (StartupStage.BACKENDS,),
            "srt/managers/schedule_policy.py::Policy.calc": (StartupStage.SERVE,),
            "srt/model_executor/forward_mode.py::ForwardMode.is_decode": (
                StartupStage.SERVE,
                StartupStage.GRAPHS,
                StartupStage.FORWARD,
            ),
            "srt/models/qwen3.py::Model.load_weights": (StartupStage.WEIGHTS,),
        },
    )
    r1_rep = ProcessStageReport(
        identity=ProcessIdentity(
            role=ProcessRole.SCHEDULER_RANK, rank=1, pid=103, generation=1
        ),
        coverage_complete=True,
        loaded_files=("srt/models/qwen3.py", "srt/layers/fp8.py"),
        function_stages={
            "srt/models/qwen3.py::Model.forward": (
                StartupStage.GRAPHS,
                StartupStage.FORWARD,
            ),
        },
    )
    return http_rep, detok_rep, r0_rep, r1_rep


class TestLiveUpdateValidationAndBootstrap(CustomTestCase):
    @staticmethod
    def _resolve_dummy(
        extra_args: Sequence[str], *, is_cuda: bool = True, is_hip: bool = False
    ):
        args = prepare_server_args(["--model-path", "dummy", *extra_args])
        with override_platform(is_cuda=is_cuda, is_hip=is_hip):
            args.resolve_once()
        return args

    def test_server_args_platform_and_device_validation(self):
        with self.assertRaisesRegex(ValueError, "missing --admin-api-key"):
            self._resolve_dummy(["--device", "cuda", "--enable-live-update"])

        # CPU platform (device=None) and ROCm platform (device="cuda") are both refused!
        with self.assertRaisesRegex(ValueError, "non-NVIDIA-CUDA platform"):
            self._resolve_dummy(
                ["--enable-live-update", "--admin-api-key", "k"], is_cuda=False
            )
        with self.assertRaisesRegex(ValueError, "non-NVIDIA-CUDA platform"):
            self._resolve_dummy(
                ["--device", "cuda", "--enable-live-update", "--admin-api-key", "k"],
                is_cuda=True,
                is_hip=True,
            )

        # Malformed --device cuda_typo is refused even on NVIDIA CUDA!
        with self.assertRaisesRegex(ValueError, "non-CUDA device"):
            self._resolve_dummy(
                [
                    "--device",
                    "cuda_typo",
                    "--enable-live-update",
                    "--admin-api-key",
                    "k",
                ]
            )

        with self.assertRaisesRegex(
            ValueError,
            "encoder-only.*Unlimited-OCR v2.*pipeline parallelism.*PD disaggregation.*LoRA",
        ):
            self._resolve_dummy(
                [
                    "--device",
                    "cuda",
                    "--enable-live-update",
                    "--admin-api-key",
                    "secret-admin-key",
                    "--encoder-only",
                    "--attention-backend",
                    "unlimited_ocr_v2",
                    "--pp-size",
                    "2",
                    "--disaggregation-mode",
                    "prefill",
                    "--enable-lora",
                ]
            )

        if sys.version_info >= (3, 12):
            ok_args = self._resolve_dummy(
                [
                    "--device",
                    "cuda:0",
                    "--cuda-graph-max-bs-decode",
                    "16",
                    "--enable-live-update",
                    "--admin-api-key",
                    "secret-admin-key",
                ]
            )
            self.assertTrue(ok_args.enable_live_update)

        with envs.SGLANG_RUST_SERVER.override(True):
            with self.assertRaisesRegex(ValueError, "--enable-live-update"):
                self._resolve_dummy(
                    [
                        "--device",
                        "cuda",
                        "--enable-live-update",
                        "--admin-api-key",
                        "secret-admin-key",
                    ]
                )

    def test_http_unwired_returns_501_and_bad_deadline_returns_400(self):
        if sys.version_info < (3, 12):
            with self.assertRaisesRegex(ValueError, "Python older than 3.12"):
                self._resolve_dummy(
                    ["--device", "cuda", "--enable-live-update", "--admin-api-key", "k"]
                )
            return
        from sglang.srt.entrypoints import http_server
        from sglang.srt.managers.tokenizer_control_mixin import TokenizerControlMixin

        args = self._resolve_dummy(
            ["--device", "cuda", "--enable-live-update", "--admin-api-key", "k"]
        )

        class _StubTM(TokenizerControlMixin):
            def __init__(self, sargs):
                self.server_args = sargs

            def auto_create_handle_loop(self):
                pass

        stub_tm = _StubTM(args)
        old_gs = http_server._global_state
        try:
            gs = MagicMock()
            gs.tokenizer_manager = stub_tm
            http_server._global_state = gs
            reset_context()
            self.addCleanup(reset_context)
            publish(args, role="test")
            resp_501 = asyncio.run(
                http_server.live_update(LiveUpdateReqInput(), MagicMock())
            )
            self.assertEqual(resp_501.status_code, HTTPStatus.NOT_IMPLEMENTED)

            resp_400 = asyncio.run(
                http_server.live_update(
                    LiveUpdateReqInput(deadline_s=-1.0), MagicMock()
                )
            )
            self.assertEqual(resp_400.status_code, HTTPStatus.BAD_REQUEST)
        finally:
            http_server._global_state = old_gs

    def test_recorder_import_is_stdlib_only(self):
        wt_py = Path(__file__).resolve().parents[4] / "python"
        rec_file = wt_py / "sglang/srt/live_update/recorder.py"
        direct_out = subprocess.check_output(
            [
                sys.executable,
                "-I",
                "-c",
                "import importlib.util, sys; "
                f"spec = importlib.util.spec_from_file_location('lu_rec', {str(rec_file)!r}); "
                "mod = importlib.util.module_from_spec(spec); "
                "sys.modules['lu_rec'] = mod; spec.loader.exec_module(mod); "
                "print('msgspec' in sys.modules, 'torch' in sys.modules)",
            ],
            text=True,
        ).strip()
        self.assertEqual(direct_out, "False False")

        pkg_out = subprocess.check_output(
            [
                sys.executable,
                "-I",
                "-c",
                f"import sys; sys.path.insert(0, {str(wt_py)!r}); "
                "from sglang.srt.live_update import recorder; "
                "print('sglang.srt.live_update.schema' in sys.modules, 'torch' in sys.modules)",
            ],
            text=True,
        ).strip()
        self.assertEqual(pkg_out, "False False")

    def test_candidate_path_validation_and_stage_recorder(self):
        clean, deleted = validate_candidate_files(
            {"srt/models/qwen3.py": b"x = 1\n"}, deleted_files=["srt/old.py"]
        )
        self.assertEqual(clean, {"srt/models/qwen3.py": b"x = 1\n"})
        self.assertEqual(deleted, ("srt/old.py",))

        with self.assertRaises(InvalidSourcePathError):
            validate_candidate_files({"srt/a.py": b"x"}, deleted_files=["srt/a.py"])

        rec = StageRecorder()
        with rec.stage("weights"):
            rec.record_hit("loader.py::helper", caller_chain=("load_model",))
        epoch, stages, callers, _ = rec.snapshot_raw()
        self.assertEqual(epoch, 1)
        self.assertEqual(stages["loader.py::helper"], ("weights",))
        self.assertIn("loader.py::helper@weights", callers)


class TestStageTableCheck(CustomTestCase):
    def test_canonical_stage_markers_match_live_source_tree(self):
        self.assertEqual(verify_stage_markers(), [])
        self.assertGreaterEqual(len(STAGE_MARKERS), 9)

    def test_table_check_detects_conditional_duplicate_and_wrong_receiver(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "managers").mkdir()
            (root / "managers/scheduler.py").write_text(
                "class Scheduler:\n"
                "    def init_tp_model_worker(self): pass\n"
                "    def init_memory_pools(self): pass\n"
                "    def init_all_attention_backends(self): pass\n"
                "    def init_all_cuda_graphs(self): pass\n"
                "    def init_model_worker(self, flag=False):\n"
                "        self.init_tp_model_worker()\n"
                "        self.init_memory_pools()\n"
                "        self.init_all_attention_backends()\n"
                "        if flag:\n"
                "            self.init_all_cuda_graphs()\n"
                "        self.init_all_cuda_graphs()\n"
                "        rogue_obj.prewarm_sampling()\n",
                encoding="utf-8",
            )
            custom_markers = (
                StageMarkerSpec(
                    "graphs", "managers/scheduler.py", "Scheduler.init_all_cuda_graphs"
                ),
            )
            errs = verify_stage_markers(root, markers=custom_markers)
            self.assertTrue(any("2 times" in e for e in errs))
            self.assertTrue(any("rogue_obj.prewarm_sampling" in e for e in errs))


class TestFourWayUpdatePlanner(CustomTestCase):
    def setUp(self):
        self.http_rep, self.detok_rep, self.r0_rep, self.r1_rep = _default_reports()
        self.reports = [self.http_rep, self.detok_rep, self.r0_rep, self.r1_rep]
        self.participants = [r.identity for r in self.reports]

    def _plan(
        self,
        diff: SourceDiff,
        *,
        reports: Optional[Sequence[ProcessStageReport]] = None,
        w_old: str = "w-v1",
        w_new: str = "w-v1",
        f_old: str = "f-v1",
        f_new: str = "f-v1",
        kernels: Sequence[str] = (),
        caps: Optional[BackendLiveCapabilities] = _CERTIFIED_BACKEND,
        allow_runtime: bool = False,
        handoff_ready: bool = False,
    ):
        return build_update_plan(
            diff=diff,
            reports=reports if reports is not None else self.reports,
            expected_participants=self.participants,
            active_weight_digest=w_old,
            candidate_weight_digest=w_new,
            active_forward_digest=f_old,
            candidate_forward_digest=f_new,
            kernel_targets=kernels,
            backend_capabilities=caps,
            allow_live_runtime=allow_runtime,
            event_loop_handoff_ready=handoff_ready,
        )

    def test_registered_http_handler_escalates_while_http_imported_model_allows_live(
        self,
    ):
        # qwen3.py IS imported by HTTP, yet Model.forward is neither registered nor executed in HTTP -> LIVE_FORWARD!
        fwd_plan = self._plan(
            SourceDiff(
                base_digest="b",
                candidate_digest="c",
                function_edits=(
                    FunctionEdit(path="srt/models/qwen3.py", qualname="Model.forward"),
                ),
                affected_files=("srt/models/qwen3.py",),
            )
        )
        self.assertEqual(fwd_plan.process_action, ProcessAction.LIVE_FORWARD)

        # Registered HTTP route handler (never called yet) -> FULL_RESTART even with Part 5 runtime enabled!
        http_route = self._plan(
            SourceDiff(
                base_digest="b",
                candidate_digest="c",
                function_edits=(
                    FunctionEdit(
                        path="srt/entrypoints/http_server.py",
                        qualname="stop_profile_async",
                    ),
                ),
                affected_files=("srt/entrypoints/http_server.py",),
            ),
            allow_runtime=True,
            handoff_ready=True,
        )
        self.assertEqual(http_route.process_action, ProcessAction.FULL_RESTART)

    def test_independent_import_obligation_cannot_be_masked_by_forward_edit(self):
        # Unscoped import in attn.py + forward edit in qwen3.py MUST stay WARM_RESTART!
        masked = self._plan(
            SourceDiff(
                base_digest="b",
                candidate_digest="c",
                function_edits=(
                    FunctionEdit(path="srt/models/qwen3.py", qualname="Model.forward"),
                ),
                import_edits=(
                    ImportBindingEdit(
                        path="srt/layers/attn.py",
                        module_path="math",
                        bound_name="math",
                    ),
                ),
                affected_files=("srt/models/qwen3.py", "srt/layers/attn.py"),
            )
        )
        self.assertEqual(masked.process_action, ProcessAction.WARM_RESTART)

        # Explicitly scoped import used only by Model.forward -> LIVE_FORWARD!
        scoped = self._plan(
            SourceDiff(
                base_digest="b",
                candidate_digest="c",
                function_edits=(
                    FunctionEdit(path="srt/models/qwen3.py", qualname="Model.forward"),
                ),
                import_edits=(
                    ImportBindingEdit(
                        path="srt/models/qwen3.py",
                        module_path="math",
                        bound_name="math",
                        used_only_by_qualnames=("Model.forward",),
                    ),
                ),
                affected_files=("srt/models/qwen3.py",),
            )
        )
        self.assertEqual(scoped.process_action, ProcessAction.LIVE_FORWARD)

    def test_missing_backend_capabilities_and_missing_handoff_are_conservative(self):
        # backend_capabilities=None defaults conservatively to WARM_RESTART!
        no_caps = self._plan(
            SourceDiff(
                base_digest="b",
                candidate_digest="c",
                function_edits=(
                    FunctionEdit(path="srt/models/qwen3.py", qualname="Model.forward"),
                ),
                affected_files=("srt/models/qwen3.py",),
            ),
            caps=None,
        )
        self.assertEqual(no_caps.process_action, ProcessAction.WARM_RESTART)
        self.assertEqual(no_caps.archive_graph_action, ArchiveGraphAction.INVALIDATE)

        # allow_runtime=True WITHOUT event_loop_handoff_ready=True stays WARM_RESTART!
        no_handoff = self._plan(
            SourceDiff(
                base_digest="b",
                candidate_digest="c",
                function_edits=(
                    FunctionEdit(
                        path="srt/managers/schedule_policy.py", qualname="Policy.calc"
                    ),
                ),
                affected_files=("srt/managers/schedule_policy.py",),
            ),
            allow_runtime=True,
            handoff_ready=False,
        )
        self.assertEqual(no_handoff.process_action, ProcessAction.WARM_RESTART)

        # Forward digest changed + runtime edit with certified handoff -> LIVE_FORWARD + RECAPTURE_ALL.
        combo = self._plan(
            SourceDiff(
                base_digest="b",
                candidate_digest="c",
                function_edits=(
                    FunctionEdit(
                        path="srt/managers/schedule_policy.py", qualname="Policy.calc"
                    ),
                ),
                affected_files=("srt/managers/schedule_policy.py",),
            ),
            f_old="f-v1",
            f_new="f-v2",
            allow_runtime=True,
            handoff_ready=True,
        )
        self.assertEqual(combo.process_action, ProcessAction.LIVE_FORWARD)
        self.assertEqual(combo.live_graph_action, LiveGraphAction.RECAPTURE_ALL)


class TestParentCoordinatorAndMultiRankExecutor(CustomTestCase):
    def setUp(self):
        self.http_rep, self.detok_rep, self.r0_rep, self.r1_rep = _default_reports()
        self.tree = _InMemorySourceTree(
            {
                "srt/models/qwen3.py": b"def forward(): return 1\n",
                "srt/layers/fp8.py": b"SCALE = 448.0\n",
                "srt/managers/scheduler.py": b"class Scheduler: pass\n",
                "kernels/decode.cuh": b"// v1\n",
            }
        )
        self.differ = _FakeDiffer()
        self.coord_kernels = _FakeKernels()
        self.rank0_kernels = _FakeKernels()
        self.rank1_kernels = _FakeKernels()
        self.supervisor = _FakeSupervisor()

        self.swapper0 = _FakeRankSwapper()
        self.swapper1 = _FakeRankSwapper()
        self.rebuilder0 = _FakeRankRebuilder()
        self.rebuilder1 = _FakeRankRebuilder()
        self.exec0 = RankLiveUpdateExecutor(
            identity=self.r0_rep.identity,
            swapper=self.swapper0,
            rebuilder=self.rebuilder0,
            kernels=self.rank0_kernels,
            report_provider=lambda: self.r0_rep,
        )
        self.exec1 = RankLiveUpdateExecutor(
            identity=self.r1_rep.identity,
            swapper=self.swapper1,
            rebuilder=self.rebuilder1,
            kernels=self.rank1_kernels,
            report_provider=lambda: self.r1_rep,
        )
        self.transport = _FakeTransport(
            self.http_rep, self.detok_rep, [self.exec0, self.exec1]
        )
        self.coord = LiveUpdateCoordinator(
            source_tree=self.tree,
            differ=self.differ,
            transport=self.transport,
            kernels=self.coord_kernels,
            supervisor=self.supervisor,
            backend_capabilities=_CERTIFIED_BACKEND,
        )

    def test_quorum_rejects_empty_replies_and_gates_ingress_until_all_ranks_verify(
        self,
    ):
        d0 = self.tree.active_digest()

        # Empty reply list from transport on TEARDOWN_AND_SWAP must NEVER commit!
        self.transport.return_empty_on_steps = {WorkerStep.TEARDOWN_AND_SWAP}
        bad = self.coord.execute(
            phase=LiveUpdatePhase.COMMIT,
            base_digest=d0,
            files={"srt/models/qwen3.py": b"def forward(): return 2\n"},
        )
        self.assertFalse(bad.success)
        self.assertEqual(self.coord.status().updates_applied, 0)
        self.assertEqual(len(self.swapper0.events), 1)  # check_preconditions only!
        self.transport.return_empty_on_steps.clear()

        # Rank 1 failing verify_post_rebuild prevents Rank 0 from opening ingress prematurely!
        self.rebuilder0.events.clear()
        self.rebuilder1.fail_verify = True
        bad_verify = self.coord.execute(
            phase=LiveUpdatePhase.COMMIT,
            base_digest=d0,
            files={"srt/models/qwen3.py": b"def forward(): return 2\n"},
        )
        self.assertFalse(bad_verify.success)
        self.assertNotIn("resume_ingress", self.rebuilder0.events)
        self.rebuilder1.fail_verify = False

        # Out-of-order jump QUIESCE -> REBUILD on RankLiveUpdateExecutor is rejected!
        q = self.exec0.execute_step(tx_id="jump", step=WorkerStep.QUIESCE_PRE_RELEASE)
        self.assertTrue(q.ok)
        bad_jump = self.exec0.execute_step(
            tx_id="jump", step=WorkerStep.REBUILD_AND_VERIFY
        )
        self.assertFalse(bad_jump.ok)
        self.assertIn("Invalid step order", bad_jump.error or "")
        self.exec0.execute_step(tx_id="jump", step=WorkerStep.ABORT_PRE_RELEASE)

        # Rank without report_provider defaults to coverage_complete=False -> WARM_RESTART!
        unarmed = RankLiveUpdateExecutor(
            identity=self.r1_rep.identity,
            swapper=self.swapper1,
            rebuilder=self.rebuilder1,
            kernels=self.rank1_kernels,
            report_provider=None,
        )
        rep = unarmed.execute_step(tx_id="p", step=WorkerStep.REPORT_STAGES).report
        self.assertFalse(rep.coverage_complete)

        # LiveUpdateEventLoopRestart propagates out of executor and scheduler adapter!
        self.rebuilder0.raise_loop_bounce = True
        try:
            with self.assertRaises(LiveUpdateEventLoopRestart):
                handle_scheduler_live_update_step(
                    self.exec0,
                    LiveUpdateWorkerReqInput(
                        tx_id="b", step=WorkerStep.QUIESCE_PRE_RELEASE.value
                    ),
                )
        finally:
            self.rebuilder0.raise_loop_bounce = False

    def test_timeouts_and_split_brain_recovery_keep_exact_state(self):
        d0 = self.tree.active_digest()

        # Timeout on QUIESCE neither escapes execute() nor leaks staging!
        self.transport.timeout_on_steps = {WorkerStep.QUIESCE_PRE_RELEASE}
        r_tq = self.coord.execute(
            phase=LiveUpdatePhase.COMMIT,
            base_digest=d0,
            files={"srt/models/qwen3.py": b"def forward(): return 2\n"},
        )
        self.assertFalse(r_tq.success)
        self.assertEqual(self.tree.staged_count, 0)
        self.assertEqual(self.coord.status().state, EngineUpdateState.SERVING)
        self.transport.timeout_on_steps.clear()

        # Timeout on TEARDOWN_AND_SWAP + failed activate_revision -> stays UNHEALTHY even if supervisor succeeds!
        self.transport.timeout_on_steps = {WorkerStep.TEARDOWN_AND_SWAP}
        self.tree.fail_activate = True
        r_ts = self.coord.execute(
            phase=LiveUpdatePhase.COMMIT,
            base_digest=d0,
            files={"srt/models/qwen3.py": b"def forward(): return 2\n"},
        )
        self.assertFalse(r_ts.success)
        self.assertEqual(self.coord.status().state, EngineUpdateState.UNHEALTHY)
        self.transport.timeout_on_steps.clear()

        # Emergency restart restores pinned _last_good_digest (d0), NOT the failed candidate tree!
        self.tree.fail_activate = False
        rec = self.coord.execute(phase=LiveUpdatePhase.RESTART)
        self.assertTrue(rec.success)
        self.assertEqual(rec.tree_digest, d0)
        self.assertEqual(self.tree.active_digest(), d0)
        self.assertEqual(self.coord.status().state, EngineUpdateState.SERVING)

    def test_immutable_tx_id_and_participant_generation_guard(self):
        d0 = self.tree.active_digest()
        edit_a = {"srt/models/qwen3.py": b"def forward(): return 2\n"}
        edit_b = {"srt/models/qwen3.py": b"def forward(): return 99\n"}

        prep = self.coord.execute(
            phase=LiveUpdatePhase.PREPARE, base_digest=d0, files=edit_a
        )
        self.assertTrue(prep.success)

        # Bogus tx_id does NOT evict the valid prepared bundle!
        bad_id = self.coord.execute(
            phase=LiveUpdatePhase.COMMIT, base_digest=d0, tx_id="bogus-tx"
        )
        self.assertFalse(bad_id.success)

        # Different payload under valid tx_id is rejected WITHOUT evicting prepared bundle!
        mismatch = self.coord.execute(
            phase=LiveUpdatePhase.COMMIT,
            base_digest=d0,
            tx_id=prep.tx_id,
            files=edit_b,
        )
        self.assertFalse(mismatch.success)

        # Rank 1 changing generation (1 -> 2) invalidates prepared bundle!
        self.exec1._identity = ProcessIdentity(
            role=ProcessRole.SCHEDULER_RANK, rank=1, pid=203, generation=2
        )
        self.r1_rep = msgspec.structs.replace(
            self.r1_rep, identity=self.exec1._identity
        )
        gen_fail = self.coord.execute(
            phase=LiveUpdatePhase.COMMIT, base_digest=d0, tx_id=prep.tx_id
        )
        self.assertFalse(gen_fail.success)
        self.assertIn("participant identities changed", gen_fail.message)

    def test_kernel_first_commit_and_rollback_restores_baseline_on_both_ranks(self):
        d0 = self.tree.active_digest()

        # Wrong URI and extra target in prepare_builds are both rejected!
        self.coord_kernels.return_wrong_uri = True
        self.assertFalse(
            self.coord.execute(
                phase=LiveUpdatePhase.PREPARE,
                base_digest=d0,
                files={"kernels/decode.cuh": b"// v2\n"},
            ).success
        )
        self.coord_kernels.return_wrong_uri = False

        self.coord_kernels.return_extra_target = True
        self.assertFalse(
            self.coord.execute(
                phase=LiveUpdatePhase.PREPARE,
                base_digest=d0,
                files={"kernels/decode.cuh": b"// v2\n"},
            ).success
        )
        self.coord_kernels.return_extra_target = False

        # Valid prepare -> transient busy commit -> retry commit binds sha256-new-kernel on BOTH ranks!
        self.coord_kernels.events.clear()
        prep_ok = self.coord.execute(
            phase=LiveUpdatePhase.PREPARE,
            base_digest=d0,
            files={"kernels/decode.cuh": b"// v2\n"},
        )
        self.assertTrue(prep_ok.success)
        self.rebuilder0.busy_once = True
        self.assertFalse(
            self.coord.execute(
                phase=LiveUpdatePhase.COMMIT, base_digest=d0, tx_id=prep_ok.tx_id
            ).success
        )
        cmt_ok = self.coord.execute(
            phase=LiveUpdatePhase.COMMIT, base_digest=d0, tx_id=prep_ok.tx_id
        )
        self.assertTrue(cmt_ok.success)
        self.assertEqual(self.coord_kernels.events.count("prepare_builds"), 1)
        self.assertEqual(
            self.rank0_kernels.bound_digests["jit://decode_attn_fp16"],
            "sha256-new-kernel",
        )
        self.assertEqual(
            self.rank1_kernels.bound_digests["jit://decode_attn_fp16"],
            "sha256-new-kernel",
        )

        # Rollback restores sha256-baseline-v1 on BOTH ranks AND clears loaded_kernel_builds!
        rb_ok = self.coord.execute(phase=LiveUpdatePhase.ROLLBACK)
        self.assertTrue(rb_ok.success)
        self.assertEqual(
            self.rank0_kernels.bound_digests["jit://decode_attn_fp16"],
            "sha256-baseline-v1",
        )
        self.assertEqual(
            self.rank1_kernels.bound_digests["jit://decode_attn_fp16"],
            "sha256-baseline-v1",
        )
        self.assertEqual(self.coord.status().loaded_kernel_builds, {})

    def test_reverse_planned_rollback_target_restart_and_failed_rollback_recovery(self):
        d0 = self.tree.active_digest()
        c1 = self.coord.execute(
            phase=LiveUpdatePhase.COMMIT,
            base_digest=d0,
            files={"srt/models/qwen3.py": b"def forward(): return 2\n"},
        )
        self.assertTrue(c1.success)
        c2 = self.coord.execute(
            phase=LiveUpdatePhase.COMMIT,
            base_digest=c1.tree_digest,
            files={"srt/models/qwen3.py": b"def forward(): return 3\n"},
        )
        self.assertTrue(c2.success)

        # Failed rollback swap (c2 -> c1) recovers on c2 (_last_good_digest), NOT c1, and preserves history!
        self.swapper1.fail_apply = True
        rb_fail = self.coord.execute(phase=LiveUpdatePhase.ROLLBACK)
        self.assertFalse(rb_fail.success)
        self.assertEqual(self.tree.active_digest(), c2.tree_digest)
        self.assertEqual(self.coord.status().updates_applied, 2)
        self.swapper1.fail_apply = False

        # If HTTP newly observes Model.forward after commit, rollback reverse-plans FULL_RESTART!
        orig_http = self.transport.http_report
        self.transport.http_report = msgspec.structs.replace(
            orig_http,
            function_stages={
                "srt/models/qwen3.py::Model.forward": (StartupStage.SERVE,)
            },
        )
        rb_http = self.coord.execute(phase=LiveUpdatePhase.ROLLBACK)
        self.assertFalse(rb_http.success)
        self.assertEqual(rb_http.plan.process_action, ProcessAction.FULL_RESTART)
        self.transport.http_report = orig_http

        # Two clean rollbacks return to d0!
        self.assertTrue(self.coord.execute(phase=LiveUpdatePhase.ROLLBACK).success)
        self.assertTrue(self.coord.execute(phase=LiveUpdatePhase.ROLLBACK).success)
        self.assertEqual(self.tree.active_digest(), d0)
        self.assertEqual(self.coord.status().updates_applied, 0)

        # Both commit and rollback of LIVE_FORWARD flush KV cache on BOTH ranks!
        self.assertGreaterEqual(self.rebuilder0.events.count("flush_kv"), 4)
        self.assertGreaterEqual(self.rebuilder1.events.count("flush_kv"), 4)

        # Commit adding extra_helper.py -> rollback returns WARM_RESTART (wire-formattable!) -> restart(target_digest=d0)!
        self.differ.override_diff = SourceDiff(
            base_digest=d0,
            candidate_digest="",
            function_edits=(
                FunctionEdit(path="srt/models/qwen3.py", qualname="Model.forward"),
            ),
            added_functions=(
                AddedModuleFunction(
                    path="srt/models/extra_helper.py",
                    qualname="helper",
                    caller_keys=("srt/models/qwen3.py::Model.forward",),
                ),
            ),
            affected_files=("srt/models/qwen3.py", "srt/models/extra_helper.py"),
        )
        try:
            c_add = self.coord.execute(
                phase=LiveUpdatePhase.COMMIT,
                base_digest=d0,
                files={
                    "srt/models/qwen3.py": b"def forward(): return helper()\n",
                    "srt/models/extra_helper.py": b"def helper(): return 1\n",
                },
            )
        finally:
            self.differ.override_diff = None
        self.assertTrue(c_add.success)

        rb_del = self.coord.execute(phase=LiveUpdatePhase.ROLLBACK)
        self.assertFalse(rb_del.success)
        self.assertEqual(rb_del.plan.process_action, ProcessAction.WARM_RESTART)
        wire_rb = format_live_update_req_output(rb_del)
        self.assertEqual(wire_rb.process_action, "warm_restart")

        rs_d0 = self.coord.execute(phase=LiveUpdatePhase.RESTART, target_digest=d0)
        self.assertTrue(rs_d0.success)
        self.assertEqual(self.tree.active_digest(), d0)
        self.assertTrue(self.supervisor.restarts[-1][1].startswith("w1:"))
        self.assertTrue(self.supervisor.restarts[-1][2].startswith("f1:"))

    def test_tx_lock_sticky_weight_taint_and_vanished_ranks_recovery(self):
        d0 = self.tree.active_digest()
        # Simulate tx_lock held by an active update -> concurrent commit immediately refused!
        self.coord._tx_lock.acquire()
        try:
            busy = self.coord.execute(
                phase=LiveUpdatePhase.COMMIT,
                base_digest=d0,
                files={"srt/models/qwen3.py": b"def forward(): return 8\n"},
            )
            self.assertFalse(busy.success)
            self.assertIn("another update is in progress", busy.message)
        finally:
            self.coord._tx_lock.release()

        # Kernel commit + Python commit + failed rollback preserves updates_applied=2 & retryable rollback!
        prep_k = self.coord.execute(
            phase=LiveUpdatePhase.PREPARE,
            base_digest=d0,
            files={"kernels/decode.cuh": b"// v2\n"},
        )
        ck = self.coord.execute(
            phase=LiveUpdatePhase.COMMIT, base_digest=d0, tx_id=prep_k.tx_id
        )
        self.assertTrue(ck.success)
        cp = self.coord.execute(
            phase=LiveUpdatePhase.COMMIT,
            base_digest=ck.tree_digest,
            files={"srt/models/qwen3.py": b"def forward(): return 4\n"},
        )
        self.assertTrue(cp.success)
        self.assertEqual(self.coord.status().updates_applied, 2)

        self.swapper1.fail_apply = True
        self.assertFalse(self.coord.execute(phase=LiveUpdatePhase.ROLLBACK).success)
        self.swapper1.fail_apply = False
        self.assertEqual(self.coord.status().updates_applied, 2)
        self.assertTrue(self.coord.execute(phase=LiveUpdatePhase.ROLLBACK).success)
        self.assertTrue(self.coord.execute(phase=LiveUpdatePhase.ROLLBACK).success)
        self.assertEqual(self.coord.status().updates_applied, 0)

        # Timeout on destructive step marks weights tainted AND vanished ranks still trigger supervisor!
        self.transport.timeout_on_steps = {WorkerStep.TEARDOWN_AND_SWAP}
        self.supervisor.fail_recovery = True
        self.coord.execute(
            phase=LiveUpdatePhase.COMMIT,
            base_digest=d0,
            files={"srt/models/qwen3.py": b"def forward(): return 9\n"},
        )
        self.assertEqual(self.coord.status().state, EngineUpdateState.UNHEALTHY)
        self.transport.timeout_on_steps.clear()
        self.supervisor.fail_recovery = False

        # Explicit target_digest restart still forces reload_weights=True due to sticky _weights_tainted!
        rec = self.coord.execute(phase=LiveUpdatePhase.RESTART, target_digest=d0)
        self.assertTrue(rec.success)
        self.assertTrue(self.supervisor.restarts[-1][3])  # reload_weights == True!


if __name__ == "__main__":
    unittest.main()

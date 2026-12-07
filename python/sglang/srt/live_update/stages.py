# SPDX-License-Identifier: Apache-2.0
"""Forward stage teardown, rebuild, reset hooks, and outer-loop handoff (#55337 3.3, 3.4, 5.1)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Callable, Dict, List, Sequence

import msgspec

from sglang.srt.live_update.schema import StartupStage, WhenBusyPolicy


class BusyEngineError(RuntimeError):
    """Raised when the engine is busy and when_busy == REFUSE."""


class WeightStorageCorruptedError(RuntimeError):
    """Raised when post-rebuild checks detect shared weight storage mutation."""


class LiveUpdateEventLoopRestart(Exception):
    """Break out of the active Scheduler event loop to swap runtime code at the outer supervisor (#55337 5.1)."""


class BackendLiveCapabilities(msgspec.Struct, frozen=True, kw_only=True):
    """Certified live-update capabilities of an AttentionBackend implementation."""

    backend_name: str
    supports_graph_state_reset: bool = False
    supports_live_backend_rebuild: bool = False


class EventLoopSupervisorHandoff(ABC):
    """Out-of-loop bounce interface for Part 5 live runtime updates (#55337 5.1).

    Scheduler handlers run inside the active event-loop frame and therefore cannot
    replace that frame's code object synchronously. Part 5 arms an outer supervisor
    continuation, raises ``LiveUpdateEventLoopRestart`` to unwind the old frame,
    swaps code at the outer loop boundary, and reports ready from the new frame.
    """

    @abstractmethod
    def is_supported(self) -> bool:
        """Return True only when the outer Scheduler loop supervisor is active."""

    @abstractmethod
    def arm_outer_loop_bounce(
        self, *, tx_id: str, on_outer_boundary: Callable[[], None]
    ) -> None:
        """Register ``on_outer_boundary`` to run after ``LiveUpdateEventLoopRestart`` unwinds."""


class DerivedValueCheck(msgspec.Struct, frozen=True, kw_only=True):
    """Cross-layer init value derived from replaceable forward objects (e.g. FutureMap)."""

    name: str
    recompute: Callable[[], Any]
    current: Callable[[], Any]


class ResetHookRegistry:
    """Instance-scoped registry of memo resets and cross-layer derived-value checks."""

    def __init__(self) -> None:
        self._reset_hooks: Dict[str, Callable[[], None]] = {}
        self._derived_checks: Dict[str, DerivedValueCheck] = {}

    def register_reset_hook(self, name: str, fn: Callable[[], None]) -> None:
        if not name:
            raise ValueError("Reset hook name must be non-empty")
        self._reset_hooks[name] = fn

    def register_derived_check(
        self,
        name: str,
        *,
        recompute: Callable[[], Any],
        current: Callable[[], Any],
    ) -> None:
        if not name:
            raise ValueError("Derived check name must be non-empty")
        self._derived_checks[name] = DerivedValueCheck(
            name=name, recompute=recompute, current=current
        )

    def run_reset_hooks(self) -> None:
        for fn in self._reset_hooks.values():
            fn()

    def verify_derived_checks(self) -> List[str]:
        mismatches: List[str] = []
        for name, chk in self._derived_checks.items():
            expected_val = chk.recompute()
            actual_val = chk.current()
            if expected_val != actual_val:
                mismatches.append(
                    f"{name}: cached={actual_val!r} != recomputed={expected_val!r}"
                )
        return mismatches


class StageRebuilder(ABC):
    """Owns rank-local quiescence, graph/backend rebuild, and post-commit checks."""

    @abstractmethod
    def quiesce_and_sync_streams(
        self, *, when_busy: WhenBusyPolicy, deadline_s: float
    ) -> None:
        """Gate new work, drain or retract in-flight batches/overlap, and sync device streams.

        Raises ``BusyEngineError`` when ``when_busy == WhenBusyPolicy.REFUSE`` and work is active.
        """

    @abstractmethod
    def resume_ingress(self) -> None:
        """Re-open request admission gated by ``quiesce_and_sync_streams``. Idempotent."""

    @abstractmethod
    def capture_model_signature(self) -> bytes:
        """Lightweight signature of preserved nn.Module tree, scalar/Tensor attrs, and storage ptrs."""

    @abstractmethod
    def snapshot_replaceable_refs(self) -> Any:
        """Capture weak references to graph runners and backends scheduled for replacement."""

    @abstractmethod
    def invalidate_saved_graph_archive(self) -> None:
        """Mark any persistent Foundry CUDA graph archive stale before recapture (#55337 2.4)."""

    @abstractmethod
    def release_all_graphs_and_hooks(self, *, stages: Sequence[StartupStage]) -> None:
        """Remove owned forward hooks and release all enabled decode and prefill CUDA graphs."""

    @abstractmethod
    def flush_kv_cache(self) -> None:
        """Flush KV cache and radix tree entries produced by previous code."""

    @abstractmethod
    def rerun_stages(self, stages: Sequence[StartupStage]) -> None:
        """Re-run certified startup stages (backends, graphs) in collective order."""

    @abstractmethod
    def verify_post_rebuild(
        self,
        *,
        pre_signature: bytes,
        pre_refs: Any,
        stages: Sequence[StartupStage],
    ) -> None:
        """Verify weights unmoved, model signature clean, old weakrefs dead, and derived values equal.

        Raises ``WeightStorageCorruptedError`` if shared weight storage bytes or pointers were mutated.
        """

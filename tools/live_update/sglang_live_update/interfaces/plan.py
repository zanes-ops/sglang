from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Protocol

from .kernels import KernelFamily
from .source_tree import SourceTree

if TYPE_CHECKING:
    from sglang_live_update.messages.plan import FileChange, Plan
    from sglang_live_update.messages.recorder import StageRecord

    from sglang.srt.live_update.lifecycle import ProcessRole


class Planner(Protocol):
    """Plan against one process roster. A full identity includes PID and generation."""

    def plan(
        self,
        changes: Sequence[FileChange],
        records: Sequence[StageRecord],
        source_tree: SourceTree | None = None,
        kernels: Sequence[KernelFamily] = (),
        expected_processes: Sequence[
            tuple[ProcessRole, int] | tuple[ProcessRole, int, int, int]
        ] = (),
        weight_changed: bool = False,
        forward_changed: bool = False,
        backend_certified: bool = False,
        allow_live_runtime: bool = False,
        *,
        base_digest: str | None = None,
        capability_epoch: str | None = None,
        text_only: bool = False,
        infer_dormant: bool = False,
    ) -> Plan: ...

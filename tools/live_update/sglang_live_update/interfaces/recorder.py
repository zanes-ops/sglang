from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from sglang_live_update.messages.recorder import StageRecord


class Recorder(Protocol):
    """Read process-local evidence, preserving missing stages and observation gaps."""

    def snapshot(self) -> StageRecord | None: ...
    def serving_snapshot(self) -> StageRecord: ...
    def load_records(self, paths: Sequence[str | Path]) -> list[StageRecord]: ...
    def coverage_lost(self) -> bool: ...

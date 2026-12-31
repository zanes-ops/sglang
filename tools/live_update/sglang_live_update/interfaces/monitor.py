from __future__ import annotations

from collections.abc import Iterable
from contextlib import AbstractContextManager
from types import CodeType
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from sglang.srt.live_update.lifecycle import ProcessRole, Stage


class Monitor(Protocol):
    """Observe startup and warmup, then scope later observation to captures or edits."""

    def arm(self, out_dir: str) -> None: ...
    def bind_process(self, role: ProcessRole, rank: int = 0) -> None: ...
    def enter_serving(self) -> None: ...
    def finish_warmup(self) -> bool: ...
    def capture_scope(self, stage: Stage = ...) -> AbstractContextManager[None]: ...
    def watch_edits(
        self,
        changes: Iterable[tuple[CodeType, CodeType | Stage | None]],
        *,
        restore: bool = False,
    ) -> tuple[tuple[CodeType, CodeType | Stage | None], ...]: ...
    def disarm(self) -> None: ...

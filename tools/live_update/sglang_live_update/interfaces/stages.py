from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from sglang.srt.live_update.lifecycle import Stage


class StageResolver(Protocol):
    """Resolve a default only for symbols without observed stages."""

    def default_stage(self, path: str) -> Stage | None: ...
    def unobserved_stage(self, path: str, name: str) -> Stage | None: ...

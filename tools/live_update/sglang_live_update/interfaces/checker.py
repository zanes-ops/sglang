from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from sglang_live_update.messages.manager import LiveUpdateReply


class Checker(Protocol):
    """Preview the minimum action without publishing code or rebuilding resources."""

    def check(
        self,
        files: Mapping[str, str | None],
        deadline_s: float = 30.0,
        capability_epoch: str = "",
    ) -> LiveUpdateReply: ...

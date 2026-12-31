from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from sglang_live_update.messages.manager import LiveUpdateReply


class Reporter(Protocol):
    """Report the preview separately from evidence collected during a trial."""

    def report_plan(self, reply: LiveUpdateReply) -> None: ...
    def report_coverage(
        self,
        *,
        revision: str,
        target: str,
        expected_ranks: Sequence[int],
        observed_ranks: Sequence[int] | None,
    ) -> None:
        """A missing probe is unknown. An empty observation means zero hits."""
        ...

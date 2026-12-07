# SPDX-License-Identifier: Apache-2.0
"""In-place Python code-object swap and rollback contract (#55337 3.1)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Mapping

import msgspec

from sglang.srt.live_update.schema import SourceDiff


class SwapUndoHandle(msgspec.Struct, frozen=True, kw_only=True):
    """Opaque undo token restoring previous code objects, defaults, and bindings."""

    base_digest: str
    candidate_digest: str
    swapped_count: int = 0
    token: Any = None


class CodeSwapper(ABC):
    """Replaces function code objects in place while preserving function identity."""

    @abstractmethod
    def check_preconditions(self, diff: SourceDiff) -> None:
        """Verify no target frame is stuck on stack and import bindings are valid in this process."""

    @abstractmethod
    def apply(
        self,
        *,
        diff: SourceDiff,
        new_files: Mapping[str, bytes],
    ) -> SwapUndoHandle:
        """Apply ``diff`` atomically in the current process and return an undo handle.

        Implementations must unfreeze GC before scanning live FunctionType objects,
        verify old code objects match ``diff.base_digest`` and ``co_freevars``
        match in name and order, clear affected function memos, and restore any
        partial writes if an error occurs mid-apply.
        """

    @abstractmethod
    def rollback(self, handle: SwapUndoHandle) -> None:
        """Restore every function, default tuple, and module binding in ``handle``."""

    @abstractmethod
    def verify_loaded_code(
        self,
        *,
        diff: SourceDiff,
        new_files: Mapping[str, bytes],
    ) -> None:
        """Verify live function code objects equal normalized code compiled from ``new_files``."""

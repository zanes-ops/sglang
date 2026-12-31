from __future__ import annotations

from typing import Protocol


class KernelFamily(Protocol):
    """Planning only needs to identify the owner of a kernel source or header."""

    @property
    def family(self) -> str: ...
    def owns(self, path: str) -> bool: ...

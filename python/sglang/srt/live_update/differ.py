# SPDX-License-Identifier: Apache-2.0
"""Source-tree differ contract (#55337 1.4).

Classifies candidate edits into swappable Python function edits, candidate
plain-module import bindings, native kernel file edits, and anchored refusals.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Mapping, Sequence

from sglang.srt.live_update.schema import SourceDiff


class CodeDiffer(ABC):
    """Compares old and candidate source snapshots without importing candidate code."""

    @abstractmethod
    def diff(
        self,
        *,
        base_digest: str,
        candidate_digest: str,
        old_files: Mapping[str, bytes],
        new_files: Mapping[str, bytes],
        deleted_files: Sequence[str] = (),
    ) -> SourceDiff:
        """Classify differences between ``old_files`` and ``new_files``.

        Contract for implementations:
        - Match top-level and class-body definitions one-to-one by qualified name,
          kind, and sibling order; structural changes (class bases, struct/dataclass
          fields, module-level constants, added class methods, file deletions, opaque
          decorators including ``@triton.jit`` and ``@torch.compile``) emit a
          ``RefusalItem`` naming the exact file and symbol.
        - Compare matched functions via normalized compiled ``CodeType`` (ignoring
          line numbers and normalized pure-text docstrings) and immutable literal
          defaults; require ``old_code.co_freevars == new_code.co_freevars`` in both
          name and order, while allowing newly introduced ``co_cellvars`` for
          non-escaping local helper functions.
        - Escalate edits that introduce ``STORE_GLOBAL`` or unverified persistent
          mutations on ``self`` / reachable model state into ``refusals``.
        """


class AstBytecodeDiffer(CodeDiffer):
    """Default differ implementation placeholder for #55337 1.4."""

    def diff(
        self,
        *,
        base_digest: str,
        candidate_digest: str,
        old_files: Mapping[str, bytes],
        new_files: Mapping[str, bytes],
        deleted_files: Sequence[str] = (),
    ) -> SourceDiff:
        raise NotImplementedError(
            "AST + bytecode differ lands with sgl-project/sglang#55337 1.4"
        )

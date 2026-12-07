# SPDX-License-Identifier: Apache-2.0
"""Out-of-process native kernel builder and rank-side activation contracts (#55337 4.1, 4.2)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from typing import Any, Dict, Mapping, Sequence, Tuple

from sglang.srt.live_update.schema import KernelBuildArtifact, NativeFileEdit


def validate_prepared_kernel_builds(
    targets: Sequence[str],
    builds: Mapping[str, KernelBuildArtifact],
    *,
    allow_baseline: bool = False,
) -> None:
    """Ensure ``builds`` covers the exact ``targets`` set with valid URI-matched artifacts."""
    target_set = set(targets)
    if not target_set:
        raise ValueError("targets must not be empty when validating kernel builds")
    missing = sorted(target_set - set(builds))
    if missing:
        raise RuntimeError(
            f"Kernel builder omitted required target(s): {', '.join(missing)}"
        )
    extra = sorted(set(builds) - target_set)
    if extra:
        raise RuntimeError(
            f"Kernel builder returned unrequested target(s): {', '.join(extra)}"
        )
    for uri in sorted(target_set):
        art = builds[uri]
        if art.target_uri != uri:
            raise RuntimeError(
                f"KernelBuildArtifact target_uri mismatch for {uri!r}: got {art.target_uri!r}"
            )
        if not art.family or not art.binary_sha256 or not art.dep_digest:
            raise RuntimeError(f"Incomplete KernelBuildArtifact for {uri!r}: {art}")
        if art.is_baseline and not allow_baseline:
            raise RuntimeError(
                f"Prepared build for {uri!r} cannot set is_baseline=True"
            )
        if not art.is_baseline and not art.library_path:
            raise RuntimeError(
                f"Non-baseline KernelBuildArtifact missing library_path for {uri!r}"
            )


class KernelUpdateAdapter(ABC):
    """Resolves native header/source dependencies, builds out-of-process, and switches builds."""

    @abstractmethod
    def resolve_affected_targets(
        self, native_edits: Sequence[NativeFileEdit]
    ) -> Tuple[Tuple[str, ...], Tuple[str, ...], bool]:
        """Map changed native files to ``(buildable_uris, unmapped_paths, needs_backend_rebind)``."""

    @abstractmethod
    def snapshot_active_builds(
        self, targets: Sequence[str]
    ) -> Dict[str, KernelBuildArtifact]:
        """Return currently bound artifacts (including ``is_baseline=True`` defaults) for ``targets``."""

    @abstractmethod
    def prepare_builds(
        self,
        *,
        staging_id: str,
        targets: Sequence[str],
        deadline_s: float,
    ) -> Dict[str, KernelBuildArtifact]:
        """Compile ``targets`` in an isolated subprocess from the parent coordinator."""

    @abstractmethod
    def activate_builds(self, artifacts: Mapping[str, KernelBuildArtifact]) -> Any:
        """Rank-local: bind digest-named libraries or restore baseline dispatch, clearing memos."""

    @abstractmethod
    def rollback_builds(self, undo_token: Any) -> None:
        """Rank-local: restore previous kernel bindings if commit aborts before completion."""

    @abstractmethod
    def verify_active_builds(
        self, artifacts: Mapping[str, KernelBuildArtifact]
    ) -> None:
        """Rank-local: verify every target in ``artifacts`` dispatches to ``binary_sha256``."""

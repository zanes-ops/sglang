# SPDX-License-Identifier: Apache-2.0
"""Engine-owned source tree copy and deterministic producer digests (#55337 1.2, 2.3, 2.4)."""

from __future__ import annotations

import hashlib
import posixpath
from abc import ABC, abstractmethod
from typing import Dict, Iterable, Mapping, Optional, Sequence, Set, Tuple

DEFAULT_MAX_CANDIDATE_BYTES = 32 * 1024 * 1024


class StaleBaseDigestError(RuntimeError):
    """Raised when a request's base_digest does not match the active tree digest."""


class InvalidSourcePathError(ValueError):
    """Raised when a candidate path escapes the allowed source roots or exceeds caps."""


def validate_relative_path(raw_path: str) -> str:
    """Validate and return a canonical relative path inside the engine tree."""
    if not isinstance(raw_path, str) or not raw_path:
        raise InvalidSourcePathError("Candidate file path must be a non-empty string")
    if "\x00" in raw_path or "\\" in raw_path:
        raise InvalidSourcePathError(f"Forbidden character in path: {raw_path!r}")
    if raw_path.startswith("/"):
        raise InvalidSourcePathError(f"Absolute path is not allowed: {raw_path!r}")
    clean = posixpath.normpath(raw_path)
    if clean in (".", "..") or clean.startswith("../") or clean != raw_path:
        raise InvalidSourcePathError(
            f"Non-canonical or escaping relative path: {raw_path!r}"
        )
    return clean


def validate_candidate_files(
    files: Mapping[str, bytes],
    *,
    deleted_files: Sequence[str] = (),
    max_total_bytes: int = DEFAULT_MAX_CANDIDATE_BYTES,
) -> tuple[Dict[str, bytes], Tuple[str, ...]]:
    """Validate candidate writes and deletions before staging."""
    normalized: Dict[str, bytes] = {}
    total_bytes = 0
    for raw_path, content in files.items():
        clean = validate_relative_path(raw_path)
        if not isinstance(content, (bytes, bytearray, memoryview)):
            raise TypeError(f"Content for {raw_path!r} must be bytes-like")
        raw_bytes = bytes(content)
        total_bytes += len(raw_bytes)
        if total_bytes > max_total_bytes:
            raise InvalidSourcePathError(
                f"Candidate payload exceeds cap of {max_total_bytes} bytes"
            )
        normalized[clean] = raw_bytes

    deleted_set: Set[str] = set()
    for raw_del in deleted_files:
        clean_del = validate_relative_path(raw_del)
        if clean_del in normalized:
            raise InvalidSourcePathError(
                f"Path cannot be both written and deleted: {clean_del!r}"
            )
        deleted_set.add(clean_del)

    return normalized, tuple(sorted(deleted_set))


def digest_file_map(files: Mapping[str, bytes]) -> str:
    """Deterministic length-framed SHA-256 over a mapping of relative paths to bytes."""
    h = hashlib.sha256(b"sglang-live-update-tree:v1\n")
    for path in sorted(files):
        encoded_path = path.encode("utf-8")
        body = files[path]
        h.update(f"{len(encoded_path)}:".encode("ascii"))
        h.update(encoded_path)
        h.update(f":{len(body)}:".encode("ascii"))
        h.update(body)
        h.update(b"\n")
    return h.hexdigest()


class SourceTreeStore(ABC):
    """Manages immutable engine-owned source revisions and staged candidates."""

    @abstractmethod
    def active_digest(self) -> str:
        """Digest of the currently active committed source tree."""

    @abstractmethod
    def has_revision(self, digest: str) -> bool:
        """True if ``digest`` is retained as an addressable revision snapshot."""

    @abstractmethod
    def read_revision_files(
        self, digest: str, paths: Optional[Iterable[str]] = None
    ) -> Dict[str, bytes]:
        """Read files from retained revision ``digest`` (all files when ``paths`` is None)."""

    @abstractmethod
    def stage_candidate(
        self,
        *,
        base_digest: str,
        files: Mapping[str, bytes],
        deleted_files: Sequence[str] = (),
    ) -> tuple[str, str]:
        """Stage validated writes and deletions against ``base_digest``.

        Raises ``StaleBaseDigestError`` if ``base_digest != self.active_digest()``.
        Returns ``(candidate_digest, staging_id)`` without mutating the active tree.
        """

    @abstractmethod
    def compute_weight_code_digest(self, *, staging_id: Optional[str] = None) -> str:
        """Deterministic digest over the declared weight-production boundary (#55337 2.3)."""

    @abstractmethod
    def compute_forward_code_digest(self, *, staging_id: Optional[str] = None) -> str:
        """Deterministic digest over forward, backend, and kernel build inputs (#55337 2.4)."""

    @abstractmethod
    def promote_staged(
        self,
        *,
        expected_base_digest: str,
        staging_id: str,
        expected_candidate_digest: str,
    ) -> str:
        """Atomically advance the active revision from ``expected_base_digest`` to ``staging_id``."""

    @abstractmethod
    def discard_staged(self, *, staging_id: str) -> None:
        """Remove a staged candidate without touching the active tree. Idempotent."""

    @abstractmethod
    def activate_revision(self, digest: str) -> str:
        """Atomically point the active engine tree back to retained revision ``digest``."""

"""Select an isolated local import tree before any engine code runs."""

from __future__ import annotations

import atexit
import logging
import os
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Optional

from sglang.srt.live_update.source_tree import SourceTree

logger = logging.getLogger(__name__)

_ROOT = "SGLANG_LIVE_UPDATE_PKG_ROOT"
_RECORDS = "SGLANG_LIVE_UPDATE_RECORD_DIR"
_MIN_LOCAL_FREE_BYTES = 512 * 1024 * 1024
_LOCAL_FALLBACKS = ("/tmp", "/dev/shm")
_NETWORK_FS = frozenset({
    "afs", "beegfs", "ceph", "cifs", "fuse.gcsfuse", "fuse.s3fs", "fuse.sshfs",
    "glusterfs", "gpfs", "lustre", "nfs", "nfs4", "panfs", "smb3", "wekafs",
})


def _fs_type_for_path(path: Path, mounts_path: str = "/proc/mounts") -> Optional[str]:
    try:
        target = str(path.resolve())
        best_len, best_fs = -1, None
        with open(mounts_path, "r", encoding="utf-8", errors="replace") as f:
            for line in f:
                parts = line.split()
                if len(parts) < 3:
                    continue
                mp = parts[1].replace("\\040", " ").replace("\\011", "\t").replace("\\012", "\n").replace("\\134", "\\")
                if target == mp or mp == "/" or target.startswith(mp.rstrip("/") + "/"):
                    if len(mp) >= best_len:
                        best_len, best_fs = len(mp), parts[2].lower()
        return best_fs
    except OSError:
        return None


def _is_usable_local_dir(path: Path, *, mounts_path: str = "/proc/mounts") -> bool:
    if not path.is_dir() or not os.access(path, os.W_OK | os.X_OK):
        return False
    if _fs_type_for_path(path, mounts_path=mounts_path) in _NETWORK_FS:
        return False
    st_noexec = getattr(os, "ST_NOEXEC", 0)
    try:
        if st_noexec and (os.statvfs(path).f_flag & st_noexec):
            return False
        return shutil.disk_usage(path).free >= _MIN_LOCAL_FREE_BYTES
    except OSError:
        return False


def _select_work_parent(*, mounts_path: str = "/proc/mounts", log_fallback: bool = False) -> Path:
    default = Path(tempfile.gettempdir()).resolve()
    fstype = _fs_type_for_path(default, mounts_path=mounts_path)
    if fstype not in _NETWORK_FS:
        return default
    for cand_str in _LOCAL_FALLBACKS:
        cand = Path(cand_str)
        if _is_usable_local_dir(cand, mounts_path=mounts_path):
            chosen = cand.resolve()
            if log_fallback:
                logger.warning(
                    "Live update: TMPDIR %s is on network fs (%s); using local %s for isolated tree",
                    default, fstype, chosen,
                )
            return chosen
    return default


def _validate_isolated_env(root: Path) -> Path:
    work = root.parent
    allowed = {Path(tempfile.gettempdir()).resolve(), *(Path(p).resolve() for p in _LOCAL_FALLBACKS)}
    if (
        str(root) != os.environ.get(_ROOT)
        or not work.name.startswith("sglang-live-")
        or work.parent not in allowed
        or work.stat().st_uid != os.getuid()
        or work.stat().st_mode & 0o077
        or str(work / "records") != os.environ.get(_RECORDS)
    ):
        raise RuntimeError("Unexpected live-update source tree or record directory")
    return work


def launch_from_copy(argv: list[str]) -> None:
    root = Path(__file__).resolve().parents[2]
    if _ROOT in os.environ or _RECORDS in os.environ:
        from sglang.srt.live_update import recorder

        _validate_isolated_env(root)
        if recorder.snapshot() is None:
            raise RuntimeError("Live update recorder was not armed before launch")
        return

    work_parent = _select_work_parent(log_fallback=True)
    with tempfile.TemporaryDirectory(prefix="sglang-live-", dir=str(work_parent)) as workdir:
        work = Path(workdir).resolve()
        if work.is_relative_to(root):
            raise ValueError("Live update requires a temporary directory outside sglang")
        tree = SourceTree.copy_from(root, work / "sglang")
        (work / "records").mkdir(mode=0o700)
        env = os.environ.copy()
        env[_ROOT] = tree.root
        env[_RECORDS] = str(work / "records")
        env["SGLANG_LIVE_UPDATE_GEN"] = "0"
        env["SGLANG_LIVE_UPDATE_WEIGHT_GEN"] = ""
        env.pop("SGLANG_LIVE_UPDATE_RANK", None)
        env["SGLANG_KILLPG_ON_SCHEDULER_EXCEPTION"] = "0"
        env["PYTHONPATH"] = os.pathsep.join(
            [str(work), *filter(None, env.get("PYTHONPATH", "").split(os.pathsep))]
        )
        (work / ".owner").write_text(str(os.getpid()))
        os.execve(sys.executable, [sys.executable, "-P", "-m", "sglang.launch_server", *argv], env)


def arm_from_copy() -> None:
    from sglang.srt.live_update import recorder

    root = Path(__file__).resolve().parents[2]
    work = _validate_isolated_env(root)
    if (work / ".owner").read_text() == str(os.getpid()):
        atexit.register(shutil.rmtree, work, ignore_errors=True)
    recorder.arm(str(work / "records"))

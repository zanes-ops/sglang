"""Recreate the exact release inputs from the benchmark branch's Git history."""

import argparse
import hashlib
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path

from bench.verify_release import RELEASE, release_archive

ROOT = Path(__file__).resolve().parent
ARCHIVE_PATHS = (
    "python/sglang",
    "test/registered/unit/live_update",
    "test/registered/unit/model_loader",
    ".agents/skills/kernel-organization/scripts/registry_snapshot.py",
)


def materialize(destination):
    if destination.exists():
        return release_archive(destination)
    destination.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        target = Path(tmp) / "both.tgz"
        with target.open("wb") as f:
            subprocess.run(
                [
                    "git",
                    "-C",
                    str(ROOT.parents[1]),
                    "archive",
                    "--format=tar.gz",
                    RELEASE,
                    *ARCHIVE_PATHS,
                ],
                stdout=f,
                check=True,
            )
        release_archive(target)
        target.replace(destination)
    return destination


def unpack(stage, archive, *, plugin, original=False):
    name = "plugin-inputs.zip" if plugin else "trial-inputs.zip"
    with zipfile.ZipFile(ROOT / "evidence" / name) as z:
        z.extractall(stage)
    shutil.copyfile(archive, stage / "both.tgz")
    if plugin:
        # Public launcher uses BENCH_SYSTEM_ROOT without a machine-specific default.
        original_checks = stage / "SHA256SUMS"
        lines = original_checks.read_text().splitlines(keepends=True)
        if original:
            shutil.copyfile(original_checks, stage / "MEASURED_SHA256SUMS")
        public_digest = hashlib.sha256((stage / "gpu.sh").read_bytes()).hexdigest()
        original_checks.write_text(
            "".join(
                public_digest + "  gpu.sh\n" if row.endswith("  gpu.sh\n") else row
                for row in lines
            )
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--plugin-dir", type=Path, help="Also stage an empty plugin trial directory"
    )
    args = parser.parse_args()
    archive = materialize(ROOT / "release/both.tgz")
    print(archive)
    if args.plugin_dir:
        if args.plugin_dir.exists() and any(args.plugin_dir.iterdir()):
            parser.error("use a fresh plugin directory")
        (args.plugin_dir / "results").mkdir(parents=True)
        unpack(args.plugin_dir, archive, plugin=True)


if __name__ == "__main__":
    main()

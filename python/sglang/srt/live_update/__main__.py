# SPDX-License-Identifier: Apache-2.0
"""Command-line entry point for sglang.srt.live_update (#55337)."""

from __future__ import annotations

import argparse
import sys
from typing import Sequence

from sglang.srt.live_update.recorder import STAGE_MARKERS
from sglang.srt.live_update.table_check import verify_stage_markers


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m sglang.srt.live_update",
        description="Inspect SGLang live-update startup stage markers (control client commands pending #55337 1.6).",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("stages", help="Print the canonical startup stage marker table.")
    sub.add_parser(
        "verify-stages",
        help="Verify STAGE_MARKERS and post-capture steps against the source tree.",
    )
    for cmd in ("status", "check", "prepare", "commit", "rollback", "restart"):
        p = sub.add_parser(
            cmd,
            help=f"(Reserved for #55337 1.6) Send {cmd!r} to a live-update server.",
        )
        p.add_argument("--url", default="http://127.0.0.1:30000", help="Server URL.")
        p.add_argument("--admin-key", default="", help="Admin API key.")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.command == "stages":
        for spec in STAGE_MARKERS:
            kind = "nested" if spec.nested else "sequential"
            print(f"{spec.stage:<14} {kind:<11} {spec.rel_path}::{spec.qualname}")
        return 0
    if args.command == "verify-stages":
        errors = verify_stage_markers()
        if errors:
            for err in errors:
                print(f"ERROR: {err}", file=sys.stderr)
            return 1
        print("OK: all stage markers and post-capture steps match source.")
        return 0
    raise NotImplementedError(
        f"CLI client command {args.command!r} lands with sgl-project/sglang#55337 1.6"
    )


if __name__ == "__main__":
    raise SystemExit(main())

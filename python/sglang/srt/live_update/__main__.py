"""Minimal CLI for /live_update HTTP phases and static stage_checks."""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Optional


def _load_files_arg(items: list[str], delete_items: list[str]) -> dict[str, Optional[str]]:
    out: dict[str, Optional[str]] = {}
    for spec in items:
        rel, sep, disk_path = spec.partition("=")
        p = Path(disk_path if sep else rel)
        out[rel] = p.read_text(encoding="utf-8")
    for rel in delete_items:
        out[rel] = None
    return out


def main(argv: Optional[list[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m sglang.srt.live_update")
    ap.add_argument("phase", choices=["status", "capabilities", "check", "prepare", "commit", "rollback", "restart", "stage-checks"])
    ap.add_argument("--url", default="http://127.0.0.1:30000")
    ap.add_argument("--api-key", default=os.environ.get("SGLANG_ADMIN_API_KEY", ""))
    ap.add_argument("--base-digest", default="")
    ap.add_argument("--target-digest", default="")
    ap.add_argument("--tx-id", default="")
    ap.add_argument("--file", action="append", default=[], help="rel_path=disk_path or rel_path")
    ap.add_argument("--delete", action="append", default=[], help="rel_path to delete")
    ap.add_argument("--deadline-s", type=float, default=120.0)
    ap.add_argument("--force-reload-weights", action="store_true")
    ap.add_argument("--allow-fallback", action="store_true")
    args = ap.parse_args(argv)

    if args.phase == "stage-checks":
        from sglang.srt.live_update.stage_checks import check_stage_markers

        errs = check_stage_markers()
        print(json.dumps({"ok": not errs, "errors": list(errs)}, indent=2))
        return 0 if not errs else 1

    payload = {
        "phase": args.phase,
        "base_digest": args.base_digest,
        "target_digest": args.target_digest,
        "tx_id": args.tx_id,
        "deadline_s": args.deadline_s,
        "force_reload_weights": args.force_reload_weights,
        "allow_fallback": args.allow_fallback,
    }
    if args.file or args.delete:
        payload["files"] = _load_files_arg(args.file, args.delete)

    headers = {"Content-Type": "application/json"}
    if args.api_key:
        headers["Authorization"] = f"Bearer {args.api_key}"
    req = urllib.request.Request(
        f"{args.url.rstrip('/')}/live_update",
        data=json.dumps(payload).encode("utf-8"),
        headers=headers,
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=args.deadline_s + 15.0) as resp:
            sys.stdout.write(resp.read().decode("utf-8") + "\n")
            return 0
    except urllib.error.HTTPError as exc:
        sys.stdout.write(exc.read().decode("utf-8", errors="replace") + "\n")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

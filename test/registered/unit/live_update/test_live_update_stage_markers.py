"""Check live-update stage markers against the actual SGLang startup code."""

import ast
import difflib
import re
import unittest
from pathlib import Path

from sglang.srt.live_update import stage_checks
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_ROOT = Path(stage_checks.__file__).resolve().parents[2]
_ROUTE = re.compile(
    r"\b(hook_custom_types|KvMetrics|kv_metrics|send_metrics_from_scheduler|metrics_ipc_name)\b"
)


def _ipc_routes(root):
    # Include registrations in optional modules that this CPU job never imports.
    # KvMetrics is the only reviewed extension with a separate receiver.
    for path in sorted((root / "srt").rglob("*.py")):
        source = path.read_text(encoding="utf-8")
        if not _ROUTE.search(source):
            continue
        tree = ast.parse(source)
        # Keep the callee and the channel wiring, not unrelated port options.
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and any(
                kw.arg in {"metrics_ipc_name", "send_metrics_from_scheduler"}
                for kw in node.keywords
            ):
                node.keywords = [
                    kw for kw in node.keywords if _ROUTE.search(ast.unparse(kw))
                ]
        for line in ast.unparse(tree).splitlines():
            if _ROUTE.search(line):
                yield f"{path.relative_to(root)} {line.strip()}"


def _assert_reviewed(name, actual, reason):
    expected = Path(__file__).with_name(name).read_text(encoding="utf-8")
    if isinstance(actual, ast.AST):
        # Python patch releases can format the same f-string differently.
        expected = ast.unparse(ast.parse(expected))
        actual = ast.unparse(actual)
    diff = difflib.unified_diff(
        expected.splitlines(), actual.splitlines(), "reviewed", "current", lineterm=""
    )
    changes = "\n".join(diff)
    if changes:
        raise AssertionError(f"{reason} Review before updating {name}.\n{changes}")


class TestLiveUpdateStageMarkers(CustomTestCase):
    def test_stage_markers_match_source_tree(self):
        self.assertEqual(stage_checks.check_stage_markers(), ())

    def test_worker_startup_matches_replay_contract(self):
        path, name = stage_checks.WORKER_MARKER
        source = (_ROOT / path).read_text(encoding="utf-8")
        method = stage_checks._collect_qualnames(ast.parse(source))[name]
        _assert_reviewed(
            "reviewed_worker_startup.txt",
            method,
            f"{path}::{name} changed. Check recapture, rollback and persistent state.",
        )

    def test_ipc_registrations_and_auxiliary_socket(self):
        _assert_reviewed(
            "reviewed_ipc_routes.txt",
            "\n".join(_ipc_routes(_ROOT)),
            "Unreviewed IPC registration or metrics route. Verify the actual receiver.",
        )


if __name__ == "__main__":
    unittest.main()

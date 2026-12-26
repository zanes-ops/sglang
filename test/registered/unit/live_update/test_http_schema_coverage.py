"""Verify the planner against the records SGLang actually registers."""

import ast
import dataclasses
import inspect
import tempfile
import unittest
from pathlib import Path
from typing import Annotated, get_args, get_origin, get_type_hints

import msgspec
from sglang.srt.live_update.contracts import HTTP_SCHEMA_ROOTS, Ownership, ownership
from sglang.srt.live_update.plan import FileChange, evaluate_apply_policy, plan
from sglang.srt.live_update.recorder import ProcessRole, StageRecord
from sglang.srt.live_update.source_tree import SourceTree
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=30, suite="base-a-test-cpu")


def _records(roots):
    """Follow actual Python types, including aliases and resolved forward refs."""
    pending = list(roots)
    seen = set()
    while pending:
        cls = pending.pop()
        origin = get_origin(cls)
        if origin is not None:
            args = get_args(cls)
            pending.extend(args[:1] if origin is Annotated else args)
            pending.append(origin)
            continue
        if (
            not isinstance(cls, type)
            or cls in seen
            or not cls.__module__.startswith("sglang.")
        ):
            continue
        seen.add(cls)
        if issubclass(cls, msgspec.Struct):
            pending.extend(field.type for field in msgspec.structs.fields(cls))
        elif dataclasses.is_dataclass(cls) or (
            issubclass(cls, tuple) and hasattr(cls, "_fields")
        ):
            pending.extend(get_type_hints(cls).values())
        else:
            continue
        pending.extend(cls.__bases__)
        yield cls


def _add_field(source, name):
    tree = ast.parse(source)
    matches = [
        n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == name
    ]
    if len(matches) != 1:
        raise AssertionError(f"Cannot probe generated or ambiguous record {name}")
    matches[0].body += ast.parse("live_update_ci_field: int = 0").body
    return ast.unparse(tree)


class TestHttpSchemaCoverage(CustomTestCase):
    def test_registered_records_require_external_restart(self):
        from sglang.srt import server_args
        from sglang.srt.managers import io_struct
        from sglang.srt.managers.scheduler_components.kv_events_publisher import (
            KvMetrics,
        )

        root = Path(inspect.getfile(SourceTree)).resolve().parents[2]
        for owner in (io_struct.BaseReq, server_args):
            path = Path(inspect.getfile(owner)).resolve().relative_to(root).as_posix()
            self.assertTrue(
                path.startswith(HTTP_SCHEMA_ROOTS), f"Untracked HTTP root: {path}"
            )
        inputs = [
            *io_struct._struct_types,
            *io_struct._TIME_STATS_TYPES.values(),
            *io_struct._WRAPPER_RECORD_TYPES,
        ]
        ipc = set(_records(inputs))
        namespaces = server_args.ServerArgs._NAMESPACES
        config = set(_records(namespaces))
        retained = ipc | config
        # Exercise optional registrations even in a fresh test interpreter.
        # Only the separately checked metrics socket may use worker restart.
        registered = set(io_struct._all_types) - set(io_struct._primitive_types)
        extensions = set(_records(registered)) - retained
        self.assertIn(KvMetrics, registered)
        unknown = (
            (registered - retained - extensions)
            | (set(inputs) - ipc)
            | (set(namespaces) - config)
        )
        self.assertFalse(
            unknown,
            f"Unclassified IPC or argument records: {unknown!r}. Identify their owner and restart scope.",
        )
        self.assertIn(io_struct.BaseReq, ipc)
        self.assertTrue(config, "Missing startup configuration records")
        records = [
            StageRecord(pid=i, role=role, coverage_complete=True)
            for i, role in enumerate((ProcessRole.HTTP, ProcessRole.RANK), 1)
        ]
        with tempfile.TemporaryDirectory() as folder:
            tree = SourceTree.copy_from(root, Path(folder) / "sglang")
            tested = 0
            for cls in sorted(
                retained | extensions, key=lambda c: (c.__module__, c.__qualname__)
            ):
                path = Path(inspect.getfile(cls)).resolve().relative_to(root).as_posix()
                # Directly protected files already require replacing HTTP.
                if ownership(path) == Ownership.PARENT_OWNED:
                    continue
                tested += 1
                with self.subTest(path=path, record=cls.__qualname__):
                    old = tree.read(path)
                    new = _add_field(old, cls.__name__)
                    change = FileChange(path=path, old=old, new=new)
                    result = plan([change], records, tree)
                    decision = evaluate_apply_policy(result, allow_fallback=True)
                    actions = {"external_cold_start"}
                    if cls is KvMetrics and cls in extensions:
                        actions.add("restart")
                    self.assertIn(
                        decision.action,
                        actions,
                        f"Unsafe restart scope for {path}::{cls.__qualname__}. "
                        "Protect the HTTP schema or verify the separate receiver.",
                    )
                    if decision.action == "external_cold_start":
                        self.assertFalse(decision.allowed)
            print(
                f"IPC {len(ipc)}, config {len(config)}, extensions {len(extensions)}, "
                f"external record probes {tested}"
            )


if __name__ == "__main__":
    unittest.main()

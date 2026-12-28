"""Attach startup stage markers at import time without modifying source files.

Only STAGE_MARKERS (the ~15 startup/capture lifecycle boundaries) are wrapped;
individual model/layer/runtime functions need zero registration or allowlisting.
"""

from __future__ import annotations

import ast
import sys
from collections import defaultdict
from importlib.machinery import PathFinder, SourceFileLoader
from pathlib import Path

from sglang.srt.live_update.differ import _functions
from sglang.srt.live_update.recorder import STAGE_MARKERS


def _declarations():
    by_path = defaultdict(dict)
    for (path, name), stage in STAGE_MARKERS.items():
        by_path[path][name] = f"record_stage(Stage.{stage.name})"
    return dict(by_path)


_DECLARATIONS = _declarations()
MODULES = {"sglang." + path[:-3].replace("/", "."): path for path in _DECLARATIONS}


def bind(tree: ast.Module, path: str = ""):
    """Attach stage-marker decorators in AST. Fails fast if an upstream symbol moves."""
    specs = _DECLARATIONS.get(path, {})
    missing = set(specs)
    defs = {}
    for name, node in _functions(tree):
        pattern = name
        if name not in specs and "." in name:
            pattern = "*." + name.rpartition(".")[2]
        if pattern in specs:
            if name in defs or not isinstance(node, ast.FunctionDef):
                raise ImportError(
                    f"Ambiguous or async stage marker target: {path}::{name}"
                )
            expr = ast.parse(specs[pattern], mode="eval").body
            node.decorator_list.append(ast.increment_lineno(expr, node.lineno - 1))
            missing.discard(pattern)
        defs[name] = node
    if missing:
        raise ImportError(f"Missing stage marker targets in {path}: {sorted(missing)}")
    return defs


class _ScopedLoader(SourceFileLoader):
    def get_code(self, fullname):
        tree = ast.parse(self.get_data(self.path), filename=self.path)
        bind(tree, MODULES[fullname])
        pos = next(
            i
            for i, n in enumerate(tree.body)
            if isinstance(n, (ast.ClassDef, ast.FunctionDef))
        )
        statement = "from sglang.srt.live_update.recorder import Stage, record_stage"
        tree.body.insert(pos, ast.parse(statement).body[0])
        return compile(tree, self.path, "exec", dont_inherit=True)


class _ScopedFinder:
    def __init__(self, root: Path):
        self.root = root

    def find_spec(self, fullname, path, target=None):
        rel = MODULES.get(fullname)
        if rel is None:
            return None
        spec = PathFinder.find_spec(fullname, path, target)
        if not spec or spec.origin != str(self.root / rel):
            raise ImportError(f"Unexpected live update source for {fullname}")
        spec.loader = _ScopedLoader(fullname, spec.origin)
        return spec


def install(root: Path):
    if early := MODULES.keys() & sys.modules.keys():
        raise RuntimeError(f"Stage marker targets already imported: {sorted(early)}")
    sys.meta_path.insert(0, _ScopedFinder(root))

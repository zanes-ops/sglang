"""Reverse lookups rooted at changed symbols, in both source revisions."""

from __future__ import annotations

import ast
import re
from collections import defaultdict
from functools import lru_cache

from sglang.srt.live_update.contracts import WORKER_REGIONS, Ownership, ownership
from sglang.srt.live_update.source_tree import (
    NATIVE,
    WEIGHT_PRODUCER_PREFIXES,
    _absolute,
    _imports,
    _module,
    import_bindings,
    native_keys,
)

_WEIGHT = re.compile(
    r"load_weights|weight_loader|post_load_weights|_after_loading|load_model|process_weights|create_weights|"
    r"prepare_weights|pack_weight|params_mapping|shard_offset|_compute_inv_freq|expert_id|"
    r"unquantized_gemm_shapes|^_?load_.*(weight|expert|ckpt|shard)"
)
_REGISTRY = {"EntryClass", "ModelRegistry", "register_model"}
INIT = "<initialization>"


@lru_cache(maxsize=32768)
def producer(path, name="", file_change=False):
    model = path.startswith("srt/models/")
    if name:
        leaf = name.rsplit(".", 1)[-1]
        if model and (
            leaf in _REGISTRY
            or leaf == "prepare_loop"
            or re.search(r"(weight|param)s?_map|packed_modules_mapping", leaf.lower())
        ):
            return True
        return leaf == "GPU_MEMORY_TYPE_WEIGHTS" or bool(_WEIGHT.search(leaf))
    if path.endswith(NATIVE) and (
        "/quantization/" in path or re.search(r"(^|[_/])weights?[_.]", path.lower())
    ):
        return True
    if file_change and model and "/kernels/" not in path:
        return True
    return (
        path.startswith(WEIGHT_PRODUCER_PREFIXES)
        or path.endswith("_weight_loader.py")
        or path == "srt/models/registry.py"
    )


def _runtime(node):
    yield node
    if isinstance(node, ast.If) and _ref(node.test, "") in {
        "TYPE_CHECKING",
        "typing.TYPE_CHECKING",
    }:
        for child in node.orelse:
            yield from _runtime(child)
        return
    process = isinstance(node, ast.Call) and (_ref(node.func, "") or "").endswith("Process")
    for child in ast.iter_child_nodes(node):
        if not (process and isinstance(child, ast.keyword) and child.arg == "target"):
            yield from _runtime(child)


def _ref(n, prefix):
    if isinstance(n, ast.Name):
        return n.id
    if isinstance(n, ast.Attribute):
        if isinstance(n.value, ast.Name) and n.value.id in ("self", "cls"):
            return prefix + n.attr
        base = n.value.func if isinstance(n.value, ast.Call) else n.value
        if r := _ref(base, prefix):
            return r + "." + n.attr
    if (
        isinstance(n, ast.JoinedStr)
        and n.values
        and isinstance(n.values[-1], ast.Constant)
        and n.values[-1].value.endswith(NATIVE)
    ):
        return ast.unparse(n)[2:-1]
    if isinstance(n, ast.Constant) and isinstance(n.value, str) and n.value.endswith(NATIVE):
        return n.value


class _Facts:
    """Only value flow, calls and import aliases are relevant to resource owners."""

    def __init__(self, source):
        self.imports = []
        self.edges = defaultdict(set)
        self.bindings = set()
        self.classes = set()
        self.tuples = set()
        try:
            root = ast.parse(source)
        except (ValueError, SyntaxError):
            return
        self.visit(root.body)

    def _branch(self, n, prefix):
        if isinstance(n, ast.If):
            if _ref(n.test, "") not in {"TYPE_CHECKING", "typing.TYPE_CHECKING"}:
                self.link([n.test], INIT, prefix)
                self.visit(n.body, prefix)
            self.visit(n.orelse, prefix)
        else:
            for block in [n.body, n.orelse, n.finalbody, *(h.body for h in n.handlers)]:
                self.visit(block, prefix)

    def visit(self, body, prefix=""):
        for n in body:
            if isinstance(n, (ast.If, ast.Try)):
                self._branch(n, prefix)
                continue
            if isinstance(n, ast.ClassDef):
                self.classes.add(n.name)
                if any(_ref(b, "") in ("NamedTuple", "typing.NamedTuple") for b in n.bases):
                    self.tuples.add(n.name)
                exprs = [*n.decorator_list, *n.keywords, *n.bases]
                self.bindings.add((n.name, tuple(map(ast.dump, exprs))))
                for d in n.decorator_list:
                    if isinstance(d, ast.Call) and _ref(d.func, "") in _REGISTRY:
                        self.bindings.add(("register_model", ast.dump(d)))
                self.visit(n.body, n.name + ".")
            elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
                self.link(n.body, prefix + n.name, prefix)
                defaults = (*n.args.defaults, *n.args.kw_defaults)
                exprs = n.decorator_list + [
                    d for d in defaults if d and not isinstance(d, (ast.Name, ast.Attribute))
                ]
            else:
                exprs = [n]
                for key, mod, attr in import_bindings(n):
                    self.bindings.add((prefix + key, (mod, attr)))
                if not isinstance(n, (ast.Import, ast.ImportFrom)):
                    value = ast.dump(n)
                    for target in _runtime(n):
                        if isinstance(target, ast.Name) and (
                            isinstance(target.ctx, ast.Store) or target.id in _REGISTRY
                        ):
                            self.bindings.add((prefix + target.id, value))
            self.link(exprs, INIT, prefix)

    def _assignment(self, n, owner, prefix, saved):
        # A saved callable only runs when the alias is called.
        if isinstance(n.value, (ast.Name, ast.Attribute)):
            saved.add(n.value)
        if owner == INIT or n.value in saved:
            refs = {_ref(arg, prefix) for arg in _runtime(n.value)}
            for t in n.targets if isinstance(n, ast.Assign) else [n.target]:
                if owner != INIT and not isinstance(t, ast.Attribute):
                    continue
                if target := _ref(t, prefix):
                    for src in refs - {None}:
                        self.edges[src].add(prefix + target if owner == INIT else target)

    def _call(self, n, callee, owner, saved):
        leaf = callee.rsplit(".", 1)[-1]
        if leaf[:1].isupper() and (owner == INIT or _WEIGHT.search(owner)):
            self.edges[callee + ".__init__"].add(owner)
        if callee in {"torch.compiler.disable", "functools.partial", "partial"}:
            saved.update(n.args[:1])
        if callee in self.tuples:  # Constructing a dispatch record saves callbacks.
            for arg in [*n.args, *(kw.value for kw in n.keywords)]:
                values = (arg.body, arg.orelse) if isinstance(arg, ast.IfExp) else (arg,)
                saved.update(v for v in values if isinstance(v, (ast.Name, ast.Attribute)))
        if callee in {"isinstance", "issubclass"}:
            for arg in n.args[1:]:
                saved.update(ast.walk(arg))
        if leaf in {"Parameter", "register_parameter"}:
            self.bindings.add(("create_weights", ast.dump(n)))

    def link(self, exprs, owner, prefix):
        saved = set()
        for expr in exprs:
            for n in _runtime(expr):
                if isinstance(n, (ast.ImportFrom, ast.Import)):
                    self.imports.extend(import_bindings(n))
                if isinstance(n, (ast.Assign, ast.AnnAssign)) and n.value:
                    self._assignment(n, owner, prefix, saved)
                if isinstance(n, ast.Call) and (callee := _ref(n.func, prefix)):
                    self._call(n, callee, owner, saved)
                if owner != INIT and isinstance(n, ast.Name) and n.id in _REGISTRY:
                    self.edges[owner].add(n.id)
                if n in saved or isinstance(getattr(n, "ctx", None), (ast.Store, ast.Del)):
                    continue
                if ref := _ref(n, prefix):
                    self.edges[ref].add(owner)
                    if owner == INIT and prefix:
                        self.edges[prefix + ref].add(owner)

    def aliases(self, path, module, seeds):
        for local, src, attr in self.imports:
            src = _absolute(path, src)
            if src == module and attr == "*":
                yield from seeds
            elif src == module and attr:
                for name in seeds:
                    if name == attr or name.startswith(attr + "."):
                        target = local + name[len(attr) :]
                        yield target
            elif (src + "." + attr if attr else src) == module:
                base = module if not attr and local == module.split(".")[0] else local
                for name in seeds:
                    target = base + "." + name
                    if target in self.edges:
                        yield target


@lru_cache(maxsize=256)
def _targets(path, source):
    return frozenset(_imports(path, source.encode() if isinstance(source, str) else source))


class Dependencies:
    """Reuse only static results for an identical overlay and import index.
    Process evidence and adapter ownership must be evaluated on every plan.
    """

    @classmethod
    def for_patch(cls, tree, changes):
        if not tree:
            return cls(None, changes, {})
        owner = tree._origin or tree
        index = tree.base_importers()
        prev = owner._last_patch
        if prev and prev.index is index and prev.changes == changes:
            reused = cls(tree, changes, index)
            reused.results = prev.results
            reused.parsed = prev.parsed
            return reused
        owner._last_patch = patch = cls(tree, changes, index)
        return patch

    def __init__(self, tree, changes, index):
        self.tree, self.changes, self.index = tree, changes, index
        self.results = {}
        self.sources = {c.path: (c.old, c.new) for c in changes}
        self.overlay = defaultdict(set)
        self.parsed = {}
        for path, pair in self.sources.items():
            for src in pair:
                if src:
                    for key in _targets(path, src):
                        self.overlay[key].add(path)

    def importers(self, key):
        return self.overlay.get(key, set()) | (self.index.get(key, set()) - self.sources.keys())

    def facts(self, p):
        if p not in self.parsed:
            self.parsed[p] = [
                self.tree.dependency_analysis(p, _Facts, s) if self.tree else _Facts(s)
                for s in self.sources.get(p, (None,))
                if s is not None or p not in self.sources
            ]
        return self.parsed[p]

    def bindings(self, path):
        delta = set()
        for f in self.facts(path):
            delta ^= f.bindings
        return {name for name, _ in delta}

    def affected(self, path, symbols=None):
        if path not in self.results:
            if symbols is None:
                result = self.native_consumers(path)
            else:
                seeds = set(symbols) | self.bindings(path)
                result = self.consumers(path, seeds).items()
            self.results[path] = tuple(
                (p, n, symbols is not None and p == path) for p, names in result for n in sorted(names)
            )
        return self.results[path]

    def _exports(self, p, seeds, seen, primary):
        work = list(seeds - seen[p])
        if not work:
            return set()
        facts = self.facts(p)
        exports = set()
        while work:
            name = work.pop()
            if name in seen[p]:
                continue
            seen[p].add(name)
            for f in facts:
                work.extend(f.edges.get(name, ()))
                head = name.partition(".")[0]
                method = "." in name and (
                    (name in primary and head in f.classes) or any(k == head for k, _, _ in f.imports)
                )
                if name != INIT and ("." not in name or method):
                    exports.add(name)
        return exports

    def consumers(self, path, names):
        """Follow calls and re-exports. A changed method does not taint its class."""
        seen = defaultdict(set)
        todo = [(path, names)] if path else list(names.items())
        while todo:
            p, seeds = todo.pop()
            exports = self._exports(p, seeds, seen, names if path == p else ())
            if not exports:
                continue
            module = _module(p)
            keys = {module, module + ".*"} | {module + "." + n.partition(".")[0] for n in exports}
            for other in set().union(*(self.importers(k) for k in keys)):
                if other != p and other.startswith(("srt/", "kernels/ops/", "kernels/jit/")):
                    for root in self.facts(other):
                        bound = set(root.aliases(other, module, exports))
                        if bound:
                            todo.append((other, bound))
        # Class code executes on import. Its name alone is not evidence
        # that the importer invoked the changed methods.
        for p, reached in seen.items():
            for f in self.facts(p):
                reached.difference_update(f.classes)
                # A re-export of C carries the qualified name C.f onward,
                # but it is not itself a use of that method.
                imported = {local for local, _, _ in f.imports}
                reached.difference_update(
                    {n for n in reached if "." in n and n.partition(".")[0] in imported and n not in f.edges}
                )
        return seen

    def _native_refs(self, path, keys):
        return {
            n
            for f in self.facts(path)
            for n in f.edges
            if n.endswith(NATIVE) and not keys.isdisjoint(native_keys(path, n))
        }

    def native_consumers(self, path):
        todo, seen, wrappers = [path], set(), defaultdict(set)
        while todo:
            header = todo.pop()
            if header in seen:
                continue
            seen.add(header)
            yield header, {""}
            folder, _, basename = header.rpartition("/")
            keys = {header, "file:" + basename, "dir:" + folder}
            for p in set().union(*(self.importers(k) for k in keys)):
                if p.startswith("kernels/aot/"):
                    continue
                if p.endswith(NATIVE):
                    todo.append(p)
                elif p.endswith(".py"):
                    refs = self._native_refs(p, keys)
                    if refs:
                        if producer(p):
                            yield p, {""}
                        wrappers[p].update(refs)
        wrapper_modules = {_module(w) for w in wrappers}
        for p, names in self.consumers(None, wrappers).items():
            if p.startswith("srt/layers/quantization/") and any(
                local in names and f.edges.get(local) and _absolute(p, mod) in wrapper_modules
                for f in self.facts(p)
                for local, mod, _ in f.imports
            ):
                names.add("")
            yield p, names

    @staticmethod
    @lru_cache(maxsize=32)
    def _env_fields(change):
        """Removing just the new literal fields must restore the entire old AST."""
        old, new = (ast.parse(s) for s in (change.old, change.new))
        existing = {n.id for n in ast.walk(old) if isinstance(n, ast.Name)}
        added = set()
        for cls in new.body:
            if not isinstance(cls, ast.ClassDef) or cls.name != "Envs":
                continue
            for stmt in cls.body[:]:
                match stmt:
                    case ast.Assign(targets=[ast.Name(id=field)], value=ast.Call() as call):
                        if field in existing or field in added or not field.isupper():
                            continue
                        if _ref(call.func, "") not in {"EnvBool", "EnvInt", "EnvFloat", "EnvStr"}:
                            continue
                        if (
                            not call.keywords
                            and len(call.args) == 1
                            and isinstance(call.args[0], ast.Constant)
                        ):
                            added.add(field)
                            cls.body.remove(stmt)
        return added if ast.dump(old) == ast.dump(new) else ()

    def worker_env(self, change):
        added = self._env_fields(change)
        return added and all(
            ownership(p) in (Ownership.WORKER_PRIVATE, Ownership.DEVELOPMENT) or p in WORKER_REGIONS
            for name in added
            for p in self.importers("env:" + name)
            if p != change.path
        )

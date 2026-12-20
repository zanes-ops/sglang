"""Diff two versions of a Python file by definition, not by line.

Names are qualified names: the ``co_qualname`` of a function's code object,
which is also the key the stage record files it under. Comments, blank lines
and line numbers do not count.
"""

from __future__ import annotations

import ast
import io
import tokenize
from functools import lru_cache

import msgspec
from sglang.srt.live_update.edit_guard import check_body, unsafe_aliases
from sglang.srt.live_update.source_tree import import_bindings, strip_docstrings

_TRANSPARENT_NAMES = """
property classmethod staticmethod live_entry capacity_decision torch.no_grad torch.inference_mode
override typing.override typing_extensions.override abstractmethod abc.abstractmethod
contextmanager contextlib.contextmanager wraps functools.wraps
"""
_TRANSPARENT = set(_TRANSPARENT_NAMES.split())
_KERNELS = {"triton.jit", "cute.kernel", "cute.jit", "flydsl.kernel", "flydsl.jit"}


class AddedFunction(msgspec.Struct, frozen=True, kw_only=True):
    """A new module-private helper whose stage obligation derives from its callers."""

    qualname: str
    callers: tuple[str, ...] = ()
    has_unknown_callers: bool = False


class ImportChange(msgspec.Struct, frozen=True, kw_only=True):
    """A newly introduced absolute import binding in a Python module."""

    module: str
    bound_name: str
    # Attribute imported from ``module`` (``from module import imported_name as bound_name``),
    # or None for a plain ``import module as bound_name``.
    imported_name: str | None = None
    aliased: bool = False
    local: bool = False
    used_only_by: tuple[str, ...] = ()


class FileDiff(msgspec.Struct, frozen=True, kw_only=True):
    """What an edit of one file changes, and what it refuses."""

    # The outermost functions whose body changed; a code swap applies these.
    changed: tuple[str, ...] = ()
    # Newly added module-private helpers installed alongside changed functions.
    added: tuple[AddedFunction, ...] = ()
    # Newly introduced import bindings.
    imports: tuple[ImportChange, ...] = ()
    # "(<qualname>, <family>)" for Python kernel definitions (e.g. "triton.jit", "cute.kernel")
    # delegated to a matching ``KernelAdapter.family`` rather than ``swap.apply``.
    kernel_functions: tuple[tuple[str, str], ...] = ()
    # "<where>: <reason>" for each change a code swap cannot express.
    refused: tuple[str, ...] = ()
    # The functions a refusal covers. They are not swapped, but their stage
    # records still say how heavy the restart is.
    refused_functions: tuple[str, ...] = ()
    issues: tuple[tuple[str, str], ...] = ()  # code, symbol
    structural: bool = False
    symbols: tuple[str, ...] = ()
    kernel_symbols: tuple[str, ...] = ()


def parse_source(source):
    raw = source.encode() if isinstance(source, str) else source
    encoding, _ = tokenize.detect_encoding(io.BytesIO(raw).readline)
    if encoding not in ("utf-8", "utf-8-sig"):
        raise ValueError(f"Unsupported source encoding {encoding}")
    compile(raw, "<live_update>", "exec", dont_inherit=True)
    tree = ast.parse(raw)
    strip_docstrings(tree)
    return tree


def _functions(root, prefix=""):
    for n in root.body:
        if isinstance(n, ast.ClassDef):
            yield from _functions(n, prefix + n.name + ".")
        elif isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)):
            yield prefix + n.name, n


def _uses(old, new, name, functions, helper=False):
    """All uses must be new, inside swapped bodies, and direct calls for helpers."""

    def occurrences(tree):
        for n in ast.walk(tree):
            if isinstance(n, ast.alias):
                continue
            if name in (
                getattr(n, "id", None),
                getattr(n, "name", None),
                (n.arg if isinstance(n, ast.arg) else None),
            ) or any(k in (name, "*") for k, _, _ in import_bindings(n)):
                yield n

    if any(occurrences(old)):
        return ()
    refs = set(occurrences(new))
    # Remove the single new definition and reject any shadowing.
    bindings = [n for n in refs if not isinstance(n, ast.Name) or not isinstance(n.ctx, ast.Load)]
    if len(bindings) != 1:
        return ()
    refs.remove(bindings[0])
    used = []
    for q, fn in functions.items():
        nodes = ast.walk(ast.Module(body=fn.body, type_ignores=[]))
        hits = (
            refs.intersection(n.func for n in nodes if isinstance(n, ast.Call))
            if helper
            else refs.intersection(nodes)
        )
        if hits:
            used.append(q)
            refs -= hits
    return () if refs else tuple(used)


def _import_entries(node):
    if isinstance(node, (ast.ImportFrom, ast.Import)):
        for binding, alias in zip(import_bindings(node), node.names):
            yield *binding, alias.asname is not None


def _imports(old, new, functions, issues, local=False, helper_callers=None):
    def bindings(root):
        nodes = ast.walk(root) if local else root.body
        return [b for n in nodes for b in _import_entries(n)]

    before, after = bindings(old), bindings(new)
    code = "LU_IMPORT_NOT_READY" if local else "LU_TOP_IMPORT"
    if [b for b in after if b in before] != before:
        issues.append((code, "removed or reordered binding"))
    for binding in after:
        if binding not in before:
            name, module, attr, aliased = binding
            users = _uses(old, new, name, functions)
            if users and helper_callers:
                expanded = []
                for u in users:
                    expanded.extend(helper_callers.get(u, (u,)))
                users = tuple(dict.fromkeys(expanded))
            if not users or module.startswith(".") or name == "*" or module == "__future__":
                issues.append((code, name))
            else:
                yield ImportChange(
                    module=module,
                    bound_name=name,
                    imported_name=attr,
                    aliased=aliased,
                    used_only_by=users,
                    local=local,
                )


def _layout(root, functions, helpers=(), imports=()):
    # These trees belong to this diff. Mask bodies only after all checks.
    for fn in functions.values():
        fn.body = []
    items = []
    for node in root.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            items.extend(b for b in import_bindings(node) if b[0] not in imports)
        elif node not in helpers:
            items.append(ast.dump(node))
    return items


def _header(fn):
    return ast.dump(type(fn)(**{k: v if k != "body" else [] for k, v in ast.iter_fields(fn)}))


def _decorators(fn):
    for d in fn.decorator_list:
        name = ast.unparse(d.func if isinstance(d, ast.Call) else d)
        if name.startswith(("flyc.", "flydsl.compiler.")):
            name = "flydsl." + name.split(".")[-1]
        if ".triton." in name:
            name = "triton." + name.rsplit(".triton.", 1)[1]
        yield name


def _markers(root):
    names = {"live_entry", "record_stage"}
    names.update(
        n.asname for n in ast.walk(root) if isinstance(n, ast.alias) and n.name in names and n.asname
    )
    owners = {d: q for q, fn in _functions(root) for d in fn.decorator_list}
    for n in ast.walk(root):
        if isinstance(n, ast.Call) and getattr(n.func, "id", getattr(n.func, "attr", "")) in names:
            yield owners.get(n, ""), ast.dump(n)
        elif isinstance(n, ast.Name) and n.id in names:
            yield "<ref>", n.id
        elif isinstance(n, ast.Attribute) and n.attr in names:
            yield "<attr>", n.attr
        elif isinstance(n, ast.alias) and (n.name in names or (n.asname and n.asname in names)):
            yield "<alias>", ast.dump(n)


def _compare(old, new, aliases, issues):
    left, right = dict(_functions(old)), dict(_functions(new))
    for root, definitions in ((old, left), (new, right)):
        for name, fn in _functions(root):
            if definitions.get(name) is not fn:
                definitions.pop(name, None)
    symbols, changed, kernels, kernel_symbols, imports = [], {}, [], [], []
    for name in dict.fromkeys((*left, *right)):
        a, b = left.get(name), right.get(name)
        if a and b and ast.dump(a) == ast.dump(b):
            continue
        symbols.append(name)
        if not a or not b:
            continue
        decs = set(_decorators(a))
        family = next(iter(decs & _KERNELS), "")
        if family:
            kernel_symbols.append(name)
        if _header(a) != _header(b):
            issues.append(("LU_KERNEL_SIGNATURE_CHANGED" if family else "LU_SIGNATURE_CHANGED", name))
            continue
        opaque = decs - _TRANSPARENT - {family}
        if family == "triton.jit":
            opaque -= {"triton.heuristics", "triton.autotune"}
        manager = bool(decs & {"contextmanager", "contextlib.contextmanager"})
        failures = list(check_body(a, b, bool(family), imported=aliases, contextmanager=manager))
        if opaque:
            failures.append("LU_OPAQUE_TARGET")
        issues.extend((code, name) for code in failures)
        if not failures:
            if family:
                kernels.append((name, family))
            else:
                count = len(issues)
                imports.extend(_imports(a, b, {name: b}, issues, local=True))
                if len(issues) == count:
                    changed[name] = b

    return left, right, symbols, changed, kernels, kernel_symbols, imports


def _helpers(old, new, left, right, changed, aliases, issues):
    helpers, added = [], []
    for name in sorted(right.keys() - left.keys()) if old is not None else ():
        fn = right[name]
        if (
            "." not in name
            and name.startswith("_")
            and not name.startswith("__")
            and not fn.decorator_list
            and not fn.args.defaults
            and not any(fn.args.kw_defaults)
            and not any(isinstance(n, ast.Call) for n in ast.walk(fn.args))
            and not (fn.returns and any(isinstance(n, ast.Call) for n in ast.walk(fn.returns)))
            and not any(isinstance(n, (ast.Import, ast.ImportFrom)) for n in ast.walk(fn))
            and not any(check_body(None, fn, imported=aliases))
            and (users := _uses(old, new, name, changed, helper=True))
        ):
            added.append(AddedFunction(qualname=name, callers=users))
            helpers.append(fn)
        else:
            issues.append(("LU_NEW_HELPER", name))
    return helpers, added


@lru_cache(maxsize=128)
def diff_source(old_src: str | bytes | None, new_src: str | bytes | None) -> FileDiff:
    """Compare complete module skeletons and retain symbols even on refusal."""
    try:
        old, new = (parse_source(s or "") for s in (old_src, new_src))
    except (SyntaxError, ValueError, UnicodeError, LookupError, RecursionError) as exc:
        return FileDiff(refused=(str(exc),), issues=(("LU_INVALID_SOURCE", str(exc)),))
    issues = []
    if old_src is None or new_src is None:
        issues.append(("LU_FILE_ADDED_DELETED", ""))
    if sorted(_markers(old)) != sorted(_markers(new)):
        issues.append(("LU_POLICY_CHANGED", ""))
    aliases = unsafe_aliases(new)
    left, right, symbols, changed, kernels, kernel_symbols, imports = _compare(old, new, aliases, issues)
    helpers, added = _helpers(
        old if old_src is not None else None, new, left, right, changed, aliases, issues
    )
    if old_src is not None and new_src is not None:
        helper_fns = {a.qualname: h for a, h in zip(added, helpers)}
        helper_callers = {a.qualname: a.callers for a in added}
        imports.extend(_imports(old, new, {**changed, **helper_fns}, issues, helper_callers=helper_callers))
    extra = {i.bound_name for i in imports if not i.local}
    structural = _layout(old, left) != _layout(new, right, helpers, extra)
    if structural and old_src is not None and new_src is not None:
        issues.append(("LU_LAYOUT_CHANGED", ""))
    return FileDiff(
        added=tuple(added),
        imports=tuple(imports),
        changed=tuple(changed),
        kernel_functions=tuple(kernels),
        structural=structural,
        refused=tuple(f"{name or '<file>'}: {code}" for code, name in issues),
        refused_functions=tuple(n for n in symbols if n not in changed and n not in dict(kernels)),
        kernel_symbols=tuple(kernel_symbols),
        issues=tuple(issues),
        symbols=tuple(symbols),
    )

"""Replace code objects of changed functions in place while keeping identity."""

from __future__ import annotations

import ast
import copy
import math
import sys
import types
from collections.abc import MutableMapping, MutableSequence, MutableSet, Sequence
from typing import Any, Optional

import msgspec

from sglang.srt.live_update import differ


class Refused(Exception):
    """The edit cannot be expressed as an in-place code swap."""


class FunctionUndo(msgspec.Struct, frozen=True, kw_only=True):
    func: types.FunctionType
    code: types.CodeType
    defaults: Optional[tuple[object, ...]] = None
    kwdefaults: Optional[dict[str, object]] = None
    cache_wrappers: tuple[Any, ...] = ()


class SwapReport(msgspec.Struct, frozen=True, kw_only=True):
    functions: tuple[str, ...]
    undo: tuple[FunctionUndo, ...] = ()
    added_attrs: tuple[tuple[types.ModuleType, str], ...] = ()
    replaced_attrs: tuple[tuple[types.ModuleType, str, object], ...] = ()


def _collect_codes(code: types.CodeType, out: dict[str, list[types.CodeType]]) -> None:
    out.setdefault(code.co_qualname, []).append(code)
    for const in code.co_consts:
        if isinstance(const, types.CodeType):
            _collect_codes(const, out)


def _const_key(val: Any) -> Any:
    if isinstance(val, types.CodeType):
        return ("code", _code_fingerprint(val))
    if isinstance(val, float):
        return ("nan",) if math.isnan(val) else ("float", val, math.copysign(1.0, val))
    if isinstance(val, tuple):
        return ("tuple", tuple(_const_key(x) for x in val))
    if isinstance(val, frozenset):
        return ("frozenset", frozenset(_const_key(x) for x in val))
    return (type(val).__qualname__, val)


def _code_fingerprint(code: types.CodeType) -> tuple[Any, ...]:
    consts = list(code.co_consts)
    if (
        consts
        and isinstance(consts[0], str)
        and code.co_name not in ("<lambda>", "<genexpr>", "<listcomp>", "<setcomp>", "<dictcomp>")
    ):
        consts = [None] + consts[1:]
    return (
        code.co_code,
        code.co_exceptiontable,
        code.co_flags,
        code.co_argcount,
        code.co_posonlyargcount,
        code.co_kwonlyargcount,
        code.co_nlocals,
        code.co_names,
        code.co_varnames,
        code.co_freevars,
        code.co_cellvars,
        tuple(_const_key(c) for c in consts),
    )


def _unwrap_callable(obj: Any, cache_holders: list[Any]) -> list[types.FunctionType]:
    out: list[types.FunctionType] = []
    seen: set[int] = set()

    def _step(cur: Any) -> None:
        if id(cur) in seen or type(cur).__name__ == "LazyImport":
            return
        seen.add(id(cur))
        if isinstance(cur, types.FunctionType):
            out.append(cur)
        if isinstance(cur, (staticmethod, classmethod)):
            _step(cur.__func__)
        elif isinstance(cur, property):
            for acc in (cur.fget, cur.fset, cur.fdel):
                if acc is not None:
                    _step(acc)
        w = getattr(cur, "__wrapped__", None)
        if w is not None:
            if callable(getattr(cur, "cache_clear", None)):
                cache_holders.append(cur)
            _step(w)

    _step(obj)
    return out


def _module_functions(
    module: types.ModuleType,
    filename: str,
    target_quals: Optional[set[str]] = None,
) -> tuple[list[types.FunctionType], dict[types.FunctionType, list[Any]]]:
    found: list[types.FunctionType] = []
    seen_fn: set[int] = set()
    caches_by_fn: dict[types.FunctionType, list[Any]] = {}
    seen_cls: set[int] = set()

    def _visit_obj(val: Any) -> None:
        holders: list[Any] = []
        for fn in _unwrap_callable(val, holders):
            if (
                fn.__code__.co_filename == filename
                and fn.__globals__ is module.__dict__
                and (target_quals is None or fn.__code__.co_qualname in target_quals)
            ):
                if id(fn) not in seen_fn:
                    seen_fn.add(id(fn))
                    found.append(fn)
                if holders:
                    caches_by_fn.setdefault(fn, []).extend(holders)

    def _visit_class(cls_obj: type) -> None:
        if id(cls_obj) in seen_cls:
            return
        seen_cls.add(id(cls_obj))
        for cval in list(cls_obj.__dict__.values()):
            if isinstance(cval, type) and getattr(cval, "__module__", None) == module.__name__:
                _visit_class(cval)
            else:
                _visit_obj(cval)

    for val in list(module.__dict__.values()):
        if isinstance(val, type) and getattr(val, "__module__", None) == module.__name__:
            _visit_class(val)
        else:
            _visit_obj(val)
    return found, caches_by_fn


def _contains_mutable(value: object) -> bool:
    if isinstance(value, (MutableMapping, MutableSequence, MutableSet, bytearray)):
        return True
    return isinstance(value, (tuple, frozenset)) and any(_contains_mutable(x) for x in value)


def _has_safe_closure(fn: types.FunctionType) -> bool:
    if not fn.__closure__:
        return True
    try:
        return fn.__code__.co_freevars == ("__class__",) and isinstance(
            fn.__closure__[0].cell_contents, type
        )
    except ValueError:
        return False


def _validate_loaded_module_and_attr(imp: differ.ImportChange) -> tuple[types.ModuleType, object]:
    mod_obj = sys.modules.get(imp.module)
    if type(mod_obj) is not types.ModuleType or getattr(getattr(mod_obj, "__spec__", None), "_initializing", False):
        raise Refused([f"{imp.module}: import_module_not_loaded"])
    if imp.imported_name is not None:
        sub_mod = sys.modules.get(f"{imp.module}.{imp.imported_name}")
        if imp.imported_name in mod_obj.__dict__:
            return mod_obj, mod_obj.__dict__[imp.imported_name]
        if type(sub_mod) is types.ModuleType and not getattr(getattr(sub_mod, "__spec__", None), "_initializing", False):
            return mod_obj, sub_mod
        raise Refused([f"{imp.module}.{imp.imported_name}: missing_from_module_dict"])
    if "." in imp.module:
        parts = imp.module.split(".")
        root_mod = sys.modules.get(parts[0])
        cur: object = root_mod
        for part in parts[1:]:
            if (
                type(cur) is not types.ModuleType
                or getattr(getattr(cur, "__spec__", None), "_initializing", False)
                or part not in cur.__dict__
            ):
                raise Refused([f"{imp.module}: dotted_import_unresolved ({part})"])
            cur = cur.__dict__[part]
        return mod_obj, (cur if getattr(imp, "aliased", False) else root_mod)
    return mod_obj, mod_obj


def _resolve_loaded_import(imp: differ.ImportChange, mod_dict: dict[str, Any]) -> tuple[str, object]:
    _, target_val = _validate_loaded_module_and_attr(imp)
    if imp.bound_name in mod_dict and mod_dict[imp.bound_name] is not target_val:
        raise Refused([f"{imp.bound_name}: import_binding_collision"])
    return imp.bound_name, target_val


def apply(module: types.ModuleType, old_src: str, new_src: str) -> SwapReport:
    """Atomically swap changed synchronous function bodies and verified imports."""
    fdiff = differ.diff_source(old_src, new_src)
    if fdiff.refused:
        raise Refused(list(fdiff.refused))
    top_imports = [i for i in fdiff.imports if not getattr(i, "local", False)]
    local_imports = [i for i in fdiff.imports if getattr(i, "local", False)]
    for limp in local_imports:
        _validate_loaded_module_and_attr(limp)
    if not fdiff.changed and not fdiff.added and not top_imports:
        return SwapReport(functions=())

    filename = getattr(module, "__file__", None) or "<module>"
    old_codes: dict[str, list[types.CodeType]] = {}
    new_codes: dict[str, list[types.CodeType]] = {}
    _collect_codes(compile(old_src, filename, "exec", dont_inherit=True), old_codes)
    _collect_codes(compile(new_src, filename, "exec", dont_inherit=True), new_codes)

    changed_set = set(fdiff.changed)
    live_fns, caches_by_fn = _module_functions(module, filename, changed_set)
    missing = sorted(changed_set - {fn.__code__.co_qualname for fn in live_fns})
    if missing:
        raise Refused([f"{q}: zero live matches in loaded module" for q in missing])

    planned_swaps: list[tuple[types.FunctionType, types.CodeType, tuple[Any, ...]]] = []
    for fn in live_fns:
        qual = fn.__code__.co_qualname
        if _contains_mutable(fn.__defaults__ or ()) or any(
            _contains_mutable(v) for v in (fn.__kwdefaults__ or {}).values()
        ):
            raise Refused([f"{qual}: mutable_default_state"])
        if not _has_safe_closure(fn):
            raise Refused([f"{qual}: stateful_closure"])

        olds = sorted(old_codes.get(qual, []), key=lambda c: c.co_firstlineno)
        news = sorted(new_codes.get(qual, []), key=lambda c: c.co_firstlineno)
        lines = [c.co_firstlineno for c in olds]
        if len(olds) != len(news) or len(set(lines)) != len(lines):
            raise Refused([f"{qual}: cannot match code objects one to one"])
        if fn.__code__.co_firstlineno in lines:
            idx = lines.index(fn.__code__.co_firstlineno)
            old_code, new_code = olds[idx], news[idx]
        elif len(olds) == 1:
            old_code, new_code = olds[0], news[0]
        else:
            raise Refused([f"{qual}: live code lineno does not match old_src"])
        # Always verify live bytecode matches old_src even when co_firstlineno matches.
        if _code_fingerprint(fn.__code__) != _code_fingerprint(old_code):
            raise Refused([f"{qual}: live code fingerprint does not match old_src"])
        if new_code.co_freevars != fn.__code__.co_freevars or new_code.co_cellvars != fn.__code__.co_cellvars:
            raise Refused([f"{qual}: closure vars changed"])
        planned_swaps.append((fn, new_code, tuple(caches_by_fn.get(fn, ()))))

    resolved_attrs = [_resolve_loaded_import(imp, module.__dict__) for imp in top_imports]
    for a in fdiff.added:
        acodes = new_codes.get(a.qualname, [])
        if len(acodes) != 1:
            raise Refused([f"{a.qualname}: ambiguous code object for added helper"])
        resolved_attrs.append((a.qualname, types.FunctionType(acodes[0], module.__dict__, a.qualname)))

    added_attrs: list[tuple[types.ModuleType, str]] = []
    replaced_attrs: list[tuple[types.ModuleType, str, object]] = []
    for attr_name, val in resolved_attrs:
        if hasattr(module, attr_name):
            replaced_attrs.append((module, attr_name, getattr(module, attr_name)))
        else:
            added_attrs.append((module, attr_name))
        setattr(module, attr_name, val)

    undos: list[FunctionUndo] = []
    for fn, new_code, cache_ws in planned_swaps:
        undos.append(
            FunctionUndo(
                func=fn,
                code=fn.__code__,
                defaults=fn.__defaults__,
                kwdefaults=copy.copy(fn.__kwdefaults__) if fn.__kwdefaults__ is not None else None,
                cache_wrappers=cache_ws,
            )
        )
        fn.__code__ = new_code
        for cw in cache_ws:
            cw.cache_clear()

    return SwapReport(
        functions=fdiff.changed,
        undo=tuple(undos),
        added_attrs=tuple(added_attrs),
        replaced_attrs=tuple(replaced_attrs),
    )


def verify(
    module: types.ModuleType,
    expected_src: str,
    targets: Optional[Sequence[str]] = None,
) -> None:
    """Verify live callables in ``module`` match compiled ``expected_src`` fingerprints."""
    filename = getattr(module, "__file__", None) or "<module>"
    exp_codes: dict[str, list[types.CodeType]] = {}
    _collect_codes(compile(expected_src, filename, "exec", dont_inherit=True), exp_codes)

    if targets is None:
        quals = {q for q in exp_codes if q != "<module>" and ".<locals>." not in q}
        required: set[str] = set()
        for q, fn_node in differ._functions(ast.parse(expected_src)):
            decs = set(differ._decorators(fn_node))
            if decs & differ._KERNELS:
                quals.discard(q)
            elif isinstance(fn_node, ast.FunctionDef) and not (decs - differ._TRANSPARENT):
                required.add(q)
    else:
        quals = set(targets)
        required = quals

    live_fns, _ = _module_functions(module, filename, quals)
    live_by_qual: dict[str, list[types.FunctionType]] = {}
    for fn in live_fns:
        live_by_qual.setdefault(fn.__code__.co_qualname, []).append(fn)

    for qual in required:
        if qual not in live_by_qual:
            raise RuntimeError(f"Live function {qual} missing from module")
    for qual, fns in live_by_qual.items():
        exp_fps = {_code_fingerprint(c) for c in exp_codes.get(qual, ())}
        for fn in fns:
            if _code_fingerprint(fn.__code__) not in exp_fps:
                raise RuntimeError(f"Live function {qual} code/constants mismatch")


def rollback(report: SwapReport) -> None:
    """Restore code objects and module attributes changed by ``report``."""
    for u in reversed(report.undo):
        u.func.__code__ = u.code
        u.func.__defaults__ = u.defaults
        u.func.__kwdefaults__ = copy.copy(u.kwdefaults) if u.kwdefaults is not None else None
        for cw in u.cache_wrappers:
            cw.cache_clear()
    for mod, name, prev_val in reversed(report.replaced_attrs):
        setattr(mod, name, prev_val)
    for mod, name in reversed(report.added_attrs):
        try:
            delattr(mod, name)
        except AttributeError:
            pass

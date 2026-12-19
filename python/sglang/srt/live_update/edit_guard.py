"""Compare persistent effects and the local definitions feeding them."""

from __future__ import annotations

import ast
import re

CONSTRUCTORS = ("__init__", "__new__", "__post_init__")
_unsafe = re.compile(
    r"setattr|delattr|exec|eval|globals|locals|vars|__import__|__dict__|__setattr__|__delattr__|"
    r"Thread|Process|ThreadPoolExecutor|ProcessPoolExecutor|Pool|Task|Timer|start|submit|"
    r"start_new_thread|create_task|ensure_future|run_in_executor|run_coroutine_threadsafe|"
    r"call_at|call_later|call_soon(_threadsafe)?|spawn|fork|Popen|register(_.*)?|"
    r"init_process_group|new_group|destroy_process_group|load_state_dict|load_weights|update_weights.*|__builtins__"
).fullmatch
_mutates = re.compile(
    r"add|append|extend|update|remove|pop|popitem|clear|insert|discard|setdefault|sort|reverse|rotate|"
    r"__setitem__|__delitem__|__iadd__|__isub__|__imul__|__ior__|__iand__|"
    r"appendleft|extendleft|popleft|push|put|put_nowait|write|resize|set|reset|store|free|alloc|.*[^_]_|"
    r"(set|reset|update|clear|resize|write|free)_.*(max_|capacity|cache|pool|registry).*"
).fullmatch
_ARRAY_MODULES = {"torch", "tl", "np", "cute"}


def unsafe_aliases(tree):
    return {a.asname for a in ast.walk(tree) if isinstance(a, ast.alias) and a.asname and _unsafe(a.name)}


def _nodes(fn, types):
    if not fn:
        return []
    return [n for stmt in fn.body for n in ast.walk(stmt) if isinstance(n, types)]


def _effects(fn, imported):
    if not fn:
        return []
    # Only local names can own scratch buffers. An alias of a module
    # container, class field, instance attribute or default keeps its owner.
    arg_names = {n.arg for n in ast.walk(fn.args) if isinstance(n, ast.arg)}
    local = set(arg_names)
    fresh_locals = set()
    assignments = _nodes(fn, (ast.Assign, ast.AnnAssign, ast.NamedExpr))
    called = {n.func for n in _nodes(fn, ast.Call)}
    indices = set()
    resources = {a for a in local if re.search(r"(?:^|_)(?:pool|registry|cache)$", a)}
    aliases = []
    for n in assignments:
        for t in n.targets if isinstance(n, ast.Assign) else [n.target]:
            names = {a.id for a in ast.walk(t) if isinstance(a, ast.Name) and isinstance(a.ctx, ast.Store)}
            local.update(names)
            fresh_locals.update(names)
            aliases.append((names, n.value))
            if (
                isinstance(n.value, ast.Call)
                and ast.unparse(n.value.func).endswith(".to")
                and any(ast.unparse(a) in ("torch.long", "torch.int64") for a in n.value.args)
            ):
                indices.update(names)
    args = fn.args
    defaults = zip(reversed([*args.posonlyargs, *args.args]), reversed(args.defaults))
    for a, d in (*defaults, *zip(args.kwonlyargs, args.kw_defaults)):
        if d and not isinstance(d, ast.Constant):
            local.discard(a.arg)
    local.difference_update({"self", "cls"} | resources)

    # Request payloads can carry borrowed tensors. Capacity and allocator
    # state remain protected even when reachable through a request.
    def request(n):
        ref = ast.unparse(n)
        payloads = ("req.", "forward_batch.", "insert_params.", "logits_output.", "sampling_info.")
        return (
            ref.partition(".")[0] in local
            and ref.startswith(payloads)
            and not re.search(r"pool|registry|capacity|max_|(?<!out_)cache(?!_loc)", ref)
        )

    def external(value):
        if isinstance(value, ast.Name):
            return value.id not in local
        if isinstance(value, ast.Subscript):
            # Tensor advanced indexing materializes a fresh result.
            if isinstance(value.slice, ast.Tuple) and any(
                isinstance(i, ast.Name) and i.id in indices for i in value.slice.elts
            ):
                return False
            return external(value.value)
        if isinstance(value, ast.Attribute):
            if value.attr in ("T", "data"):
                return external(value.value) or (isinstance(value.value, ast.Name) and value.value.id in (arg_names - fresh_locals))
            if isinstance(value.value, ast.Name) and value.value.id == "self":
                return not (
                    fn.name == "prepare_mlp_sync_batch" and value.attr in {"use_pin_memory", "out_cache_loc"}
                )
            return not request(value)
        if (
            isinstance(value, ast.Call)
            and isinstance(value.func, ast.Attribute)
            and value.func.attr in (
                "view", "reshape", "detach", "narrow", "transpose",
                "flatten", "squeeze", "unsqueeze", "permute", "select",
                "slice", "expand", "as_strided", "contiguous",
            )
        ):
            return external(value.func.value) or (isinstance(value.func.value, ast.Name) and value.func.value.id in (arg_names - fresh_locals))
        if isinstance(value, (ast.IfExp, ast.BoolOp, ast.Tuple)):
            return any(external(c) for c in ast.iter_child_nodes(value))
        return isinstance(value, ast.Call) and re.search(
            r"(?:getattr|\.get|\.setdefault|cache|pool|registry)$",
            ast.unparse(value.func),
        )

    previous = None
    while previous != (len(local), len(fresh_locals)):
        previous = (len(local), len(fresh_locals))
        for names, value in aliases:
            if external(value):
                local.difference_update(names)
                fresh_locals.difference_update(names)
            elif isinstance(value, ast.Name) and value.id in (arg_names - fresh_locals):
                fresh_locals.difference_update(names)

    def mut_target(v):
        return external(v) or (isinstance(v, ast.Name) and v.id in (arg_names - fresh_locals))

    unsafe = set(imported)

    def effect(n):
        if isinstance(n, ast.Name) and n.id in unsafe:
            return True
        if isinstance(n, ast.Call):
            if isinstance(n.func, ast.Call) and ast.unparse(n.func.func).endswith("getattr"):
                return True
            fname = n.func.id if isinstance(n.func, ast.Name) else (n.func.attr if isinstance(n.func, ast.Attribute) else "")
            if fname and len(fname) > 1 and fname.endswith("_") and not fname.startswith("_") and n.args and mut_target(n.args[0]):
                return True
        if isinstance(n, ast.Attribute) and not isinstance(n.ctx, ast.Load):
            return external(n)
        if isinstance(n, ast.Subscript) and not isinstance(n.ctx, ast.Load):
            return mut_target(n.value) or isinstance(n.value, ast.Call)
        if isinstance(n, ast.AugAssign):
            return external(n.target)
        if isinstance(n, ast.keyword) and n.arg == "out":
            return mut_target(n.value)
        if isinstance(n, (ast.Name, ast.Attribute)):
            name = n.id if isinstance(n, ast.Name) else n.attr
            if _unsafe(name) and (
                isinstance(n, ast.Attribute)
                and (n in called or name == "__dict__")
                or isinstance(n, ast.Name)
                and name not in local
            ):
                return True
            if isinstance(n, ast.Attribute) and _mutates(name):
                if isinstance(n.value, ast.Name) and n.value.id in _ARRAY_MODULES:
                    return False
                return mut_target(n.value)
        return False

    while True:
        before = len(unsafe)
        for names, value in aliases:
            if effect(value) or (
                isinstance(value, ast.Attribute)
                and _unsafe(value.attr)
                and any(isinstance(f, ast.Name) and f.id in names for f in called)
            ):
                unsafe.update(names)
        if len(unsafe) == before:
            break

    # Compare individual writes with their controlling branches and upstream
    # inputs. An unrelated sibling in the same block need not remain identical.
    protected, needed = [], set()

    def visit(body, controls=(), loop_start=0):
        for s in reversed(body):
            if isinstance(s, (ast.If, ast.For, ast.While)):
                test = s.iter if isinstance(s, ast.For) else s.test
                for field in ("body", "orelse"):
                    visit(
                        getattr(s, field, ()),
                        controls + ((field, test),),
                        loop_start if isinstance(s, ast.If) else len(protected),
                    )
                if not any(map(effect, ast.walk(test))):
                    continue
            nodes = list(ast.walk(s))
            if (
                any(map(effect, nodes))
                or protected
                and isinstance(s, ast.Return)
                or len(protected) > loop_start
                and isinstance(s, (ast.Break, ast.Continue))
                or any(
                    isinstance(n, ast.Name) and n.id in needed and isinstance(n.ctx, ast.Store) for n in nodes
                )
            ):
                protected.append((ast.dump(s), tuple((k, ast.dump(c)) for k, c in controls)))
                for _, c in controls:
                    nodes.extend(ast.walk(c))
                needed.update(n.id for n in nodes if isinstance(n, ast.Name))

    visit(fn.body)
    return protected


def check_body(old, new, kernel=False, *, imported=(), contextmanager=False):
    if isinstance(new, ast.AsyncFunctionDef) or (
        (kernel or not contextmanager) and any(_nodes(fn, (ast.Yield, ast.YieldFrom)) for fn in (old, new))
    ):
        yield "LU_OPAQUE_TARGET"
    closures = (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)
    if list(map(ast.dump, _nodes(old, closures))) != list(map(ast.dump, _nodes(new, closures))):
        yield "LU_NEW_CLOSURE"
    if (
        new.name in CONSTRUCTORS
        or any(_nodes(fn, (ast.Global, ast.Nonlocal)) for fn in (old, new))
        or _effects(old, imported) != _effects(new, imported)
    ):
        yield "LU_PERSISTENT_EFFECT"

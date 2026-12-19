"""Optional native CUDA `.cu`/`.cuh` JIT KernelAdapter plugin (`sglang.kernels.jit`)."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import msgspec

from sglang.srt.live_update.kernels import KernelAdapter, KernelBuild
from sglang.srt.live_update.source_tree import SourceTree

CUDA_JIT_FAMILY = "cuda_jit"
CUDA_JIT_TOKEN_PREFIX = "cuda_jit:v1:"
CUDA_JIT_INVENTORY_TOKEN = "cuda_jit:inventory:complete"
MAX_LIVE_RELOADS = 16
_OWNED_PREFIXES = ("kernels/jit/csrc/", "kernels/jit/include/")
_OWNED_SUFFIXES = (".cu", ".cuh", ".h", ".hpp", ".cc", ".cpp")


class JitManifest(msgspec.Struct, frozen=True, kw_only=True):
    spec_id: str
    spec_json: str
    deps: tuple[tuple[str, str], ...]
    digest: str
    so_path: str
    binary_sha256: str
    exports: tuple[str, ...]
    refusal: str = ""


class _ActiveBinding(msgspec.Struct, frozen=True, kw_only=True):
    module: Any
    build: KernelBuild
    manifest: JitManifest
    manifest_path: str = ""


class _CudaJitRuntimeState:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.active: dict[str, _ActiveBinding] = {}
        self.resident: dict[tuple[str, str], _ActiveBinding] = {}
        self.proxies: dict[str, _LiveJitModuleProxy] = {}
        self.baseline_digests: dict[str, str] = {}
        self.extra_loads: int = 0
        self.hook_installed: bool = False


_RUNTIME = _CudaJitRuntimeState()


class _LiveJitExportProxy:
    __slots__ = ("_sid", "_export")

    def __init__(self, sid: str, export: str) -> None:
        self._sid, self._export = sid, export

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        return getattr(_RUNTIME.active[self._sid].module, self._export)(*args, **kwargs)


class _LiveJitModuleProxy:
    __slots__ = ("_sid", "_exports_cache")

    def __init__(self, sid: str) -> None:
        self._sid = sid
        self._exports_cache: dict[str, _LiveJitExportProxy] = {}

    def get_function(self, name: str, query_imports: bool = False) -> Any:
        binding = _RUNTIME.active.get(self._sid)
        if binding is None or name not in binding.manifest.exports:
            raise AttributeError(f"Unsupported get_function({name!r}) on {self._sid!r}")
        return self.__getattr__(name)

    def __getattr__(self, name: str) -> Any:
        binding = _RUNTIME.active.get(self._sid)
        if binding is None:
            raise AttributeError(f"CUDA JIT specialization {self._sid!r} not bound")
        if name in binding.manifest.exports:
            ep = self._exports_cache.get(name)
            if ep is None:
                ep = _LiveJitExportProxy(self._sid, name)
                self._exports_cache[name] = ep
            return ep
        return getattr(binding.module, name)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _rebase_path(raw: str, old_root: str, new_root: str) -> str:
    o, n = old_root.rstrip("/"), new_root.rstrip("/")
    for pfx in ("", "-I", "-L", "-isystem"):
        if raw == pfx + o:
            return pfx + n
        if raw.startswith(pfx + o + "/"):
            return pfx + n + raw[len(pfx + o) :]
    return raw


def compute_spec_id(spec: Any, live_jit_root: Path) -> str:
    root_s = str(live_jit_root.resolve())
    norm = lambda s: _rebase_path(s, root_s, "<kernels>")
    payload = {
        "module_args": list(spec.module_args),
        "cpp_files": [norm(p) for p in spec.cpp_files],
        "cuda_files": [norm(p) for p in spec.cuda_files],
        "cpp_wrappers": [list(w) for w in spec.cpp_wrappers],
        "cuda_wrappers": [list(w) for w in spec.cuda_wrappers],
        "cflags": [norm(f) for f in spec.cflags],
        "cuda_cflags": [norm(f) for f in spec.cuda_cflags],
        "ldflags": [norm(f) for f in spec.ldflags],
        "include_paths": [norm(p) for p in spec.include_paths],
        "header_only": bool(spec.header_only),
        "cuda_units": [[norm(u) for u in unit] for unit in spec.cuda_units],
        "compile_arch": msgspec.to_builtins(spec.compile_arch) if spec.compile_arch is not None else None,
    }
    return hashlib.sha256(json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")).hexdigest()[:20]


def _read_sgl_deps(leaf_dir: Path) -> Optional[tuple[tuple[str, str], ...]]:
    deps_fp = leaf_dir / "sgl_deps.json"
    if not deps_fp.is_file():
        return None
    try:
        rows = json.loads(deps_fp.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    out: list[tuple[str, str]] = []
    for row in rows:
        if not isinstance(row, list) or len(row) != 3:
            return None
        if row[0] == "kernels":
            out.append(("kernels/jit/" + str(row[1]).lstrip("/"), str(row[2])))
    return tuple(dict.fromkeys(sorted(out)))


def make_manifest_token(sid: str, manifest_path: Path) -> str:
    return f"{CUDA_JIT_TOKEN_PREFIX}{sid}:{manifest_path}"


def parse_manifest_tokens(tokens: Sequence[str]) -> tuple[bool, dict[str, Path]]:
    complete = False
    found: dict[str, Path] = {}
    for tok in tokens:
        if tok == CUDA_JIT_INVENTORY_TOKEN:
            complete = True
        elif tok.startswith(CUDA_JIT_TOKEN_PREFIX):
            sid, sep, mpath = tok[len(CUDA_JIT_TOKEN_PREFIX) :].partition(":")
            if sid and sep and mpath:
                resolved = Path(mpath)
                if sid in found and found[sid] != resolved:
                    raise RuntimeError(f"Conflicting CUDA JIT manifests across ranks for {sid}: {found[sid]} vs {resolved}")
                found[sid] = resolved
    return complete, found


def load_manifest(path: Path) -> Optional[JitManifest]:
    try:
        return msgspec.json.decode(path.read_bytes(), type=JitManifest)
    except Exception:
        return None


def _write_manifest(target: Path, manifest: JitManifest) -> Path:
    target.parent.mkdir(parents=True, exist_ok=True)
    raw = msgspec.json.encode(manifest)
    tmp = target.parent / f".tmp_{os.getpid()}_{hashlib.sha256(raw).hexdigest()[:12]}.json"
    tmp.write_bytes(raw)
    os.replace(tmp, target)
    return target


def _sidecar_path(so_path: Path) -> Path:
    return so_path.with_suffix(".lu_manifest.json")


def _on_load_jit(spec: Any, build_key: str, published_so: Optional[Path], module: Any) -> Any:
    from sglang.kernels.jit.utils.compile.paths import KERNEL_PATH
    from sglang.srt.environ import envs
    from sglang.srt.live_update import recorder

    out_dir_s = recorder.get_out_dir()
    if not out_dir_s:
        return module
    sid = compute_spec_id(spec, KERNEL_PATH)
    with _RUNTIME.lock:
        if sid in _RUNTIME.active and sid in _RUNTIME.proxies:
            return _RUNTIME.proxies[sid]

    exports = tuple(exp for exp, _ in spec.wrappers)
    deps: tuple[tuple[str, str], ...] = ()
    deps_key, binary_sha, so_path_s, refusal = "unknown", "", "", ""
    parsed_deps = _read_sgl_deps(published_so.parent) if (published_so and published_so.is_file()) else None
    if published_so and published_so.is_file():
        if parsed_deps:
            deps = parsed_deps
            ln = published_so.parent.name
            deps_key = ln[len("deps-") :] if ln.startswith("deps-") else ln
        binary_sha = _sha256_file(published_so)
        so_path_s = str(published_so.resolve())

    if not spec.header_only:
        refusal = "header_only=False"
    elif not exports:
        refusal = "no_exported_wrappers"
    elif (envs.SGLANG_JIT_DEBUG_TRACE.get() or "").startswith("naive"):
        refusal = "naive_debug_trace_enabled"
    elif not so_path_s:
        refusal = "missing_published_artifact"
    elif not parsed_deps:
        refusal = "missing_or_empty_sgl_deps"

    digest = f"{build_key}:{deps_key}:{binary_sha}" if binary_sha else f"{build_key}:{deps_key}"
    manifest = JitManifest(
        spec_id=sid, spec_json=msgspec.json.encode(spec).decode("utf-8"),
        deps=deps, digest=digest, so_path=so_path_s, binary_sha256=binary_sha,
        exports=exports, refusal=refusal,
    )
    msha = hashlib.sha256(msgspec.json.encode(manifest)).hexdigest()[:20]
    mpath = _write_manifest(Path(out_dir_s) / "cuda_jit" / f"{sid}_{msha}.json", manifest)
    recorder.record_cuda_jit_spec(sid, make_manifest_token(sid, mpath))
    if refusal:
        return module

    kb = KernelBuild(name=f"{CUDA_JIT_FAMILY}:{sid}", path=so_path_s, digest=digest, family=CUDA_JIT_FAMILY, is_baseline=True)
    binding = _ActiveBinding(module=module, build=kb, manifest=manifest, manifest_path=str(mpath.resolve()))
    with _RUNTIME.lock:
        _RUNTIME.active[sid] = binding
        _RUNTIME.resident[(sid, digest)] = binding
        _RUNTIME.baseline_digests.setdefault(sid, digest)
        proxy = _RUNTIME.proxies.setdefault(sid, _LiveJitModuleProxy(sid))
    return proxy


def install_cuda_jit_provenance_hook() -> bool:
    if _RUNTIME.hook_installed:
        return True
    try:
        from sglang.kernels.jit.utils.compile import loader as jit_loader
    except Exception:
        return False
    if not hasattr(jit_loader, "set_load_hook"):
        return False
    jit_loader.set_load_hook(_on_load_jit)
    _RUNTIME.hook_installed = True
    return True


def _compile_staged_manifest(*, manifest_path: Path, staged_root: Path, live_jit_root: Path, artifact_root: Path) -> dict[str, Any]:
    from sglang.kernels.jit.utils.compile import cache as jit_cache, ninja as jit_ninja, paths as jit_paths, spec as jit_spec

    manifest = load_manifest(manifest_path)
    if manifest is None or manifest.refusal:
        raise RuntimeError(f"Invalid or refused JitManifest at {manifest_path}")
    staged_jit = (staged_root / "kernels" / "jit").resolve()
    old_r, new_r = str(live_jit_root.resolve()).rstrip("/"), str(staged_jit)
    jit_paths.KERNEL_PATH = jit_cache.KERNEL_PATH = jit_spec.KERNEL_PATH = staged_jit

    orig = msgspec.json.decode(manifest.spec_json.encode("utf-8"), type=jit_spec.BuildSpec)
    rb = lambda seq: tuple(_rebase_path(x, old_r, new_r) for x in seq)
    rebased = msgspec.structs.replace(
        orig,
        cpp_files=rb(orig.cpp_files), cuda_files=rb(orig.cuda_files),
        cflags=rb(orig.cflags), cuda_cflags=rb(orig.cuda_cflags),
        ldflags=rb(orig.ldflags), include_paths=rb(orig.include_paths),
        cuda_units=tuple(rb(u) for u in orig.cuda_units),
    )
    for fld in (*rebased.cpp_files, *rebased.cuda_files, *rebased.include_paths, *rebased.cflags, *rebased.cuda_cflags, *rebased.ldflags, *(d for u in rebased.cuda_units for d in u)):
        if old_r in fld:
            raise RuntimeError(f"Unresolved live KERNEL_PATH in BuildSpec: {fld!r}")

    build_file = jit_ninja.generate(rebased)
    build_key = jit_cache.compute_build_key(rebased, build_file=build_file)
    scope = artifact_root.resolve() / rebased.module_name / f"build-{build_key}"
    scope.mkdir(parents=True, exist_ok=True)
    lock_fd = os.open(scope / ".lock", os.O_CREAT | os.O_RDWR, 0o644)
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        published = jit_cache.find_prebuilt(scope=scope, module_name=rebased.module_name)
        if published is None:
            staging = Path(tempfile.mkdtemp(prefix=".staging-", dir=str(scope)))
            try:
                jit_ninja.build(spec=rebased, build_dir=staging, build_file=build_file)
                published = jit_cache.commit_build(rebased, scope=scope, staging=staging, dependencies=jit_ninja.scan_dependencies(staging))
            finally:
                shutil.rmtree(staging, ignore_errors=True)
    finally:
        os.close(lock_fd)

    if published is None or not published.is_file():
        raise RuntimeError(f"Failed to publish staged CUDA JIT build for {rebased.module_name}")
    new_deps = _read_sgl_deps(published.parent)
    if not new_deps:
        raise RuntimeError(f"Published staged build missing sgl_deps.json: {published}")
    ln = published.parent.name
    deps_key = ln[len("deps-") :] if ln.startswith("deps-") else ln
    binary_sha = _sha256_file(published)
    digest = f"{build_key}:{deps_key}:{binary_sha}"
    new_mf = JitManifest(
        spec_id=manifest.spec_id, spec_json=manifest.spec_json, deps=new_deps,
        digest=digest, so_path=str(published.resolve()), binary_sha256=binary_sha,
        exports=manifest.exports, refusal="",
    )
    sidecar = _write_manifest(_sidecar_path(published.resolve()), new_mf)
    return {
        "spec_id": manifest.spec_id, "digest": digest,
        "so_path": str(published.resolve()), "binary_sha256": binary_sha,
        "manifest_path": str(sidecar.resolve()),
    }


class CudaJitKernelAdapter(KernelAdapter):
    """Hot-builds and atomically swaps SGLang `load_jit` TVM-FFI CUDA modules."""

    family: str = CUDA_JIT_FAMILY
    requires_disk_staging: bool = True

    def __init__(
        self,
        *,
        artifact_root: Optional[Path] = None,
        live_jit_root: Optional[Path] = None,
        module_loader: Optional[Callable[[str], Any]] = None,
        max_live_reloads: int = MAX_LIVE_RELOADS,
        compiler_timeout_s: float = 300.0,
        max_compile_workers: int = 4,
    ) -> None:
        self._artifact_root = Path(artifact_root) if artifact_root else Path(tempfile.gettempdir()) / f"sglang_lu_cuda_jit_{os.getpid()}"
        self._live_jit_root = live_jit_root
        self._module_loader = module_loader
        self._max_live_reloads = max_live_reloads
        self._compiler_timeout_s = compiler_timeout_s
        self._max_compile_workers = max(1, int(max_compile_workers))

    def _resolve_live_jit_root(self) -> Path:
        if self._live_jit_root is not None:
            return self._live_jit_root.resolve()
        from sglang.kernels.jit.utils.compile.paths import KERNEL_PATH

        return KERNEL_PATH.resolve()

    def _load_so(self, so_path: str) -> Any:
        if self._module_loader is not None:
            return self._module_loader(so_path)
        from tvm_ffi import load_module

        return load_module(so_path)

    def owns(self, path: str) -> bool:
        return path.startswith(_OWNED_PREFIXES) and path.endswith(_OWNED_SUFFIXES)

    def prepare(
        self,
        staged_tree: SourceTree,
        changed_paths: Sequence[str],
        active_kernels: Sequence[str] = (),
    ) -> list[KernelBuild]:
        owned = [p for p in changed_paths if self.owns(p)]
        if not owned:
            return []
        complete, token_map = parse_manifest_tokens(active_kernels)
        if not complete or not token_map:
            raise RuntimeError("CudaJitKernelAdapter missing complete rank manifest provenance")

        dep_to_sids: dict[str, set[str]] = defaultdict(set)
        manifests: dict[str, tuple[JitManifest, Path]] = {}
        for sid, mpath in sorted(token_map.items()):
            mf = load_manifest(mpath)
            if mf is None:
                raise RuntimeError(f"Unreadable CUDA JIT manifest: {mpath}")
            manifests[sid] = (mf, mpath)
            for dep_rel, _ in mf.deps:
                dep_to_sids[dep_rel].add(sid)

        affected: set[str] = set()
        for cp in owned:
            sids = dep_to_sids.get(cp)
            if not sids:
                raise RuntimeError(f"Changed CUDA JIT file {cp!r} not in any active sgl_deps.json")
            affected.update(sids)
        for sid in sorted(affected):
            if manifests[sid][0].refusal:
                raise RuntimeError(f"Affected CUDA JIT specialization {sid} ineligible: {manifests[sid][0].refusal}")

        self._artifact_root.mkdir(parents=True, exist_ok=True)
        st_noexec = getattr(os, "ST_NOEXEC", 0)
        if st_noexec and (os.statvfs(self._artifact_root).f_flag & st_noexec):
            raise RuntimeError(f"CUDA JIT artifact directory {self._artifact_root} is mounted noexec")

        ordered = sorted(affected)
        avail_cpus = max(1, os.cpu_count() or 1)
        workers = max(1, min(self._max_compile_workers, avail_cpus, len(ordered)))
        per_jobs = max(1, min(4, avail_cpus // workers))
        deadline = time.monotonic() + self._compiler_timeout_s
        live_root_s = str(self._resolve_live_jit_root())
        staged_root_s = str(Path(staged_tree.root).resolve())
        art_root_s = str(self._artifact_root.resolve())

        def _compile_one(sid: str) -> KernelBuild:
            _, mpath = manifests[sid]
            env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "MAX_JOBS": str(per_jobs)}
            cmd = [
                sys.executable, "-P", "-m", "sglang.srt.live_update.cuda_jit_adapter",
                "--manifest", str(mpath), "--staged-root", staged_root_s,
                "--live-jit-root", live_root_s, "--artifact-root", art_root_s,
            ]
            child = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, start_new_session=True)
            try:
                out_s, err_s = child.communicate(timeout=max(0.1, deadline - time.monotonic()))
            except BaseException:
                try:
                    os.killpg(child.pid, signal.SIGKILL)
                except OSError:
                    child.kill()
                child.wait()
                raise
            if child.returncode != 0:
                raise RuntimeError(f"CUDA JIT compile failed for {sid} (rc={child.returncode}): {(err_s or out_s)[-1500:]}")
            res = json.loads(out_s.strip().splitlines()[-1])
            so_p = Path(res["so_path"])
            sc_mf = load_manifest(_sidecar_path(so_p))
            if sc_mf is None or sc_mf.spec_id != sid or sc_mf.digest != res["digest"] or _sha256_file(so_p) != sc_mf.binary_sha256:
                raise RuntimeError(f"CUDA JIT artifact integrity check failed for {sid}: {so_p}")
            return KernelBuild(name=f"{CUDA_JIT_FAMILY}:{sid}", path=str(so_p.resolve()), digest=res["digest"], family=CUDA_JIT_FAMILY)

        with ThreadPoolExecutor(max_workers=workers) as pool:
            futs = {pool.submit(_compile_one, sid): sid for sid in ordered}
            by_sid = {futs[f]: f.result() for f in as_completed(futs)}
        return [by_sid[sid] for sid in ordered]

    def activate(self, builds: Sequence[KernelBuild]) -> list[KernelBuild]:
        mine = [b for b in builds if b.family == CUDA_JIT_FAMILY]
        if not mine:
            return []
        with _RUNTIME.lock:
            staged_bindings: dict[str, _ActiveBinding] = {}
            undo: list[KernelBuild] = []
            for kb in mine:
                if not kb.name.startswith(f"{CUDA_JIT_FAMILY}:"):
                    raise RuntimeError(f"Malformed CUDA JIT KernelBuild name: {kb.name!r}")
                sid = kb.name[len(f"{CUDA_JIT_FAMILY}:") :]
                prev = _RUNTIME.active.get(sid)
                if prev is None:
                    raise RuntimeError(f"CUDA JIT specialization {sid!r} is not active on this rank")
                pinned = _RUNTIME.resident.get((sid, kb.digest))
                if pinned is not None:
                    staged_bindings[sid] = pinned
                else:
                    if kb.is_baseline:
                        raise RuntimeError(f"Baseline CUDA JIT binding {(sid, kb.digest)!r} not pinned")
                    if _RUNTIME.extra_loads >= self._max_live_reloads:
                        raise RuntimeError(f"CUDA JIT live reload cap ({self._max_live_reloads}) reached; warm restart required")
                    so_p = Path(kb.path)
                    if not so_p.is_file():
                        raise RuntimeError(f"Missing CUDA JIT .so artifact: {so_p}")
                    parts = kb.digest.split(":")
                    actual_sha = _sha256_file(so_p)
                    if len(parts) != 3 or len(parts[2]) != 64 or actual_sha != parts[2]:
                        raise RuntimeError(f"CUDA JIT binary SHA256 mismatch before dlopen: {so_p}")
                    sc_p = _sidecar_path(so_p)
                    sc_mf = load_manifest(sc_p) if sc_p.is_file() else None
                    if sc_mf is not None:
                        if sc_mf.spec_id != sid or sc_mf.digest != kb.digest or actual_sha != sc_mf.binary_sha256:
                            raise RuntimeError(f"CUDA JIT sidecar manifest mismatch: {so_p}")
                        new_mf = sc_mf
                    elif self._module_loader is None:
                        raise RuntimeError(f"Missing required CUDA JIT sidecar manifest: {sc_p}")
                    else:
                        new_mf = msgspec.structs.replace(prev.manifest, digest=kb.digest, so_path=str(so_p), binary_sha256=actual_sha)
                    _RUNTIME.extra_loads += 1
                    new_mod = self._load_so(str(so_p))
                    for exp in prev.manifest.exports:
                        if not hasattr(new_mod, exp):
                            raise RuntimeError(f"Compiled CUDA JIT module {so_p} missing export {exp!r}")
                    nb = _ActiveBinding(
                        module=new_mod,
                        build=kb,
                        manifest=new_mf,
                        manifest_path=str(sc_p.resolve()) if sc_p.is_file() else prev.manifest_path,
                    )
                    _RUNTIME.resident[(sid, kb.digest)] = nb
                    staged_bindings[sid] = nb
                undo.append(
                    KernelBuild(
                        name=kb.name, path=prev.manifest.so_path, digest=prev.build.digest,
                        family=CUDA_JIT_FAMILY, is_baseline=(prev.build.digest == _RUNTIME.baseline_digests.get(sid)),
                    )
                )

            _RUNTIME.active = {**_RUNTIME.active, **staged_bindings}
            jit_cache_mod = sys.modules.get("sglang.kernels.jit.utils.compile.cache")
            if jit_cache_mod is not None and hasattr(jit_cache_mod, "clear_digest_cache"):
                jit_cache_mod.clear_digest_cache()
            rec = sys.modules.get("sglang.srt.live_update.recorder")
            if rec is not None and hasattr(rec, "replace_cuda_jit_spec"):
                for sid, binding in staged_bindings.items():
                    if binding.manifest_path:
                        rec.replace_cuda_jit_spec(sid, make_manifest_token(sid, Path(binding.manifest_path)))
            return undo

    def verify(self, builds: Sequence[KernelBuild]) -> None:
        for kb in builds:
            if kb.family == CUDA_JIT_FAMILY:
                sid = kb.name[len(f"{CUDA_JIT_FAMILY}:") :]
                b = _RUNTIME.active.get(sid)
                if b is None or b.build.digest != kb.digest:
                    raise RuntimeError(f"CUDA JIT specialization {sid!r} digest mismatch")


def _main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--staged-root", required=True)
    ap.add_argument("--live-jit-root", required=True)
    ap.add_argument("--artifact-root", required=True)
    args = ap.parse_args(argv)
    print(json.dumps(_compile_staged_manifest(
        manifest_path=Path(args.manifest), staged_root=Path(args.staged_root),
        live_jit_root=Path(args.live_jit_root), artifact_root=Path(args.artifact_root),
    )))
    return 0


if __name__ == "__main__":
    raise SystemExit(_main())

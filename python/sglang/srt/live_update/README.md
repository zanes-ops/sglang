# `sglang.srt.live_update` — Live Code Update (`#55337`)

Development and fast-iteration facility behind `--enable-live-update` (disabled by default in production).

## Start the development server

Run the normal Python HTTP launcher from the version you want to test. Set
`MODEL_PATH` to a local checkpoint and `ADMIN_KEY` to a private development key.
An administrator can change executable code. Use a trusted development host.

```bash
python -m sglang.launch_server --model-path "$MODEL_PATH" --host 127.0.0.1 \
    --enable-live-update --admin-api-key "$ADMIN_KEY"
```

`sglang serve` also uses the LLM launcher. On startup, it makes an independent
copy of the package and replaces the interpreter once, retaining the server PID.
The copy comes first on the import path for the parent and spawned workers.
Allow space for the source tree under `TMPDIR`. Saving in your checkout has no
effect until you explicitly submit an edit. The copy is temporary. Keep the
original source files you want to retain in your own checkout.

From a second terminal, with the same key, check the status and preview an edit.
File names on the left of `=` are relative to the `sglang` package. The example
assumes the current directory is the repository root.

```bash
python -m sglang.srt.live_update status --admin-key "$ADMIN_KEY"
EDIT=srt/layers/sampler.py
python -m sglang.srt.live_update check --admin-key "$ADMIN_KEY" --file "$EDIT=python/sglang/$EDIT"
```

Wait for `status.ready` and copy the current `tree_digest` into `BASE`. After
editing your file, prepare a candidate. A successful prepare with an empty
`tx_id` means the plan requires a restart.

```bash
python -m sglang.srt.live_update prepare --admin-key "$ADMIN_KEY" --base-digest "$BASE" --file "$EDIT=python/sglang/$EDIT"
```

For an in-process plan, set `TX` to the returned nonempty `tx_id` and run
the following command while the engine is idle.

```bash
python -m sglang.srt.live_update commit --admin-key "$ADMIN_KEY" --base-digest "$BASE" --tx-id "$TX"
```

- `rollback --tx-id "$TX"` cancels a pending prepare. After commit, use
  `rollback --base-digest "$NEW_BASE"` with the current digest and no transaction ID.
- A warm or weight restart requires `restart --base-digest "$BASE" --file "$EDIT=python/sglang/$EDIT"`.
  You can also restart on a retained tree using `--target-digest`. Full restart
  requires a new launcher process using the intended source version.
- Requests already running (including streams) cause a mutating operation to
  return busy. New inference requests receive HTTP 503 while the update runs.
  The authenticated `POST /live_update` endpoint remains available for status.
- Single-node NVIDIA CUDA TP with one tokenizer and one detokenizer is supported.
  Online graph reconstruction is enabled for full or disabled decode and
  breakable or disabled prefill. Other graph combinations use conservative
  restarts. Persistent graph archives and PD role switching are incompatible.
- The HTTP parent keeps its tokenizer, serving handlers, and bound sockets
  during a warm restart. Replacement schedulers and the detokenizer import
  the committed tree. The server can refresh a daemon it launched with
  `--weight-cache-mode daemon`. An external client-mode daemon cannot be
  refreshed by the server. Requests requiring that refresh are rejected
  before worker teardown. Use `restart --force-reload-weights` with a retained
  digest or a file change to require a fresh weight generation explicitly.

## Source history

The parent keeps the launch version, the current version and up to eight
additional source versions. Unchanged files share immutable bytes. The eight
latest live commits can be undone in order. Their rollback targets take
priority over other versions, including comment-only edits. When the window
fills, the oldest unprotected version expires. A restart on a different
version clears the undo stack and keeps the launch version available.

Check `status.rollback_depth` for the remaining undo steps and
`status.retained_versions` for the number of distinct versions in memory.
`status.updates` still tracks the net number of live updates. If an old
digest has expired, submit the files again or restart on the launch digest.
An unknown digest fails before the worker group is stopped.

## Verify through the real endpoint

```bash
python test/manual/entrypoints/live_update_launch.py --model-path "$MODEL_PATH" --tp 1
```

The smoke test uses a local Qwen3 checkpoint, launches an authenticated server,
checks actual token IDs after a runtime edit and a graph edit, rolls each back,
then exercises worker replacement and a new planning request. Add `--daemon`
for managed cache reuse and forced refresh, or `--kernel` for the TRTLLM MHA
Triton example on B200. This uses the standard API without a test bootstrap or
a special cache-flush handler.

## Design Summary (v3 Hardened Architecture)

1. **Always-On Monitoring (`Mode A`) + Triton Runtime Provenance + Permanent `disarm()` Gap Latch**:
   - Python 3.12 `sys.monitoring` (`PY_START | PY_UNWIND`) is armed across `HTTP`, `Detokenizer`, all `TP Ranks`, and `WeightCacheDaemon` from process start, alongside an idempotent lazy `JITFunction.run` hook recording live Triton kernel launches and reachable cross-file `@triton.jit` device helpers into `StageRecord.functions` / `loaded_kernels`.
   - After the built-in warmup, the parent seals startup coverage and requests rank and detokenizer snapshots over the normal control channel. Monitoring stays armed. Skipping warmup can lead to conservative plans until a test request exercises the required stages.
   - Calling `recorder.disarm()` disables general function monitoring and **permanently latches `StageRecord.monitoring_gap = True`** on that process: any subsequent `/live_update` automatically falls back to conservative restart (`WARM_RESTART` for Rank/Detokenizer, `FULL_RESTART` for HTTP, `WEIGHT` + `reload_weights=True` for WeightCacheDaemon) until the process is replaced.
2. **Observed-Only Live Swap + Live Object Validation + Fail-Fast Daemon Refresh**:
   - In-process `swap.apply()` runs **only on rank processes** and **only** for compatible edits with recorded rank observations (`obs != {}`), after live pre-mutation validation of actual `fn.__defaults__`, `fn.__kwdefaults__` (rejecting mutable containers while allowing `Enum`, `torch.dtype`, `type`, `object()` sentinels), and `fn.__closure__` cells.
   - `WarmRestartCoordinator` validates daemon refresh requirements **before stopping the watchdog or killing workers**, failing fast if `reload_weights=True` (or a weight digest mismatch) lacks `refresh_weight_daemon_fn`.
   - Unobserved cold worker functions (`obs == {}`), structural changes, container-cache writers, and newly added `.py` files conservatively escalate to `WARM_RESTART` (HTTP stays up, workers respawn and can reuse an attached weight cache if its code digest matches and `reload_weights=False`).
   - Source files registered via `recorder.record_code_as_data(path)` invalidate on **raw-byte changes before the AST no-op shortcut**.
   - True HTTP/parent edits escalate to `FULL_RESTART`; weight/quantization/LoRA/RoPE producer changes set `reload_weights=True` independently of restart level.

## Explicit Boundaries & Usage Rules

The following remaining dynamic Python / CUDA edge cases are handled by explicit developer rules rather than speculative static heuristics:

1. **Supported Configurations**: Single-node TP (`dp_size == 1`), Python 3.12+, development/debugging only, with canonical `typing.TYPE_CHECKING` kept `False` at runtime. Unsupported modes (e.g., speculative decoding) are rejected at launch validation.
2. **Cross-Module Plain-Dict / Closure Caches**:
   - `@functools.lru_cache` / `@functools.cache` wrappers in loaded `sglang.*` modules are cleared automatically on swap/rebuild (`stages.clear_sglang_lru_caches()`).
   - Functions that mutate same-file module-level mutable containers (`dict`/`defaultdict`/`set`/`list`) or `self.*cache*` attributes are conservatively escalated to `WARM_RESTART` by `differ.py`.
   - If a function's return value is stored **cross-module** in an unregistered plain `dict`, global, or closure, register a callback via `ResetRegistry.register_reset()` or trigger a manual worker restart:
     `POST /live_update {"phase": "restart", "target_digest": "<active_digest>"}` (or pass `"files": {...}`).
3. **Uninstrumented Source-as-Data Readers**:
   - Explicit source consumers should call `recorder.record_code_as_data(path)` (raw-byte changes then automatically force restart).
   - If an edit changes code read by an uninstrumented `inspect.getsource()` or `Path.read_bytes()` consumer, trigger `phase="restart"`.
4. **Custom Precomputed Buffers Outside `Stage.WEIGHTS`**:
   - If you edit a custom tensor-computation formula outside `Stage.WEIGHTS` and outside weight/quant/LoRA/config directories, force a fresh weight generation via:
     `POST /live_update {"phase": "restart", "target_digest": "<active_digest>", "force_reload_weights": true}`.
5. **Newly Added `.py` Files**:
   - Adding a new worker `.py` file always triggers at least `WARM_RESTART` on the first commit (or `FULL_RESTART` for HTTP packages; `reload_weights=True` for weight/model-registry paths) so `pkgutil` / dynamic registries discover it cleanly.
   - Once the fresh worker executes the new functions during your test request, subsequent body edits qualify for in-process `RUNTIME` / `MODEL_FORWARD` live updates automatically.

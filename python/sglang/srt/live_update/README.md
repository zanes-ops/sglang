# Live Update for SGLang development

Try a sampler fix on a running model without reloading weights or recapturing graphs.
For a forward or kernel change, keep the workers and rebuild the affected graphs.
Live Update applies edits from your checkout to an isolated server copy.

Use an idle, private server with one trusted writer. **The admin key permits code execution.**
Developers and coding agents should read the [editing rules](#editing-rules-for-developers-and-agents) first.

## What can I reuse?

The engine checks the diff and observed execution stages. Before applying its plan, ask
**would a cold start build different state that the next request will read?**

| Plan | Action | Reused resources |
|---|---|---|
| Swap only | Publish source for a later import or a non-executable edit | Running code and resources |
| Runtime | Swap functions and flush managed caches as needed | Processes, weights and CUDA graphs |
| Model Forward | Replace forward or kernel code, rebuild affected backends and recapture graphs | Processes and compatible weights |
| Warm restart | Run `sglang_trial restart` to rebuild workers | HTTP, TokenizerManager and any compatible weight snapshot |
| Full restart | Start a new server from the checkout and initialize a fresh client | Only compatible external resources |

[Weight refresh](#weight-cache) is a separate choice. A live plan cannot guarantee cold-start equivalence.

## Try one edit

Use Python 3.12+, an NVIDIA GPU and an installed SGLang development environment.
Set `MODEL` to a local text checkpoint. Run from the repository root on one node
without speculation, LoRA or persistent graph archives. Tensor parallelism is supported.

```bash
export PYTHONPATH="$PWD/python${PYTHONPATH:+:$PYTHONPATH}"
export SGLANG_ADMIN_API_KEY="$(python3 -c 'import secrets; print(secrets.token_hex(32))')"
export LU_STATE="$(mktemp -d)"
python3 -m sglang.launch_server --model-path "${MODEL:?Set MODEL first}" \
    --enable-live-update --host 127.0.0.1 --port "${SGLANG_PORT:-30000}" &
server_pid=$!
```

Once ready, initialize the [client](../../../../examples/live_update/iterate.py) **before editing**.
Keep the same shell. Each server needs a fresh private `LU_STATE` outside the repo for its snapshot.

```bash
sglang_trial() { python3 examples/live_update/iterate.py "$@"; }
sglang_trial init
sglang_sample() {
    curl -fsS "http://127.0.0.1:${SGLANG_PORT:-30000}/generate" \
        -H 'Content-Type: application/json' \
        -d '{"text":"The capital of France is","return_logprob":true,"sampling_params":{"temperature":0,"max_new_tokens":3}}'
}
sglang_sample
```

In `python/sglang/srt/managers/tokenizer_manager.py`, add the second line to
`TokenizerManager.add_logprob_to_meta_info`.

```diff
         meta_info["output_token_logprobs"] = state.output_token_logprobs
+        meta_info["live_update_probe"] = True
```

1. Run `sglang_trial check`. Expect `Runtime` targeting HTTP. Run `sglang_trial apply`.
2. Run `sglang_sample` twice. Expect `meta_info.live_update_probe` and unchanged token IDs.
3. Run `sglang_trial undo` and repeat the request. The marker should disappear.
   Remove the probe line from the checkout. Stop the server with `kill "$server_pid"`.

## Editing rules for developers and agents

1. **Submit the whole change.** Start with the clearest implementation and include affected callers.
   Plain helpers and trailing optional arguments with immutable defaults often work directly.
   Review the files from `sglang_trial check`. Leave unrelated import cleanup for later.
2. **Reuse existing names.** If a new import of `cdiv` is blocked and the file already uses
   `import sglang.srt.utils.common as common`, try `common.cdiv(tokens, page_size)`.
   Consider a local absolute import only when import timing and side effects can stay equivalent.
3. **Preserve behavior.** Rewrite only if every diagnostic allows `REWRITE`. Recheck the full patch
   after each attempt, at most twice and within the reported limit. Preserve dispatch, validation,
   side effects and kernel ABI. If unsure, keep the original design and follow the restart plan.
4. **Follow state across requests.** A saved function can see new code while a saved result stays old.
   Check cached values, registrations and writes through views of shared buffers. Even with a live
   plan, restart workers for stale worker state or the service for stale frontend or unknown state.
5. **Verify first use and reuse.** Warm a key before editing. Test that key and a new one after apply
   and undo. Exercise the changed branch and graph replay. Remove probes and compare the selected
   revision with an independent cold start using the same requests, batching and prefix reuse,
   with Live Update and Weight Cache off.

**Undo covers the last server revision and client snapshot.** It leaves your checkout intact
and cannot reverse arbitrary writes. Changing `cache.setdefault(key, 2)` to use 3 can leave
old keys at 2. Undo can leave new keys at 3. Invalidate both sets or restart the owner.
If the client reports no changes, stop. Undo could revert an earlier trial.

## Weight Cache

Use `--weight-cache-mode off` (default) for a simple trial, `daemon` to reuse weights across
worker restarts, or `client` to attach to an external daemon. Never mutate shared weights in place.
If fresh loading could change tensors, packing or scales, request new weights. For an embedded
daemon run `sglang_trial restart --reload-weights`. For an external daemon stop attached engines,
refresh the producer and reconnect. Honor a full restart if required.

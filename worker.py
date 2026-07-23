#!/usr/bin/env python3
"""
worker.py — runs ONE (cache_type x context_length x phase) memory-benchmark
cell for mlx-lm GitHub issue #1587 ("QuantizedKVCache shows higher peak memory
than fp16 KVCache") as a standalone subprocess.

This is intentionally invoked as a fresh `python3` process per cell (see
driver.py) so that no allocator/model state is shared between measurements.

Methodology (reproduced from the published GitHub comment on issue #1587):

  - Model: mlx-community/Llama-3.2-3B-Instruct-4bit
  - QuantizedKVCache(group_size=64, bits=8) built via KVCache.to_quantized()
    at offset 0 (quantized from the start, same as the original repro) --
    i.e. an empty fp16 KVCache is converted to quantized BEFORE any tokens
    are processed.
  - Each (cache type x context length x phase) cell is its own fresh
    subprocess.
  - Prefill-only: run the model over the full prompt once using the same
    chunked loop generate_step() uses internally (prefill_step_size=2048),
    reset peak memory right before, capture right after. This populates the
    cache and samples the first token -- no additional generation.
  - Decode-only: run that same prefill unmeasured, then reset peak memory,
    then run exactly 30 single-token decode steps off the populated cache,
    capture peak after.
  - Context lengths of interest: 255/256/257 and 8191/8192/8193 -- the
    256-token chunk-resize boundaries for KVCache/QuantizedKVCache
    (`step = 256` in mlx_lm/models/cache.py).

IMPORTANT DEVIATION FROM A NAIVE `generate_step(..., max_tokens=1)` REUSE
---------------------------------------------------------------------------
mlx_lm.generate.generate_step() is NOT used directly here, even though the
task brief suggested preferring it if "directly reusable". It isn't, for a
correctness-relevant reason discovered while reading the current source
(mlx_lm/generate.py):

    y, logprobs = _step(input_tokens=prompt, ...)   # samples token 1
    mx.async_eval(y, logprobs)
    n = 0
    while True:
        if n != max_tokens:
            next_y, next_logprobs = _step(y)         # <-- kicks off token 2
            mx.async_eval(next_y, next_logprobs)      #     BEFORE token 1
            ...                                       #     is ever yielded
        if n == 0:
            mx.eval(y)
        if n == max_tokens:
            break
        yield y.item(), logprobs
        ...

generate_step() always computes one decode step *ahead* of what it yields
(for pipelining/throughput). Even with `max_tokens=1`, by the time the
caller receives the first token, a second `_step()` (a real decode step,
with its own quantize_cache_fn() call and forward pass) has already been
dispatched via `mx.async_eval`. That is real compute work queued against
the same peak-memory counter, and it happens *before* the generator ever
yields control back to a caller who might want to call
`mx.get_peak_memory()`. Using `generate_step(..., max_tokens=1)` for the
"prefill-only, no additional generation" phase would therefore silently
contaminate the prefill measurement with a chunk of decode-phase memory,
undermining the entire point of measuring the two phases separately.

Because of this, worker.py reimplements just the two primitives
generate_step() itself uses internally, faithfully:
  1. The chunked prefill loop (identical semantics to the
     `while total_prompt_tokens - prompt_processed_tokens > 1` loop in
     generate_step, including passing `prefill_step_size` sized chunks and
     `mx.clear_cache()` between chunks).
  2. The final single-token forward/sample step used both to sample the
     first token after prefill (`_step` equivalent) and for each of the 30
     decode steps -- but executed **synchronously** (eval'd immediately, no
     look-ahead) so that `mx.reset_peak_memory()` / `mx.get_peak_memory()`
     calls bracket exactly the work the methodology describes and nothing
     more.

This is not a "different methodology" -- it is the same chunking and the
same per-step forward-pass logic generate_step() runs, just without the
generator's one-step-ahead pipelining, which is a throughput optimization
irrelevant to (and actively harmful for) a peak-memory phase boundary.

PHASE B: --presize (per Philip's M5 counter-check on the live thread)
---------------------------------------------------------------------------
Philip ran the presize discriminator on his own M5 and found presizing only
removed ~3.8% of the prefill inversion there -- suggesting (on his rig) the
transient lives mostly in the unfused quantized-attention path, not in
QuantizedKVCache.update_and_fetch's resize churn. He struck his own
geometric-growth fix suggestion pending Rajan's confirmation/refutation on
his own hardware.

--presize implements exactly the technique he specified: a per-instance
override of the QuantizedKVCache class attribute `step` (normally 256,
see models/cache.py), set high enough that the first allocation already
covers the whole prompt+decode window, so update_and_fetch's expand branch
is never taken during the run:

    for c in cache:
        c.step = ceil((context + DECODE_STEPS) / 256) * 256

This only makes sense for QuantizedKVCache (KVCache's plain fp16 resize is
not what's under test here), so --presize is a no-op for --cache-type fp16
cells.

To get corroborating evidence beyond the peak-memory number alone (matching
Philip's "logged 3-4 live capacity-growth events each" / "zero growth
events" presized reporting style), worker.py also counts real expand
events during the measured region of each cell. Per the exact branch
QuantizedKVCache.update_and_fetch uses to decide whether to grow storage:

    self.keys is None or (prev + num_steps) > self.keys[0].shape[-2]

an "expand" event is counted only when this condition is true AND
self.keys was already non-None going in -- i.e. the very first allocation
(self.keys is None) is normal initialization, not "growth", and is
deliberately excluded from the count. This is implemented by monkeypatching
each QuantizedKVCache instance's update_and_fetch (instance-level attribute
shadowing, restored afterward) for the duration of the measured region only
-- the same region mx.reset_peak_memory()/mx.get_peak_memory() bracket, so
the resize-event count and the peak-memory number always describe the same
phase.
"""

import argparse
import json
import math
import sys
import time
import traceback
from pathlib import Path

MODEL_ID = "mlx-community/Llama-3.2-3B-Instruct-4bit"
FILLER_TEXT = "The quick brown fox jumps over the lazy dog. "
PREFILL_STEP_SIZE = 2048
DECODE_STEPS = 30
KV_GROUP_SIZE = 64
KV_BITS = 8
RESIZE_STEP_BOUNDARY = 256  # QuantizedKVCache/KVCache class-attribute `step`


def build_prompt_tokens(tokenizer, target_length: int):
    """
    Replicate the original bug-report's prompt construction: repeat filler
    text, tokenize, and slice to exactly `target_length` tokens.
    """
    text = FILLER_TEXT
    ids = tokenizer.encode(text, add_special_tokens=True)
    # Keep repeating the filler text (re-tokenizing the growing string, not
    # concatenating token ids) until we have at least target_length tokens,
    # matching the "repeat filler text, tokenize" pattern from the original
    # repro rather than naively tiling token ids.
    while len(ids) < target_length:
        text += FILLER_TEXT
        ids = tokenizer.encode(text, add_special_tokens=True)
    ids = ids[:target_length]
    assert len(ids) == target_length, (
        f"failed to build exact-length prompt: got {len(ids)}, wanted {target_length}"
    )
    return ids


def compute_presize_step(context: int, decode_steps: int = DECODE_STEPS) -> int:
    """
    Philip's presize formula: >= prompt length + the fixed decode window
    this harness always uses, rounded up to a multiple of 256.
    """
    total = context + decode_steps
    return math.ceil(total / RESIZE_STEP_BOUNDARY) * RESIZE_STEP_BOUNDARY


def build_cache(model, cache_type: str, presize: bool = False, context: int = None):
    from mlx_lm.models.cache import make_prompt_cache

    prompt_cache = make_prompt_cache(model)
    if cache_type == "fp16":
        # --presize is a no-op for fp16: KVCache's plain resize churn is not
        # what Philip's discriminator is testing.
        return prompt_cache
    elif cache_type == "quantized":
        # "QuantizedKVCache(group_size=64, bits=8) built via to_quantized()
        # at offset 0" -- convert each layer's still-empty KVCache to a
        # QuantizedKVCache before any tokens are processed.
        quant_cache = [
            c.to_quantized(group_size=KV_GROUP_SIZE, bits=KV_BITS)
            for c in prompt_cache
        ]
        if presize:
            if context is None:
                raise ValueError("--presize requires --context to compute the step size")
            step = compute_presize_step(context)
            for c in quant_cache:
                c.step = step
        return quant_cache
    else:
        raise ValueError(f"unknown cache_type: {cache_type}")


def install_expand_counters(cache):
    """
    Monkeypatch each QuantizedKVCache instance in `cache` to count real
    "expand" events during whatever measured region the caller runs while
    this instrumentation is installed.

    An expand event is counted iff, at call time:
        self.keys is not None  AND  (prev + num_steps) > self.keys[0].shape[-2]
    which is exactly the branch condition QuantizedKVCache.update_and_fetch
    uses to decide whether to grow storage (see models/cache.py), minus the
    `self.keys is None` half of the OR -- the very first allocation is
    initialization, not growth, and is intentionally not counted.

    Returns (counts, restore):
      - counts: a list, one int per cache layer (non-QuantizedKVCache layers
        get a fixed 0 and are never wrapped), mutated in place as the
        instrumented calls happen.
      - restore(): removes the instance-level monkeypatch from every layer
        that was wrapped, restoring normal class-level dispatch.
    """
    from mlx_lm.models.cache import QuantizedKVCache

    counts = [0] * len(cache)
    wrapped_indices = []

    for idx, c in enumerate(cache):
        if not isinstance(c, QuantizedKVCache):
            continue

        orig = type(c).update_and_fetch  # unbound function off the class

        def make_wrapped(c=c, orig=orig, idx=idx):
            def wrapped(keys, values):
                had_keys = c.keys is not None
                if had_keys:
                    prev = c.offset
                    num_steps = keys.shape[2]
                    capacity = c.keys[0].shape[-2]
                    if (prev + num_steps) > capacity:
                        counts[idx] += 1
                return orig(c, keys, values)

            return wrapped

        c.update_and_fetch = make_wrapped()
        wrapped_indices.append((idx, c))

    def restore():
        for _, c in wrapped_indices:
            if "update_and_fetch" in c.__dict__:
                del c.__dict__["update_and_fetch"]

    return counts, restore


def run_prefill(model, prompt_ids, prompt_cache, prefill_step_size=PREFILL_STEP_SIZE):
    """
    Faithful port of generate_step()'s chunked prefill loop plus the final
    single forward/sample step that produces the first token. Returns the
    first sampled token id (int).

    Mirrors mlx_lm/generate.py generate_step(): the while-loop processes
    all but the last token of the prompt in chunks of at most
    prefill_step_size, then a final forward pass over the remaining
    token(s) samples the first output token via greedy argmax (the
    default sampler generate_step() uses when none is supplied).
    """
    import mlx.core as mx

    prompt = mx.array(prompt_ids)
    total_prompt_tokens = len(prompt)
    processed = 0

    while total_prompt_tokens - processed > 1:
        remaining = (total_prompt_tokens - processed) - 1
        n_to_process = min(prefill_step_size, remaining)
        model(prompt[:n_to_process][None], cache=prompt_cache)
        mx.eval([c.state for c in prompt_cache])
        processed += n_to_process
        prompt = prompt[n_to_process:]
        mx.clear_cache()

    # Final step: forward pass over the last remaining token(s), sample the
    # first token greedily (argmax), matching generate_step()'s default
    # sampler (`sampler or (lambda x: mx.argmax(x, axis=-1))`).
    logits = model(prompt[None], cache=prompt_cache)
    logits = logits[:, -1, :]
    next_token = mx.argmax(logits, axis=-1)
    mx.eval(next_token, [c.state for c in prompt_cache])
    mx.synchronize()
    return next_token


def run_decode_steps(model, prompt_cache, last_token, n_steps=DECODE_STEPS):
    """
    Run n_steps single-token decode steps off an already-populated cache,
    synchronously (one full eval + synchronize per step) so that no
    speculative/pipelined work bleeds across the measurement boundary.
    """
    import mlx.core as mx

    token = last_token
    for _ in range(n_steps):
        logits = model(token[None], cache=prompt_cache)
        logits = logits[:, -1, :]
        token = mx.argmax(logits, axis=-1)
        mx.eval(token, [c.state for c in prompt_cache])
    mx.synchronize()
    return token


def main():
    parser = argparse.ArgumentParser(
        description="Run one memory-benchmark cell for mlx-lm issue #1587."
    )
    parser.add_argument(
        "--cache-type", required=True, choices=["fp16", "quantized"]
    )
    parser.add_argument("--context", required=True, type=int)
    parser.add_argument("--phase", required=True, choices=["prefill", "decode"])
    parser.add_argument("--out", required=True, type=str)
    parser.add_argument(
        "--presize",
        action="store_true",
        help=(
            "Phase B: override QuantizedKVCache.step so the first allocation "
            "already covers context+decode_steps, rounded up to a multiple "
            "of 256, so update_and_fetch never takes the expand path. "
            "No-op for --cache-type fp16."
        ),
    )
    parser.add_argument(
        "--model", default=MODEL_ID, help=f"Model id/path. Default: {MODEL_ID}"
    )
    parser.add_argument(
        "--prefill-step-size",
        type=int,
        default=PREFILL_STEP_SIZE,
        help=(
            "Chunk size for the prefill loop (default matches generate_step()'s "
            "default of 2048). Added for the chunk-size-scaling experiment "
            "testing whether peak memory scales with prefill_step_size, as "
            "predicted by the unfused quantized-attention theory (see "
            "chunksize_sweep.py)."
        ),
    )
    args = parser.parse_args()

    try:
        import mlx.core as mx
        import mlx_lm

        from mlx_lm import load as mlx_load

        t0 = time.time()
        model, tokenizer = mlx_load(args.model)
        load_time = time.time() - t0

        prompt_ids = build_prompt_tokens(tokenizer, args.context)
        prompt_cache = build_cache(
            model, args.cache_type, presize=args.presize, context=args.context
        )
        presize_step = (
            compute_presize_step(args.context)
            if (args.presize and args.cache_type == "quantized")
            else None
        )

        # Resize-event instrumentation is only meaningful for quantized
        # cells (that's what --presize acts on); fp16 cells report None.
        track_resize = args.cache_type == "quantized"

        if args.phase == "prefill":
            if track_resize:
                counts, restore = install_expand_counters(prompt_cache)
            mx.reset_peak_memory()
            t0 = time.time()
            run_prefill(
                model, prompt_ids, prompt_cache,
                prefill_step_size=args.prefill_step_size,
            )
            elapsed = time.time() - t0
            peak_bytes = mx.get_peak_memory()
            if track_resize:
                restore()
        elif args.phase == "decode":
            # Prefill runs unmeasured and uninstrumented first, to populate
            # the cache -- resize events during this unmeasured region are
            # not what the decode-phase row is about.
            last_token = run_prefill(
                model, prompt_ids, prompt_cache,
                prefill_step_size=args.prefill_step_size,
            )
            if track_resize:
                counts, restore = install_expand_counters(prompt_cache)
            mx.reset_peak_memory()
            t0 = time.time()
            run_decode_steps(model, prompt_cache, last_token)
            elapsed = time.time() - t0
            peak_bytes = mx.get_peak_memory()
            if track_resize:
                restore()
        else:
            raise ValueError(f"unknown phase: {args.phase}")

        if track_resize:
            resize_events = counts[0] if counts else 0
            resize_events_total_across_layers = sum(counts)
            resize_events_num_cache_layers = len(counts)
            resize_events_per_layer_uniform = all(c == resize_events for c in counts)
        else:
            resize_events = None
            resize_events_total_across_layers = None
            resize_events_num_cache_layers = None
            resize_events_per_layer_uniform = None

        result = {
            "cache_type": args.cache_type,
            "context": args.context,
            "phase": args.phase,
            "peak_bytes": peak_bytes,
            "peak_gb": peak_bytes / 1e9,
            "elapsed_seconds": elapsed,
            "model_load_seconds": load_time,
            "model": args.model,
            "kv_group_size": KV_GROUP_SIZE if args.cache_type == "quantized" else None,
            "kv_bits": KV_BITS if args.cache_type == "quantized" else None,
            "prefill_step_size": args.prefill_step_size,
            "decode_steps": DECODE_STEPS if args.phase == "decode" else None,
            "presize": bool(args.presize and args.cache_type == "quantized"),
            "presize_step": presize_step,
            # resize_events is the representative (layer-0) count of real
            # expand events during THIS cell's measured region (prefill
            # region for phase=="prefill", the 30 decode steps for
            # phase=="decode"); see install_expand_counters() docstring for
            # the exact condition counted, and the module docstring's
            # "PHASE B" section for why layer 0 is used as representative.
            "resize_events": resize_events,
            "resize_events_total_across_layers": resize_events_total_across_layers,
            "resize_events_num_cache_layers": resize_events_num_cache_layers,
            "resize_events_per_layer_uniform": resize_events_per_layer_uniform,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "mlx_version": mx.__version__,
            "mlx_lm_version": getattr(mlx_lm, "__version__", None),
            "issue": "ml-explore/mlx-lm#1587",
            "prompt_token_count": len(prompt_ids),
        }

        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(result, f, indent=2)
            f.write("\n")

        presize_note = (
            f" presize_step={presize_step}" if result["presize"] else ""
        )
        resize_note = (
            f" resize_events={resize_events}" if resize_events is not None else ""
        )
        print(
            f"[worker] OK cache_type={args.cache_type} context={args.context} "
            f"phase={args.phase} presize={result['presize']}{presize_note} "
            f"peak_gb={result['peak_gb']:.4f}{resize_note} "
            f"elapsed={elapsed:.2f}s -> {out_path}",
            file=sys.stderr,
        )
        sys.exit(0)

    except Exception as e:
        print(
            f"[worker] FAILED cache_type={args.cache_type} context={args.context} "
            f"phase={args.phase}: {type(e).__name__}: {e}",
            file=sys.stderr,
        )
        traceback.print_exc(file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()

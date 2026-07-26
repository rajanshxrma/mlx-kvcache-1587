# mlx-lm QuantizedKVCache peak-memory investigation (issue #1587)

Full benchmark harness, raw data, and a correctness-verified prototype for the investigation on
[ml-explore/mlx-lm issue #1587](https://github.com/ml-explore/mlx-lm/issues/1587)
("QuantizedKVCache shows higher peak memory than fp16 KVCache"), run on Apple Silicon (M1, 16GB).

## Summary of findings

1. **The inversion is real and reproduces** across contexts and hardware. This repo's data was collected on
   a base Apple M1 MacBook Pro (16GB unified memory) -- notably smaller/older than the original issue's M4
   Max/128GB report or the maintainer's M5 Max run -- and the same inversion, at closely matching magnitude,
   shows up there too. That three very different Apple Silicon generations (M1/M4 Max/M5 Max) and memory
   sizes (16GB-128GB) all reproduce it is a stronger corroboration than any single rig, and rules out a
   machine-specific explanation.
2. **It is not caused by `QuantizedKVCache`'s cache-growth/resize policy.** Forcing zero cache resizes
   during prefill (the "presize" experiment) closes only ~1.5% of the inversion on this machine (~3.8% on
   an independent M5 rig) — nowhere near enough to explain it.
3. **It is caused by the unfused quantized-attention path materializing the full attention-score matrix.**
   `quantized_scaled_dot_product_attention` (`mlx_lm/models/base.py`) computes
   `scores = mx.quantized_matmul(...)` → `softmax` → `mx.quantized_matmul(...)` with no tiling, unlike the
   fp16 path's fused `mx.fast.scaled_dot_product_attention`. Varying the prefill chunk size
   (`prefill_step_size`) at fixed context confirms this directly: quantized peak memory scales with chunk
   size while fp16 stays flat, and the predicted scores-tensor size (`n_kv_heads × n_repeats × L_chunk ×
   context × 4 bytes`) matches the measured delta to within 1%.
4. **A pure-Python blockwise (flash-attention-style) rewrite is numerically correct and can eliminate the
   inversion**, but only if each block is forced to evaluate (`mx.eval`) before the next one starts — MLX's
   lazy evaluation otherwise keeps every block's intermediates alive simultaneously, making a naive
   Python-level tiling *worse* than the current implementation, not better. The forced-eval version also
   runs about 2x slower due to per-block dispatch overhead.
5. **Conclusion: the real fix is a fused Metal kernel for quantized attention** (the quantized analog of
   `mx.fast.scaled_dot_product_attention`), not a Python-level patch to `mlx-lm`. The blockwise prototype in
   this repo is a proof-of-mechanism and a correctness reference, not a proposed merge.

**Security scope:** current evidence is limited to same-process numerical correctness/test determinism and
peak-memory behavior. There is no evidence of cross-process disclosure, arbitrary code execution, sandbox
escape, or any other cybersecurity boundary failure. This is not a cybersecurity vulnerability report.

One known, flagged discrepancy: the original issue thread reported a memory-inversion sign flip exactly at
context=257 tokens (a cache-resize boundary effect at small scale). This repo's from-scratch harness
reproduces the *resize-event timing* at that boundary exactly (0/0/1 expand events at context 255/256/257,
confirmed by instrumentation) but not the reported sign of the small peak-memory delta there. That effect
is roughly two orders of magnitude smaller than the 8k-context result this investigation is actually about,
is sensitive to exact evaluation-timing choices in a prefill loop that has to reimplement `generate_step()`
(see below for why), and the original measurement script no longer exists to diff against. Status:
**original-harness-only, unreproduced, immaterial to the verdict** -- flagged here for transparency; none
of the conclusions above depend on it.

## What this measures

For each `(cache_type, context_length, phase)` combination:

- **cache_type**: `fp16` (`KVCache`) or `quantized`
  (`QuantizedKVCache(group_size=64, bits=8)`, built by converting a fresh,
  empty `KVCache` via `.to_quantized(group_size=64, bits=8)` **before** any
  tokens are processed -- i.e. quantized from offset 0, matching the
  original bug repro).
- **context_length**: `255, 256, 257, 8191, 8192, 8193` -- the tokens
  immediately below/at/above the 256-token chunk boundary, at both a small
  context and a large (~8k) context.
- **phase**:
  - `prefill` -- peak memory of processing the full prompt once (chunked,
    `prefill_step_size=2048` by default, matching `generate_step()`'s internal
    chunking) and sampling the first token. No further generation.
  - `decode` -- the same prefill runs first, unmeasured, to populate the
    cache; peak memory is then reset and measured over exactly 30
    single-token decode steps off that populated cache.

Peak memory is captured via `mx.reset_peak_memory()` / `mx.get_peak_memory()`
(bytes; reported here as GB via `/ 1e9`).

Each cell runs in its own fresh `python3` subprocess (see `worker.py`), so
there is no shared MLX allocator state, cached model weights, or leftover
peak-memory counters between measurements.

## Results

### Phase A — baseline reproduction (24 cells: 2 cache types × 6 contexts × 2 phases)

| context | phase | fp16 GB | q8 GB | delta |
|---|---|---|---|---|
| 255 | prefill | 2.095 | 2.049 | -0.045 |
| 256 | prefill | 2.095 | 2.050 | -0.045 |
| 257 | prefill | 2.107 | 2.099 | -0.008 |
| 8191 | prefill | 3.284 | 4.287 | **+1.003 (+30.5%)** |
| 8192 | prefill | 3.284 | 4.288 | **+1.004 (+30.6%)** |
| 8193 | prefill | 3.284 | 4.289 | **+1.005 (+30.6%)** |
| 255 | decode | 1.908 | 1.851 | -0.057 |
| 8191 | decode | 3.160 | 2.521 | -0.639 (q8 lower) |
| 8192 | decode | 3.160 | 2.521 | -0.639 (q8 lower) |
| 8193 | decode | 2.780 | 2.335 | -0.445 (q8 lower) |

Full table: `results_phaseA.json`. The 8k-context prefill inversion (+30.5%) and the decode-side memory
*saving* (quantized lower than fp16) both reproduce the original issue report closely.

### Phase B — presize discriminator (18 cells)

Forcing the `QuantizedKVCache` step size to eliminate all resize/expand events during prefill:

| context | unpatched inversion | presized inversion (0 resize events) | % of inversion closed |
|---|---|---|---|
| 8191 | +1.003 GB | +0.988 GB | 1.5% |
| 8192 | +1.004 GB | +0.989 GB | 1.5% |
| 8193 | +1.005 GB | +0.990 GB | 1.5% |

Resize events (instrumented via `install_expand_counters`) went from 3-4 (unpatched) to 0 (presized) —
confirmed the resize path was genuinely eliminated. It barely moved the memory number. **Cache-growth
policy is not the cause.** Full table: `results_phaseB.json`.

### Chunk-size scaling — the smoking gun

Prefill peak memory at fixed context=8192, varying `prefill_step_size`:

| chunk size | quantized peak GB | fp16 peak GB (control) |
|---|---|---|
| 512 | 3.072 | 3.175 |
| 1024 | 3.821 | 3.290 |
| 2048 | 4.288 | 3.284 |

The quantized path scales strongly with chunk size (3.07 → 4.29 GB); the fp16 control stays flat, as
expected for a fused kernel that never materializes a chunk-sized score buffer. At chunk=512, **the
inversion disappears** — quantized peak drops below fp16.

The predicted size of the dominant transient (one layer's unfused attention-score tensor,
`n_kv_heads × n_repeats × L_chunk × context × 4 bytes`, for `mlx-community/Llama-3.2-3B-Instruct-4bit`'s
8 KV heads / 3 repeats / head_dim 128) at chunk 2048 vs 512, context 8192:

- chunk 2048: 8 × 3 × 2048 × 8192 × 4 bytes ≈ 1.611 GB; chunk 512 ≈ 0.403 GB → predicted delta **1.208 GB**
- measured delta (2048 − 512): 4.288 − 3.072 = **1.216 GB**

Predicted vs measured agree to within 1%. Full table: `results_chunksize_sweep.json`, raw cells in
`raw/chunksweep_*.json`.

**Immediate, no-code-change mitigation available today:** reducing `prefill_step_size` trades prefill
latency (more, smaller chunks) for a smaller quantized-attention peak-memory transient — useful for anyone
hitting OOM on long-context quantized-cache generation before any upstream fix ships.

### Blockwise (flash-attention-style) prototype

`blockwise_quant_attn_prototype.py` reimplements `quantized_scaled_dot_product_attention` with tiling over
the key/context dimension and an online (running) softmax, so the full `L_chunk × context` score matrix is
never materialized at once.

**Correctness:** verified tensor-for-tensor against the *existing* `quantized_scaled_dot_product_attention`
(not against unquantized attention — some divergence from true attention is expected from quantization
itself and isn't what's being tested) across causal-string, no-mask, boolean-array, and additive-array mask
forms, and both non-GQA and GQA (`n_repeats=3`) head configurations. Max absolute difference ≤1e-6 across
all 8 published cases, well inside float32 tolerance. Full output is in
`correctness_check_output.txt`, reproducible via `python3 blockwise_quant_attn_prototype.py`. The regression
suite additionally covers fully masked boolean rows, 4-bit and 8-bit caches, and non-divisible tail blocks.

**Memory, at context=8192** (baseline: unfused quantized 4.288 GB, fp16 3.284 GB):

| block size | naive (lazy eval) | forced per-block `mx.eval` |
|---|---|---|
| 256 | 5.620 GB (worse) | **2.856 GB** |
| 512 | 5.793 GB (worse) | 2.969 GB |
| 1024 | 6.272 GB (worse) | 3.309 GB |

The naive lazy version is *worse* than the current implementation — MLX's lazy evaluation keeps every
block's intermediate graph nodes alive until the final `mx.eval`, so a Python-level tiling loop pays the
*sum* of all blocks' buffers rather than the peak of any one block. Only forcing evaluation after each
block makes the memory actually free between blocks, at which point smaller blocks reduce peak memory as
flash-attention theory predicts — down to 2.856 GB at block=256, *below* the fp16 baseline. The cost is
roughly 2x slower prefill from per-block Python dispatch overhead.

**This is why the conclusion above is "the real fix is a fused Metal kernel," not "here's a patch."** The
Python-level tiling proves the transient is boundable and confirms the mechanism, but a shippable fix needs
the tiling to happen inside a single fused kernel (as `mx.fast.scaled_dot_product_attention` already does
for fp16), not a Python loop fighting MLX's lazy evaluator. Raw cells: `raw/blockwise_*.json`.

## Files

- `worker.py` -- runs exactly one Phase A/B cell. See its module docstring for a
  detailed note on why it reimplements `generate_step()`'s chunked-prefill
  and per-token forward/sample logic rather than calling `generate_step()`
  directly (short version: `generate_step()` always computes one decode
  step *ahead* of what it yields, even with `max_tokens=1`, which would
  contaminate a "prefill only, no additional generation" measurement).
  Also supports `--presize` (Phase B) and `--prefill-step-size` (chunk-size sweep).
- `driver.py` -- orchestrates the full Phase A sweep and the Phase B `--phase-b`
  presize-comparison sweep, sequentially, with checkpoint-resume.
- `chunksize_sweep.py` -- runs the chunk-size scaling experiment.
- `blockwise_quant_attn_prototype.py` -- the blockwise/online-softmax attention
  implementation and its correctness check (`run_correctness_check`) against the
  existing quantized SDPA.
- `blockwise_worker.py` -- peak-memory measurement harness for the blockwise
  prototype (in-process monkeypatch, `--kv-block-size`, `--force-eval-per-block`).
- `raw/` -- one JSON file per measured cell across all four experiments.
- `results_phaseA.json`, `results_phaseB.json`, `results_chunksize_sweep.json` --
  merged results for each experiment.

## How to run

Requires a Python environment with `mlx` and `mlx-lm` installed (this was built and run against `mlx`
0.32.0 / `mlx-lm` 0.31.3, regular pip installs from PyPI -- not an editable/local-clone install, so the
exact upstream commit this ran against isn't pinned beyond the 0.31.3 release), and enough free memory to load
`mlx-community/Llama-3.2-3B-Instruct-4bit` and hold an ~8k-token KV cache (a few GB).

Full Phase A sweep (sequential, checkpoint-resumable -- safe to kill and rerun):

```bash
python3 driver.py
```

This can take 30-45+ minutes end to end (the 8k-context cells, especially decode, are slow) -- run it
detached/backgrounded rather than in a session that might get interrupted. It is checkpoint-resumable: an
interrupted run can simply be re-invoked with the exact same command and it will skip every cell whose
`raw/*.json` already exists and parses.

Phase B (presize discriminator):

```bash
python3 driver.py --phase-b
```

Restrict to a subset, preview without running, or run a single cell directly:

```bash
python3 driver.py --context 255 256 257 --phase prefill
python3 driver.py --dry-run
python3 worker.py --cache-type quantized --context 8192 --phase decode --out raw/quantized_ctx8192_decode.json
```

Cached cells are reused only when their scientific identity matches the requested cache type, context,
phase, model, prompt length, prefill chunk size, and presize mode. A mismatched receipt is reported and
left untouched rather than silently skipped or overwritten. For another model or environment, isolate its
receipts and merged results with `--run-dir`:

```bash
python3 driver.py --model another/model --run-dir runs/another-model
```

Chunk-size sweep:

```bash
python3 chunksize_sweep.py
```

Blockwise prototype correctness check + memory measurement:

```bash
python3 blockwise_quant_attn_prototype.py   # correctness check
python3 blockwise_worker.py --context 8192 --blockwise \
  --kv-block-size 256 --force-eval-per-block --out raw/blockwise_patched_ctx8192_block256_evalpb.json

# Fast receipt/parser checks plus the extended blockwise parity matrix
python3 -m unittest discover -s tests
```

## JSON schema (per-cell, Phase A/B)

```jsonc
{
  "cache_type": "fp16" | "quantized",
  "context": 8192,                  // target prompt length in tokens
  "phase": "prefill" | "decode",
  "peak_bytes": 5432100000,         // raw mx.get_peak_memory() reading
  "peak_gb": 5.4321,                // peak_bytes / 1e9
  "elapsed_seconds": 3.21,          // wall-clock time of the measured region only
  "model_load_seconds": 1.8,        // wall-clock time to load model+tokenizer (unmeasured region)
  "model": "mlx-community/Llama-3.2-3B-Instruct-4bit",
  "kv_group_size": 64,              // null for cache_type == "fp16"
  "kv_bits": 8,                     // null for cache_type == "fp16"
  "prefill_step_size": 2048,
  "decode_steps": 30,               // null for phase == "prefill"
  "presize": false,                 // Phase B: true iff --presize was passed AND cache_type == "quantized"
  "presize_step": null,             // Phase B: the overridden QuantizedKVCache.step value, else null
  "resize_events": null,            // Phase B: real expand events during the measured region (quantized only, else null)
  "timestamp": "2026-07-23T02:20:00+0000",
  "mlx_version": "0.32.0",
  "mlx_lm_version": "0.31.3",
  "issue": "ml-explore/mlx-lm#1587",
  "prompt_token_count": 8192        // actual length of the constructed prompt (sanity check == context)
}
```

## Environment this was run on

- Model: `mlx-community/Llama-3.2-3B-Instruct-4bit`
- `mlx` 0.32.0, `mlx-lm` 0.31.3 (regular `pip install` from PyPI, not an editable/local-clone install)
- Hardware: Apple M1, 16GB unified memory (MacBook Pro, `MacBookPro17,1`). Absolute peak-memory numbers are
  hardware/OS/driver dependent to some degree, but the *relative* comparison between `fp16` and `quantized`,
  and the scaling behavior with chunk size and context length, is the point of this benchmark and should
  reproduce on any
  Apple Silicon Mac with enough memory to load the model and hold an 8k-token KV cache.

## Provenance

This started from a split prefill/decode reproduction shared on
[ml-explore/mlx-lm#1587](https://github.com/ml-explore/mlx-lm/issues/1587), extended in collaboration with
[@PhilipJohnBasile](https://github.com/PhilipJohnBasile)'s presize-discriminator proposal on the same
thread, and carried forward with the chunk-size scaling experiment and blockwise prototype in this repo.

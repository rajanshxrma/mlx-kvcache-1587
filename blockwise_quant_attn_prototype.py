#!/usr/bin/env python3
"""
blockwise_quant_attn_prototype.py — prototype flash-attention-style
(blockwise, online-softmax) replacement for mlx_lm's
`quantized_scaled_dot_product_attention` (mlx_lm/models/base.py), built to
test whether tiling over the key/context dimension bounds the peak-memory
transient identified for mlx-lm issue #1587.

THIS IS A PROTOTYPE ONLY. It does not touch, import-shadow at package
level, or modify anything in the installed mlx_lm package. It
imports the *original* function from that installed package purely as a
reference to test correctness against, and (in the benchmark harness,
`run_blockwise_memory_check()` below) monkeypatches the module attribute
`mlx_lm.models.base.quantized_scaled_dot_product_attention` at runtime,
in-process, for the duration of one measurement -- nothing is written back
to disk in the mlx-lm clone.

Background / why this exists
-----------------------------
mlx_lm/models/base.py's `quantized_scaled_dot_product_attention` computes,
with no tiling over the key/context dimension:

    scores = mx.quantized_matmul(queries, *q_keys, transpose=True, ...)
    scores = mx.softmax(scores, axis=-1, precise=True)
    out = mx.quantized_matmul(scores, *q_values, transpose=False, ...)

`scores` has shape (B, n_kv_heads, n_repeats, L_chunk, context) -- for
Llama-3.2-3B-Instruct-4bit (8 kv heads, n_repeats=3, head_dim=128) at
prefill_step_size=2048 and context=8192, that single float32 buffer is
~1.6GB, by itself larger than the whole measured peak-memory inversion at
that context (see chunksize_sweep.py / results_chunksize_sweep.json for
the empirical test of this before this prototype was written).

This module implements the standard flash-attention tiling fix: iterate
over the key/value context dimension in blocks of `kv_block_size`, and
maintain a running (max, sum, weighted-output) online-softmax accumulator,
so the only score buffer ever materialized is (..., L_chunk, kv_block_size)
-- independent of the total context length.

Correctness contract
---------------------
Must match the EXISTING (unfused, non-blockwise) quantized attention
function's output within float32 tolerance -- not "true"
(non-quantized) attention. Some divergence from true attention is expected
from quantization and is NOT the thing being tested here; see
`run_correctness_check()`.

Handles:
  - GQA (n_repeats > 1) head-repeat reshaping, identically to the original.
  - mask == "causal" (string) -- generate_step()'s prefill masking case.
  - mask as an explicit mx.array -- both boolean (mx.bool_) and additive
    (float) forms.
  - the same group_size / bits quantized_matmul calls per block.
"""

import math
from typing import Tuple

import mlx.core as mx
from mlx.utils import tree_map

# Imported purely as the correctness reference / for monkeypatch restoration
# in the benchmark harness -- never mutated at import time.
from mlx_lm.models import base as mlx_lm_base


def quantized_scaled_dot_product_attention_blockwise(
    queries: mx.array,
    q_keys: Tuple[mx.array, mx.array, mx.array],
    q_values: Tuple[mx.array, mx.array, mx.array],
    scale: float,
    mask,
    group_size: int = 64,
    bits: int = 8,
    kv_block_size: int = 512,
    force_eval_per_block: bool = False,
) -> mx.array:
    """
    Drop-in (signature-compatible) replacement for
    mlx_lm.models.base.quantized_scaled_dot_product_attention that tiles
    over the key/context dimension with online (running) softmax instead
    of materializing the full (..., L, context) scores matrix at once.
    """
    if kv_block_size <= 0:
        raise ValueError(f"kv_block_size must be positive, got {kv_block_size}")

    B, n_q_heads, L, D = queries.shape
    n_kv_heads = q_keys[0].shape[-3]
    if n_kv_heads <= 0 or n_q_heads % n_kv_heads != 0:
        raise ValueError(
            f"query heads ({n_q_heads}) must be divisible by KV heads ({n_kv_heads})"
        )
    n_repeats = n_q_heads // n_kv_heads

    # Non-mutating (the original does `queries *= scale` in place, which
    # would corrupt a caller-held reference; correctness tests below rely
    # on both implementations being run against pristine, independently
    # scaled inputs).
    queries = queries * scale

    if n_repeats > 1:
        queries = mx.reshape(queries, (B, n_kv_heads, n_repeats, L, D))
        q_keys = tree_map(lambda x: mx.expand_dims(x, axis=-3), q_keys)
        q_values = tree_map(lambda x: mx.expand_dims(x, axis=-3), q_values)

    kL = q_keys[0].shape[-2]  # full key/context length (axis unaffected by
    # the expand_dims above -- it inserts a new
    # axis *before* axis -2, so context stays -2)

    is_causal_str = isinstance(mask, str)
    mask_arr = None
    if mask is not None and not is_causal_str:
        mask_arr = mask
        if n_repeats > 1 and mask_arr.ndim > 3:
            mask_arr = mx.expand_dims(mask_arr, -3)

    # Running online-softmax accumulators. Shape: everything but the last
    # axis matches queries' leading dims; m/l keep a trailing singleton
    # dim for broadcasting against per-block scores/columns.
    lead_shape = queries.shape[:-1]  # (..., L)
    m = mx.full(lead_shape + (1,), -mx.inf, dtype=mx.float32)
    l = mx.zeros(lead_shape + (1,), dtype=mx.float32)
    acc = mx.zeros(queries.shape[:-1] + (D,), dtype=mx.float32)

    n_blocks = math.ceil(kL / kv_block_size)
    for bi in range(n_blocks):
        blk_start = bi * kv_block_size
        blk_end = min(blk_start + kv_block_size, kL)

        keys_blk = tree_map(lambda x: x[..., blk_start:blk_end, :], q_keys)
        values_blk = tree_map(lambda x: x[..., blk_start:blk_end, :], q_values)

        block_scores = mx.quantized_matmul(
            queries, *keys_blk, transpose=True, group_size=group_size, bits=bits
        )
        masked_value = mx.array(mx.finfo(block_scores.dtype).min, dtype=mx.float32)
        block_scores = block_scores.astype(mx.float32)

        if is_causal_str:
            q_indices = mx.arange(kL - L, kL)
            k_indices = mx.arange(blk_start, blk_end)
            causal_blk = q_indices[:, None] >= k_indices[None]
            block_scores = mx.where(causal_blk, block_scores, masked_value)
        elif mask_arr is not None:
            mblk = mask_arr[..., :, blk_start:blk_end]
            if mask_arr.dtype == mx.bool_:
                block_scores = mx.where(mblk, block_scores, masked_value)
            else:
                block_scores = block_scores + mblk.astype(mx.float32)

        block_max = mx.max(block_scores, axis=-1, keepdims=True)
        new_m = mx.maximum(m, block_max)

        # Guard: an all-masked block (block_max == -inf, e.g. a fully
        # future block under a causal mask before any valid column has
        # appeared) must not turn -inf - -inf into nan. Where new_m is
        # -inf, correction/p are defined as 0 instead of nan.
        finite_new_m = mx.where(mx.isinf(new_m), mx.zeros_like(new_m), new_m)

        correction = mx.where(
            mx.isinf(new_m), mx.zeros_like(m), mx.exp(m - finite_new_m)
        )
        p = mx.where(
            mx.isinf(block_scores),
            mx.zeros_like(block_scores),
            mx.exp(block_scores - finite_new_m),
        )

        l = l * correction + mx.sum(p, axis=-1, keepdims=True)
        block_out = mx.quantized_matmul(
            p.astype(queries.dtype),
            *values_blk,
            transpose=False,
            group_size=group_size,
            bits=bits,
        )
        acc = acc * correction + block_out.astype(mx.float32)
        m = new_m

        if force_eval_per_block:
            # Diagnostic-only: force MLX to actually materialize-and-free
            # each block's intermediates before starting the next one,
            # rather than letting the lazy graph accumulate across all
            # kv_block_size chunks of the context dimension. See
            # blockwise_worker.py's --force-eval-per-block flag and the
            # writeup on why the naive (fully lazy) version measured worse
            # than the unfused baseline, not better.
            mx.eval(acc, m, l)

    # l can be exactly 0 only if every column of every block was masked for
    # some query row (shouldn't happen for a well-formed causal mask, since
    # every query attends to at least itself, but guard anyway).
    safe_l = mx.where(l == 0, mx.ones_like(l), l)
    out = acc / safe_l
    out = out.astype(queries.dtype)

    if n_repeats > 1:
        out = mx.reshape(out, (B, n_q_heads, L, D))

    return out


# ---------------------------------------------------------------------------
# Correctness check
# ---------------------------------------------------------------------------


def _make_quantized_kv(key, B, n_kv_heads, ctx_len, head_dim, group_size, bits):
    k1, k2 = mx.random.split(key)
    keys = mx.random.normal((B, n_kv_heads, ctx_len, head_dim), key=k1)
    values = mx.random.normal((B, n_kv_heads, ctx_len, head_dim), key=k2)
    q_keys = mx.quantize(keys, group_size=group_size, bits=bits)
    q_values = mx.quantize(values, group_size=group_size, bits=bits)
    return q_keys, q_values


def run_correctness_check(
    B=1,
    n_q_heads=8,
    n_kv_heads=8,
    context=64,
    L=32,
    head_dim=64,
    group_size=64,
    bits=8,
    kv_block_size=16,
    seed=0,
    mask_kind="causal",
):
    """
    Compares quantized_scaled_dot_product_attention_blockwise's output
    against the EXISTING (reference) mlx_lm_base.quantized_scaled_dot_product_attention
    on identical randomly generated quantized K/V and query inputs, for a
    given mask_kind in {
        "causal", "bool_array", "all_false_bool", "additive_array", "none"
    }.

    Returns (max_abs_diff, max_rel_diff, passed: bool).
    """
    mx.random.seed(seed)
    key = mx.random.key(seed)
    kq, kk = mx.random.split(key)

    queries_ref = mx.random.normal((B, n_q_heads, L, head_dim), key=kq)
    q_keys, q_values = _make_quantized_kv(
        kk, B, n_kv_heads, context, head_dim, group_size, bits
    )
    scale = 1.0 / math.sqrt(head_dim)

    if mask_kind == "causal":
        mask = "causal"
    elif mask_kind == "none":
        mask = None
    elif mask_kind == "bool_array":
        q_indices = mx.arange(context - L, context)
        k_indices = mx.arange(context)
        mask = (q_indices[:, None] >= k_indices[None]).astype(mx.bool_)
    elif mask_kind == "all_false_bool":
        mask = mx.zeros((L, context), dtype=mx.bool_)
    elif mask_kind == "additive_array":
        q_indices = mx.arange(context - L, context)
        k_indices = mx.arange(context)
        causal = q_indices[:, None] >= k_indices[None]
        mask = mx.where(causal, mx.zeros((L, context)), mx.full((L, context), -1e9))
    else:
        raise ValueError(mask_kind)

    out_ref = mlx_lm_base.quantized_scaled_dot_product_attention(
        queries_ref * 1.0,
        q_keys,
        q_values,
        scale=scale,
        mask=mask,
        group_size=group_size,
        bits=bits,
    )
    out_blockwise = quantized_scaled_dot_product_attention_blockwise(
        queries_ref * 1.0,
        q_keys,
        q_values,
        scale=scale,
        mask=mask,
        group_size=group_size,
        bits=bits,
        kv_block_size=kv_block_size,
    )
    mx.eval(out_ref, out_blockwise)

    diff = mx.abs(out_ref.astype(mx.float32) - out_blockwise.astype(mx.float32))
    max_abs = float(mx.max(diff).item())
    denom = mx.maximum(mx.abs(out_ref.astype(mx.float32)), 1e-6)
    max_rel = float(mx.max(diff / denom).item())

    passed = max_abs < 1e-4 or max_rel < 1e-3
    return max_abs, max_rel, passed


def main():
    print("=== correctness check: blockwise vs reference quantized attention ===")
    print(
        f"{'mask_kind':<16} {'n_repeats':>10} {'max_abs':>12} {'max_rel':>12} {'pass':>6}"
    )
    print("-" * 60)
    all_passed = True
    for mask_kind in ["causal", "none", "bool_array", "additive_array"]:
        for n_q_heads, n_kv_heads in [(8, 8), (24, 8)]:  # (no-repeat, GQA n_repeats=3)
            max_abs, max_rel, passed = run_correctness_check(
                context=64,
                L=32,
                n_q_heads=n_q_heads,
                n_kv_heads=n_kv_heads,
                kv_block_size=16,
                mask_kind=mask_kind,
            )
            n_repeats = n_q_heads // n_kv_heads
            print(
                f"{mask_kind:<16} {n_repeats:>10} {max_abs:>12.6f} {max_rel:>12.6f} "
                f"{'OK' if passed else 'FAIL':>6}"
            )
            all_passed = all_passed and passed

    print()
    print("ALL PASSED" if all_passed else "SOME FAILED")
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())

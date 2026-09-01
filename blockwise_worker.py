#!/usr/bin/env python3
"""
blockwise_worker.py — measures peak memory for ONE prefill run at a fixed
context, quantized KV cache, with `mlx_lm.models.base.quantized_scaled_dot_product_attention`
either left as-is (baseline) or monkeypatched in-process to the blockwise
(flash-attention-style, online-softmax) prototype in
blockwise_quant_attn_prototype.py.

Same fresh-subprocess-per-cell, mx.reset_peak_memory()/mx.get_peak_memory()
bracketing methodology as worker.py -- this is intentionally a separate
script rather than a worker.py flag, since the monkeypatch is a proof-of-
concept technique specific to this experiment and should not risk
contaminating the Phase A/B harness.

Does NOT modify anything in the installed mlx_lm package -- the
patch is applied to the imported module object in this process's memory
only, and is never written back to any file.

Usage:
    python3 blockwise_worker.py \\
        --context 8192 --out raw/blockwise_baseline_ctx8192.json
    python3 blockwise_worker.py \\
        --context 8192 --blockwise --kv-block-size 512 \\
        --out raw/blockwise_patched_ctx8192_block512.json
"""

import argparse
import sys
import time
import traceback
from pathlib import Path

from harness_utils import positive_int, write_json_atomic

MODEL_ID = "mlx-community/Llama-3.2-3B-Instruct-4bit"
FILLER_TEXT = "The quick brown fox jumps over the lazy dog. "
PREFILL_STEP_SIZE = 2048
KV_GROUP_SIZE = 64
KV_BITS = 8


def build_prompt_tokens(tokenizer, target_length: int):
    text = FILLER_TEXT
    ids = tokenizer.encode(text, add_special_tokens=True)
    while len(ids) < target_length:
        text += FILLER_TEXT
        ids = tokenizer.encode(text, add_special_tokens=True)
    ids = ids[:target_length]
    assert len(ids) == target_length
    return ids


def run_prefill(model, prompt_ids, prompt_cache, prefill_step_size=PREFILL_STEP_SIZE):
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

    logits = model(prompt[None], cache=prompt_cache)
    logits = logits[:, -1, :]
    next_token = mx.argmax(logits, axis=-1)
    mx.eval(next_token, [c.state for c in prompt_cache])
    mx.synchronize()
    return next_token


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--context", required=True, type=positive_int)
    parser.add_argument("--out", required=True, type=str)
    parser.add_argument(
        "--blockwise",
        action="store_true",
        help="Monkeypatch mlx_lm.models.base.quantized_scaled_dot_product_attention "
        "to the blockwise prototype for this run. Omit for the unpatched baseline.",
    )
    parser.add_argument("--kv-block-size", type=positive_int, default=512)
    parser.add_argument(
        "--force-eval-per-block",
        action="store_true",
        help="Diagnostic: force mx.eval() after each kv-block instead of "
        "letting MLX's lazy graph accumulate across the whole context.",
    )
    parser.add_argument("--model", default=MODEL_ID)
    args = parser.parse_args()

    try:
        import mlx.core as mx
        import mlx_lm
        from mlx_lm import load as mlx_load
        from mlx_lm.models import base as mlx_lm_base
        from mlx_lm.models.cache import make_prompt_cache

        patched = False
        if args.blockwise:
            from blockwise_quant_attn_prototype import (
                quantized_scaled_dot_product_attention_blockwise,
            )

            def _patched(queries, q_keys, q_values, scale, mask, group_size=64, bits=8):
                return quantized_scaled_dot_product_attention_blockwise(
                    queries,
                    q_keys,
                    q_values,
                    scale=scale,
                    mask=mask,
                    group_size=group_size,
                    bits=bits,
                    kv_block_size=args.kv_block_size,
                    force_eval_per_block=args.force_eval_per_block,
                )

            # scaled_dot_product_attention (the dispatcher) calls
            # `quantized_scaled_dot_product_attention(...)` as an unqualified
            # global lookup inside base.py's own module namespace -- patching
            # this module attribute is enough to redirect that internal call,
            # with no need to touch the mlx-lm source tree.
            mlx_lm_base.quantized_scaled_dot_product_attention = _patched
            patched = True

        t0 = time.time()
        model, tokenizer = mlx_load(args.model)
        load_time = time.time() - t0

        prompt_ids = build_prompt_tokens(tokenizer, args.context)
        base_cache = make_prompt_cache(model)
        prompt_cache = [
            c.to_quantized(group_size=KV_GROUP_SIZE, bits=KV_BITS) for c in base_cache
        ]

        mx.reset_peak_memory()
        t0 = time.time()
        run_prefill(model, prompt_ids, prompt_cache)
        elapsed = time.time() - t0
        peak_bytes = mx.get_peak_memory()

        result = {
            "context": args.context,
            "phase": "prefill",
            "blockwise": patched,
            "kv_block_size": args.kv_block_size if patched else None,
            "force_eval_per_block": (
                bool(args.force_eval_per_block) if patched else None
            ),
            "peak_bytes": peak_bytes,
            "peak_gb": peak_bytes / 1e9,
            "elapsed_seconds": elapsed,
            "model_load_seconds": load_time,
            "model": args.model,
            "kv_group_size": KV_GROUP_SIZE,
            "kv_bits": KV_BITS,
            "prefill_step_size": PREFILL_STEP_SIZE,
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            "mlx_version": mx.__version__,
            "mlx_lm_version": getattr(mlx_lm, "__version__", None),
            "issue": "ml-explore/mlx-lm#1587",
            "prompt_token_count": len(prompt_ids),
        }

        out_path = Path(args.out)
        write_json_atomic(out_path, result)

        print(
            f"[blockwise_worker] OK context={args.context} blockwise={patched} "
            f"kv_block_size={result['kv_block_size']} peak_gb={result['peak_gb']:.4f} "
            f"elapsed={elapsed:.2f}s -> {out_path}",
            file=sys.stderr,
        )
        sys.exit(0)
    except Exception as e:
        print(f"[blockwise_worker] FAILED: {type(e).__name__}: {e}", file=sys.stderr)
        traceback.print_exc(file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()

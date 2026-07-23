#!/usr/bin/env python3
"""
chunksize_sweep.py — falsifiable test of the "unfused quantized-attention
materializes the whole (L_chunk x context) scores matrix" theory for
mlx-lm issue #1587.

Theory (arithmetic, not yet measured before this script runs): in
mlx_lm/models/base.py's quantized_scaled_dot_product_attention, the
`scores = mx.quantized_matmul(queries, *q_keys, transpose=True, ...)` call
materializes a live (B, n_kv_heads, n_repeats, L_chunk, context) buffer with
no tiling, where L_chunk is the prefill chunk size (`prefill_step_size`,
2048 by default) and `context` is the running cache length at the time of
that chunk (i.e. up to the full prompt length for the last/largest chunk).
The fp16 path (mx.fast.scaled_dot_product_attention) is a fused Metal
kernel that does not materialize this the same way.

If the theory is right, peak memory during quantized prefill at a FIXED
context should scale roughly linearly with prefill_step_size (smaller
L_chunk -> smaller transient scores buffer -> lower peak). fp16 prefill at
the same context should NOT show this scaling (or much less of it), since
its attention kernel isn't materializing an unfused L_chunk x context
buffer the same way.

This is deliberately a separate, additive experiment: it does NOT touch or
overwrite Phase A (results_phaseA.json) or Phase B (results_phaseB.json)
data. It reuses worker.py's new --prefill-step-size override (added
alongside this script) and the exact same fresh-subprocess-per-cell
methodology as driver.py.

Usage:
    python3 chunksize_sweep.py
    python3 chunksize_sweep.py --dry-run
"""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
RAW_DIR = HERE / "raw"
OUT = HERE / "results_chunksize_sweep.json"

VENV_PYTHON = os.environ.get("MLX_KVCACHE_PYTHON", sys.executable)
WORKER = HERE / "worker.py"

MODEL = "mlx-community/Llama-3.2-3B-Instruct-4bit"
CONTEXT = 8192  # fixed -- the context Phase A/B showed the stable inversion at
CHUNK_SIZES = [512, 1024, 2048]
CACHE_TYPES = ["quantized", "fp16"]  # fp16 included as a control


def cell_path(cache_type: str, context: int, chunk: int) -> Path:
    return RAW_DIR / f"chunksweep_{cache_type}_ctx{context}_chunk{chunk}_prefill.json"


def is_valid_result(path: Path) -> bool:
    if not path.exists():
        return False
    try:
        with open(path) as f:
            data = json.load(f)
    except (json.JSONDecodeError, OSError):
        return False
    return isinstance(data, dict) and "peak_gb" in data and data["peak_gb"] is not None


def run_cell(cache_type: str, context: int, chunk: int) -> bool:
    out_path = cell_path(cache_type, context, chunk)
    RAW_DIR.mkdir(parents=True, exist_ok=True)

    cmd = [
        VENV_PYTHON, str(WORKER),
        "--cache-type", cache_type,
        "--context", str(context),
        "--phase", "prefill",
        "--prefill-step-size", str(chunk),
        "--out", str(out_path),
        "--model", MODEL,
    ]

    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    elapsed = time.time() - t0

    label = f"cache={cache_type:<9} ctx={context:<5} chunk={chunk:<5}"

    if proc.returncode != 0:
        print(f"[chunksweep] FAIL  {label} ({elapsed:.1f}s) -- exit {proc.returncode}", flush=True)
        if proc.stderr:
            for line in proc.stderr.strip().splitlines():
                print(f"             stderr: {line}", flush=True)
        return False

    if not is_valid_result(out_path):
        print(f"[chunksweep] FAIL  {label} ({elapsed:.1f}s) -- no valid output JSON", flush=True)
        return False

    with open(out_path) as f:
        data = json.load(f)
    print(
        f"[chunksweep] PASS  {label} peak_gb={data['peak_gb']:.4f} ({elapsed:.1f}s)",
        flush=True,
    )
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    cells = [(ct, CONTEXT, chunk) for ct in CACHE_TYPES for chunk in CHUNK_SIZES]

    print(f"[chunksweep] {len(cells)} cell(s), context={CONTEXT}", flush=True)

    n_failed = 0
    for cache_type, context, chunk in cells:
        out_path = cell_path(cache_type, context, chunk)
        if is_valid_result(out_path):
            print(f"[chunksweep] SKIP  cache={cache_type:<9} ctx={context:<5} chunk={chunk:<5} (cached)", flush=True)
            continue
        if args.dry_run:
            print(f"[chunksweep] WOULD-RUN cache={cache_type:<9} ctx={context:<5} chunk={chunk:<5}", flush=True)
            continue
        ok = run_cell(cache_type, context, chunk)
        if not ok:
            n_failed += 1

    if args.dry_run:
        return

    combined = []
    for cache_type, context, chunk in cells:
        path = cell_path(cache_type, context, chunk)
        if is_valid_result(path):
            with open(path) as f:
                combined.append(json.load(f))
    with open(OUT, "w") as f:
        json.dump(combined, f, indent=2)
        f.write("\n")

    print(f"\n[chunksweep] merged {len(combined)}/{len(cells)} -> {OUT}", flush=True)

    print("\n=== chunk-size scaling (context=8192, prefill) ===")
    header = f"{'cache_type':<10}  {'chunk':>6}  {'peak_gb':>9}  {'ratio_vs_2048':>14}"
    print(header)
    print("-" * len(header))
    by_key = {(r["cache_type"], r["prefill_step_size"]): r["peak_gb"] for r in combined}
    for ct in CACHE_TYPES:
        base = by_key.get((ct, 2048))
        for chunk in CHUNK_SIZES:
            v = by_key.get((ct, chunk))
            if v is None:
                print(f"{ct:<10}  {chunk:>6}  {'n/a':>9}  {'n/a':>14}")
                continue
            ratio = f"{v / base:.3f}" if base else "n/a"
            print(f"{ct:<10}  {chunk:>6}  {v:>9.4f}  {ratio:>14}")

    if n_failed:
        sys.exit(1)


if __name__ == "__main__":
    main()

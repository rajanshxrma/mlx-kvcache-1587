#!/usr/bin/env python3
"""
driver.py — orchestrates the full 24-cell memory-benchmark sweep for
mlx-lm GitHub issue #1587 ("QuantizedKVCache shows higher peak memory than
fp16 KVCache") by launching worker.py as a genuinely separate `python3`
subprocess for every (cache_type x context x phase) combination.

Usage:
    python3 driver.py
    python3 driver.py --dry-run
    python3 driver.py --context 255 256 --phase prefill
    python3 driver.py --model another/model --run-dir runs/another-model

Checkpoint-resumable: before running a cell, the driver checks whether its
output JSON exists, is internally consistent, and matches the requested
scientific cell identity. Matching cells are skipped. Conflicting receipts
are never silently reused or overwritten; use --run-dir to isolate another
model/environment. Killing and rerunning the driver picks up exactly where
it left off -- no flags needed.

Cells run strictly sequentially (never in parallel): this is a memory
benchmark, and concurrent subprocesses would contaminate each other's
peak-memory measurements via shared system/GPU memory pressure.

PHASE B (additive -- does not change Phase A's cells, files, or output):
    python3 driver.py --phase-b

Runs the paired presize/non-presize comparison Philip asked for on the live
#1587 thread, to confirm or refute his M5 finding that presizing
QuantizedKVCache (forcing its first allocation to already cover the whole
prompt+decode window, so update_and_fetch never takes the expand path)
only closes ~3.8% of the prefill inversion there. Covers the 3 contexts
that showed the stable inversion (8191/8192/8193), quantized cache in both
--presize and non-presize form for both phases (decode's presized variant
is included too since it's cheap, even though Philip's table doesn't
require it), plus the fp16 baseline cells at those same contexts (so the
Phase B table is self-contained even if Phase A's 8k cells haven't been
run yet). Writes raw/*_presized.json cell files (distinct from Phase A's
filenames) and a separate results_phaseB.json + a Philip-style table;
Phase A's raw/*.json and results_phaseA.json are never touched by --phase-b.
"""

import argparse
import os
import subprocess
import sys
import time
from pathlib import Path

from harness_utils import (
    load_valid_receipt,
    positive_int,
    receipt_validation_error,
    write_json_atomic,
)

HERE = Path(__file__).resolve().parent

VENV_PYTHON = os.environ.get("MLX_KVCACHE_PYTHON", sys.executable)
WORKER = HERE / "worker.py"

DEFAULT_MODEL = "mlx-community/Llama-3.2-3B-Instruct-4bit"
PREFILL_STEP_SIZE = 2048
DECODE_STEPS = 30
KV_GROUP_SIZE = 64
KV_BITS = 8
CACHE_TYPES = ["fp16", "quantized"]
CONTEXTS = [255, 256, 257, 8191, 8192, 8193]
PHASES = ["prefill", "decode"]

# Phase B: the contexts that showed the stable inversion on the live thread.
PHASE_B_CONTEXTS = [8191, 8192, 8193]


def cell_path(
    raw_dir: Path,
    cache_type: str,
    context: int,
    phase: str,
    presize: bool = False,
) -> Path:
    suffix = "_presized" if presize else ""
    return raw_dir / f"{cache_type}_ctx{context}_{phase}{suffix}.json"


def expected_cell(
    cache_type: str,
    context: int,
    phase: str,
    presize: bool,
    model: str,
) -> dict:
    return {
        "cache_type": cache_type,
        "context": context,
        "phase": phase,
        "model": model,
        "prefill_step_size": PREFILL_STEP_SIZE,
        "prompt_token_count": context,
        "presize": bool(presize and cache_type == "quantized"),
        "kv_group_size": KV_GROUP_SIZE if cache_type == "quantized" else None,
        "kv_bits": KV_BITS if cache_type == "quantized" else None,
        "decode_steps": DECODE_STEPS if phase == "decode" else None,
        "issue": "ml-explore/mlx-lm#1587",
    }


def run_cell(
    raw_dir: Path,
    cache_type: str,
    context: int,
    phase: str,
    model: str,
    presize: bool = False,
) -> bool:
    out_path = cell_path(raw_dir, cache_type, context, phase, presize=presize)
    raw_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        VENV_PYTHON,
        str(WORKER),
        "--cache-type",
        cache_type,
        "--context",
        str(context),
        "--phase",
        phase,
        "--out",
        str(out_path),
        "--model",
        model,
    ]
    if presize:
        cmd.append("--presize")

    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True)
    elapsed = time.time() - t0

    label = f"cache={cache_type:<9} ctx={context:<5} phase={phase:<7} presize={str(presize):<5}"

    if proc.returncode != 0:
        print(
            f"[driver] FAIL  {label} ({elapsed:.1f}s) -- worker exited {proc.returncode}",
            flush=True,
        )
        if proc.stderr:
            for line in proc.stderr.strip().splitlines():
                print(f"           stderr: {line}", flush=True)
        return False

    expected = expected_cell(cache_type, context, phase, presize, model)
    validation_error = receipt_validation_error(out_path, expected)
    if validation_error is not None:
        print(
            f"[driver] FAIL  {label} ({elapsed:.1f}s) -- worker receipt invalid: "
            f"{validation_error} ({out_path})",
            flush=True,
        )
        return False

    data = load_valid_receipt(out_path, expected)
    resize_note = (
        f"  resize_events={data['resize_events']}"
        if data.get("resize_events") is not None
        else ""
    )
    print(
        f"[driver] PASS  {label} peak_gb={data['peak_gb']:.4f}{resize_note}  "
        f"({elapsed:.1f}s)",
        flush=True,
    )
    return True


def merge_results(raw_dir: Path, combined_out: Path, model: str):
    combined = []
    for cache_type in CACHE_TYPES:
        for context in CONTEXTS:
            for phase in PHASES:
                path = cell_path(raw_dir, cache_type, context, phase)
                expected = expected_cell(cache_type, context, phase, False, model)
                data = load_valid_receipt(path, expected)
                if data is not None:
                    combined.append(data)
    write_json_atomic(combined_out, combined)
    return combined


def print_table(combined):
    by_key = {(r["cache_type"], r["context"], r["phase"]): r for r in combined}

    def gb(cache_type, context, phase):
        r = by_key.get((cache_type, context, phase))
        return r["peak_gb"] if r else None

    def fmt(v):
        return f"{v:.3f}" if v is not None else "  n/a"

    for phase in PHASES:
        print(f"\n=== {phase.upper()} ===")
        header = (
            f"{'context':>8}  {'fp16 GB':>9}  {'q8 GB':>9}  {'delta (q8-fp16)':>16}"
        )
        print(header)
        print("-" * len(header))
        for context in CONTEXTS:
            fp16_gb = gb("fp16", context, phase)
            q8_gb = gb("quantized", context, phase)
            if fp16_gb is not None and q8_gb is not None:
                delta = q8_gb - fp16_gb
                delta_str = f"{delta:+.3f}"
            else:
                delta_str = "  n/a"
            print(f"{context:>8}  {fmt(fp16_gb):>9}  {fmt(q8_gb):>9}  {delta_str:>16}")


def phase_b_cells():
    """
    The Phase B cell list: quantized cache, at the 3 contexts that showed
    the stable inversion, in both --presize and non-presize form, for both
    phases (Philip's table doesn't require a presized decode row, but it's
    cheap to add, so it's included) -- plus the fp16 baseline cells at
    those same contexts (never presized, since --presize is a no-op for
    fp16) so the fp16 column of the comparison table is always populated
    even if Phase A hasn't been run at these contexts yet.

    Returns a list of (cache_type, context, phase, presize) 4-tuples.
    """
    cells = []
    for context in PHASE_B_CONTEXTS:
        for phase in PHASES:
            cells.append(("fp16", context, phase, False))
            cells.append(("quantized", context, phase, False))
            cells.append(("quantized", context, phase, True))
    return cells


def merge_phase_b_results(raw_dir: Path, phase_b_out: Path, model: str):
    combined = []
    for cache_type, context, phase, presize in phase_b_cells():
        path = cell_path(raw_dir, cache_type, context, phase, presize=presize)
        expected = expected_cell(cache_type, context, phase, presize, model)
        data = load_valid_receipt(path, expected)
        if data is not None:
            combined.append(data)
    write_json_atomic(phase_b_out, combined)
    return combined


def print_phase_b_table(combined):
    """
    Print a table shaped like Philip's:
        | cell | fp16 | q8 | inversion | resize_events |
    with rows: prefill-unpatched, prefill-presized, decode-unpatched,
    decode-presized (for each of the 3 Phase B contexts).
    """
    by_key = {
        (r["cache_type"], r["context"], r["phase"], r["presize"]): r for r in combined
    }

    def row(cache_type, context, phase, presize):
        return by_key.get((cache_type, context, phase, presize))

    def fmt_gb(v):
        return f"{v:.3f}" if v is not None else "  n/a"

    def fmt_delta(v):
        return f"{v:+.3f}" if v is not None else "  n/a"

    def fmt_events(v):
        return str(v) if v is not None else "n/a"

    for context in PHASE_B_CONTEXTS:
        print(f"\n=== context={context} ===")
        header = (
            f"{'cell':<20}  {'fp16 GB':>9}  {'q8 GB':>9}  "
            f"{'inversion':>10}  {'resize_events':>13}"
        )
        print(header)
        print("-" * len(header))

        row_specs = [
            ("prefill-unpatched", "prefill", False),
            ("prefill-presized", "prefill", True),
            ("decode-unpatched", "decode", False),
            ("decode-presized", "decode", True),
        ]
        for label, phase, presize in row_specs:
            fp16_r = row("fp16", context, phase, False)
            q8_r = row("quantized", context, phase, presize)
            fp16_gb = fp16_r["peak_gb"] if fp16_r else None
            q8_gb = q8_r["peak_gb"] if q8_r else None
            inversion = (
                (q8_gb - fp16_gb)
                if (fp16_gb is not None and q8_gb is not None)
                else None
            )
            resize_events = q8_r["resize_events"] if q8_r else None
            print(
                f"{label:<20}  {fmt_gb(fp16_gb):>9}  {fmt_gb(q8_gb):>9}  "
                f"{fmt_delta(inversion):>10}  {fmt_events(resize_events):>13}"
            )

    # Cross-context summary of how much of the inversion presizing closes,
    # to directly answer Philip's ask ("closed ~3.8% on his M5").
    print("\n=== presize discriminator summary (prefill) ===")
    header = (
        f"{'context':>8}  {'unpatched inv':>14}  {'presized inv':>13}  "
        f"{'% inversion closed':>19}"
    )
    print(header)
    print("-" * len(header))
    for context in PHASE_B_CONTEXTS:
        fp16_r = row("fp16", context, "prefill", False)
        unpatched_r = row("quantized", context, "prefill", False)
        presized_r = row("quantized", context, "prefill", True)
        if not (fp16_r and unpatched_r and presized_r):
            print(f"{context:>8}  {'n/a':>14}  {'n/a':>13}  {'n/a':>19}")
            continue
        fp16_gb = fp16_r["peak_gb"]
        inv_unpatched = unpatched_r["peak_gb"] - fp16_gb
        inv_presized = presized_r["peak_gb"] - fp16_gb
        if inv_unpatched == 0:
            pct_closed_str = "n/a (no inversion)"
        else:
            pct_closed = (1 - inv_presized / inv_unpatched) * 100
            pct_closed_str = f"{pct_closed:+.1f}%"
        print(
            f"{context:>8}  {inv_unpatched:>+14.3f}  {inv_presized:>+13.3f}  "
            f"{pct_closed_str:>19}"
        )


def main():
    parser = argparse.ArgumentParser(
        description="Run the full 24-cell mlx-lm #1587 KV-cache memory sweep."
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help="Model id/path passed through to worker.py.",
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=HERE,
        help=(
            "Directory containing this run's raw/ receipts and merged result files. "
            "Use a separate run directory when benchmarking another model or "
            "environment. Default: the repository root."
        ),
    )
    parser.add_argument(
        "--cache-type",
        nargs="+",
        default=CACHE_TYPES,
        choices=CACHE_TYPES,
        help="Restrict the sweep to a subset of cache types. Ignored with --phase-b.",
    )
    parser.add_argument(
        "--context",
        nargs="+",
        type=positive_int,
        default=CONTEXTS,
        help="Restrict the sweep to a subset of context lengths. Ignored with --phase-b.",
    )
    parser.add_argument(
        "--phase",
        nargs="+",
        default=PHASES,
        choices=PHASES,
        help="Restrict the sweep to a subset of phases. Ignored with --phase-b.",
    )
    parser.add_argument(
        "--phase-b",
        action="store_true",
        help=(
            "Run the Phase B presize/non-presize comparison sweep instead of the "
            "Phase A cross-product (additive: writes raw/*_presized.json and "
            "results_phaseB.json, never touches Phase A's outputs). See module "
            "docstring."
        ),
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the cells that would run (and which are already cached) without running any.",
    )
    args = parser.parse_args()

    run_dir = args.run_dir.expanduser().resolve()
    raw_dir = run_dir / "raw"
    combined_out = run_dir / "results_phaseA.json"
    phase_b_out = run_dir / "results_phaseB.json"

    if args.phase_b:
        cells = phase_b_cells()
    else:
        cells = [
            (ct, ctx, ph, False)
            for ct in args.cache_type
            for ctx in args.context
            for ph in args.phase
        ]

    sweep_name = "Phase B (presize discriminator)" if args.phase_b else "Phase A"
    print(
        f"[driver] {sweep_name}: {len(cells)} cell(s) in sweep, output dir: {raw_dir}",
        flush=True,
    )

    n_skipped = 0
    n_run = 0
    n_failed = 0
    for cache_type, context, phase, presize in cells:
        out_path = cell_path(raw_dir, cache_type, context, phase, presize=presize)
        expected = expected_cell(cache_type, context, phase, presize, args.model)
        validation_error = receipt_validation_error(out_path, expected)
        if validation_error is None:
            print(
                f"[driver] SKIP  cache={cache_type:<9} ctx={context:<5} phase={phase:<7} "
                f"presize={str(presize):<5} (already have {out_path.name})",
                flush=True,
            )
            n_skipped += 1
            continue

        if out_path.exists():
            print(
                f"[driver] FAIL  cache={cache_type:<9} ctx={context:<5} phase={phase:<7} "
                f"presize={str(presize):<5} -- refusing to overwrite mismatched "
                f"receipt {out_path}: {validation_error}",
                flush=True,
            )
            n_failed += 1
            continue

        if args.dry_run:
            print(
                f"[driver] WOULD-RUN  cache={cache_type:<9} ctx={context:<5} "
                f"phase={phase:<7} presize={str(presize):<5}",
                flush=True,
            )
            continue

        ok = run_cell(
            raw_dir,
            cache_type,
            context,
            phase,
            args.model,
            presize=presize,
        )
        n_run += 1
        if not ok:
            n_failed += 1

    if args.dry_run:
        print(f"\n[driver] dry-run complete. {n_skipped} already cached.", flush=True)
        return

    print(
        f"\n[driver] sweep complete: {n_run} run, {n_skipped} skipped (cached), "
        f"{n_failed} failed.",
        flush=True,
    )

    if n_failed:
        print(
            "[driver] refusing to rewrite merged results while any cell failed "
            "or conflicted; valid raw receipts were left intact.",
            flush=True,
        )
        sys.exit(1)

    if args.phase_b:
        combined = merge_phase_b_results(raw_dir, phase_b_out, args.model)
        print(
            f"[driver] merged {len(combined)}/{len(cells)} Phase B cell result(s) "
            f"-> {phase_b_out}",
            flush=True,
        )
        print_phase_b_table(combined)
    else:
        combined = merge_results(raw_dir, combined_out, args.model)
        total_possible = len(CACHE_TYPES) * len(CONTEXTS) * len(PHASES)
        print(
            f"[driver] merged {len(combined)}/{total_possible} total cell result(s) "
            f"(full sweep) -> {combined_out}",
            flush=True,
        )
        print_table(combined)


if __name__ == "__main__":
    main()

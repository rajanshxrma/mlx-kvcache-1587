import argparse
import json
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

import driver
from blockwise_quant_attn_prototype import run_correctness_check
from driver import DEFAULT_MODEL, expected_cell
from harness_utils import (
    load_valid_receipt,
    positive_int,
    receipt_validation_error,
    write_json_atomic,
)


class ReceiptValidationTests(unittest.TestCase):
    def make_receipt(self, **overrides):
        receipt = {
            "cache_type": "quantized",
            "context": 8192,
            "phase": "prefill",
            "peak_bytes": 4_000_000_000,
            "peak_gb": 4.0,
            "model": DEFAULT_MODEL,
            "prefill_step_size": 2048,
            "prompt_token_count": 8192,
            "presize": False,
            "kv_group_size": 64,
            "kv_bits": 8,
            "decode_steps": None,
            "issue": "ml-explore/mlx-lm#1587",
            "mlx_version": "0.32.0",
            "mlx_lm_version": "0.31.3",
            "timestamp": "2026-07-23T00:00:00+0000",
        }
        receipt.update(overrides)
        return receipt

    def test_matching_receipt_loads(self):
        expected = expected_cell("quantized", 8192, "prefill", False, DEFAULT_MODEL)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cell.json"
            write_json_atomic(path, self.make_receipt())
            self.assertIsNone(receipt_validation_error(path, expected))
            self.assertEqual(load_valid_receipt(path, expected)["peak_gb"], 4.0)
            self.assertEqual(stat.S_IMODE(path.stat().st_mode), 0o644)

    def test_wrong_model_is_rejected(self):
        expected = expected_cell("quantized", 8192, "prefill", False, "other/model")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cell.json"
            write_json_atomic(path, self.make_receipt())
            error = receipt_validation_error(path, expected)
            self.assertIn("'model'", error)
            self.assertIn("other/model", error)

    def test_wrong_quantization_configuration_is_rejected(self):
        expected = expected_cell("quantized", 8192, "prefill", False, DEFAULT_MODEL)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cell.json"
            write_json_atomic(path, self.make_receipt(kv_bits=4))
            self.assertIn("'kv_bits'", receipt_validation_error(path, expected))

    def test_peak_fields_must_agree(self):
        expected = expected_cell("quantized", 8192, "prefill", False, DEFAULT_MODEL)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cell.json"
            write_json_atomic(path, self.make_receipt(peak_gb=3.0))
            self.assertIn("does not match", receipt_validation_error(path, expected))

    def test_legacy_missing_false_presize_is_accepted(self):
        expected = expected_cell("fp16", 255, "prefill", False, DEFAULT_MODEL)
        receipt = self.make_receipt(
            cache_type="fp16",
            context=255,
            prompt_token_count=255,
            kv_group_size=None,
            kv_bits=None,
        )
        del receipt["presize"]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "cell.json"
            write_json_atomic(path, receipt)
            self.assertIsNone(receipt_validation_error(path, expected))

    def test_positive_int_rejects_nonpositive_values(self):
        self.assertEqual(positive_int("17"), 17)
        for value in ("0", "-1", "x"):
            with self.subTest(value=value):
                with self.assertRaises(argparse.ArgumentTypeError):
                    positive_int(value)

    def test_driver_refuses_conflict_without_rewriting_merged_results(self):
        with tempfile.TemporaryDirectory() as directory:
            run_dir = Path(directory)
            raw_dir = run_dir / "raw"
            receipt_path = raw_dir / "quantized_ctx8192_prefill.json"
            write_json_atomic(receipt_path, self.make_receipt())
            combined_path = run_dir / "results_phaseA.json"
            write_json_atomic(combined_path, {"sentinel": True})

            proc = subprocess.run(
                [
                    sys.executable,
                    driver.__file__,
                    "--model",
                    "other/model",
                    "--run-dir",
                    str(run_dir),
                    "--cache-type",
                    "quantized",
                    "--context",
                    "8192",
                    "--phase",
                    "prefill",
                ],
                capture_output=True,
                text=True,
            )

            self.assertEqual(proc.returncode, 1, proc.stdout + proc.stderr)
            self.assertIn("refusing to overwrite mismatched receipt", proc.stdout)
            with combined_path.open() as f:
                self.assertEqual(json.load(f), {"sentinel": True})


class BlockwiseCorrectnessTests(unittest.TestCase):
    def test_reference_parity_across_tail_blocks_bits_and_masks(self):
        cases = (
            (4, "causal"),
            (4, "none"),
            (4, "all_false_bool"),
            (4, "additive_array"),
            (8, "causal"),
            (8, "none"),
            (8, "all_false_bool"),
            (8, "additive_array"),
        )
        for seed, (bits, mask_kind) in enumerate(cases):
            with self.subTest(bits=bits, mask_kind=mask_kind):
                max_abs, max_rel, passed = run_correctness_check(
                    bits=bits,
                    context=67,
                    L=32,
                    kv_block_size=16,
                    n_q_heads=24,
                    n_kv_heads=8,
                    head_dim=64,
                    mask_kind=mask_kind,
                    seed=seed,
                )
                self.assertTrue(
                    passed,
                    f"max_abs={max_abs}, max_rel={max_rel}",
                )

    def test_nonpositive_block_size_is_rejected(self):
        with self.assertRaisesRegex(ValueError, "must be positive"):
            run_correctness_check(kv_block_size=0)


if __name__ == "__main__":
    unittest.main()

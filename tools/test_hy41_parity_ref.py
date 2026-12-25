"""No network, model or GPU required. Run with unittest discovery in tools/."""
import json
from pathlib import Path
import struct
import tempfile
import unittest

if __package__:
    from . import hy41_parity_ref as ref
else:
    import hy41_parity_ref as ref

try:
    import numpy as np
except ImportError:
    np = None


class InventoryTests(unittest.TestCase):
    def test_shape_ledger(self):
        target = ref.shapes(0)
        extended = ref.shapes(1)
        self.assertEqual((len(target), len(extended)), (1379, 1415))
        self.assertEqual(target["blk.2.attn_k_b.weight"], [192, 512, 64])
        self.assertEqual(target["blk.41.attn_k_b.weight"], [192, 512, 32])
        self.assertNotIn("blk.42.hc_attn_fn.weight", extended)
        self.assertEqual(extended["blk.42.nextn.eh_proj.weight"], [6144, 3072])

    def test_real_size_required_outside_prefix_mode(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "row.gguf"
            data = struct.pack("<4sIQQQ1sIQQIQ", b"GGUF", 3, 1, 0, 1, b"x", 2, 96, 1, 43, 0)
            path.write_bytes(data)
            with self.assertRaisesRegex(ValueError, "truncated payload"):
                ref.header(path)
            _, tensors, start = ref.header(path, True)
            self.assertEqual(tensors["x"]["bytes"], 96)
            path.write_bytes(data.ljust(start + 96, b"\0"))
            self.assertEqual(ref.header(path)[2], start)


@unittest.skipIf(np is None, "NumPy is only required for CPU forward")
class NumericalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ref.np = np

    def test_bias_affects_choice_not_weight(self):
        bias = np.zeros(512, dtype="f")
        bias[511] = 1.0
        ids, coeff = ref.route(np.zeros((1, 512), dtype="f"), bias)
        self.assertEqual(ids[0].tolist(), [511, *range(15)])
        np.testing.assert_allclose(coeff, 3.998 / 16)

    def test_hash_pad_order_and_offsets(self):
        cfg = {"engram.token_map": [5, 7, 11], "engram.pad_token_id": 0,
               "ple.layer_multipliers": [3, 7, 11] * 4, "ple.head_vocab_sizes": [101] * 64,
               "ple.head_offsets": [i * 101 for i in range(64)]}
        ids = ref.engram_ids(cfg, np.array([1, 2]), 1)
        self.assertEqual(ids[0, 0], 16 * 101 + ((7 * 3) ^ (5 * 7)) % 101)
        self.assertEqual(ids[1, 8], 24 * 101 + ((11 * 3) ^ (7 * 7) ^ (5 * 11)) % 101)

    def test_group_selection_causal_tail(self):
        dims = {"indexer.attn_q_b": (2048, 1), "indexer.attn_k": (128, 1),
                "indexer.k_norm": (128,), "indexer_compressor_gate": (128, 128),
                "indexer_compressor_ape": (4, 128), "indexer_compressor_value": (128, 128),
                "indexer_compressor_norm": (128,), "indexer.proj": (16, 1)}
        x = np.zeros((2052, 1), dtype="f")
        mask = ref.sparse_mask(lambda k: np.zeros(dims[k], dtype="f"), x, x)
        self.assertEqual(mask[2047:].sum(1).tolist(), [2048, 2045, 2046, 2047, 2048])
        self.assertTrue(mask[2048, 2048])
        self.assertFalse(mask[2048, 2049])
        self.assertFalse(mask[2048, 2047])

    def test_trace_order_and_held_out_counts(self):
        ids = np.arange(10)
        picks = np.tile(np.arange(16), (10, 41, 1))
        picks[4, :, :] += 100
        with tempfile.TemporaryDirectory() as temp:
            out = Path(temp)
            ref.write_trace(out, ids, picks, 5)
            records = [json.loads(row) for row in (out / "router_trace.jsonl").read_text().splitlines()]
            self.assertEqual(len(records), 410)
            self.assertEqual(records[205]["phase"], "decode")
            self.assertEqual(records[-1]["block_id"], 41)
            summary = json.loads((out / "coverage.json").read_text())
            self.assertEqual(summary["prefill"]["layers"]["1"]["held_out_hit_rate"]["32"], 0)
            self.assertEqual(summary["decode"]["layers"]["1"]["held_out_hit_rate"]["32"], 1)
        x = np.array([[1.0, -5.0]], dtype="f")
        self.assertAlmostEqual(ref.compare(x, x + 3)["kl_mean"], 0)


if __name__ == "__main__":
    unittest.main()

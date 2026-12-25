"""No network, model or GPU required. Run with unittest discovery in tools/."""
import json
import importlib.util
from pathlib import Path
import struct
import tempfile
import threading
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


class TracePublicationTests(unittest.TestCase):
    def test_existing_ready_skips_computation(self):
        with tempfile.TemporaryDirectory() as tmp:
            dst = Path(tmp) / "teacher-5120"
            dst.mkdir()
            (dst / "READY").write_text("gpu")
            self.assertFalse(ref.publish_trace(dst, lambda _: self.fail("recomputed")))
            self.assertEqual((dst / "READY").read_text(), "gpu")

    def test_unsealed_output_is_never_visible(self):
        with tempfile.TemporaryDirectory() as tmp:
            dst = Path(tmp) / "teacher-5120"

            def incomplete(stage):
                stage.mkdir()
                (stage / "hidden.f16").write_bytes(b"partial")
                self.assertFalse(dst.exists())

            with self.assertRaisesRegex(ValueError, "unsealed"):
                ref.publish_trace(dst, incomplete)
            self.assertEqual(list(Path(tmp).iterdir()), [])
            dst.mkdir()
            with self.assertRaises(FileExistsError):
                ref.publish_trace(dst, incomplete)

    def test_competing_writers_only_publish_one_complete_trace(self):
        with tempfile.TemporaryDirectory() as tmp:
            dst = Path(tmp) / "teacher-5120"
            barrier = threading.Barrier(2, timeout=10)

            def writer(label):
                def produce(stage):
                    stage.mkdir()
                    (stage / "hidden.f16").write_text(label)
                    self.assertFalse(dst.exists())
                    barrier.wait()
                    (stage / "READY").write_text(label)
                return ref.publish_trace(dst, produce)

            with ref.ThreadPoolExecutor(2) as pool:
                published = list(pool.map(writer, ("cpu", "gpu")))
            self.assertEqual(sum(published), 1)
            winner = ("cpu", "gpu")[published.index(True)]
            self.assertEqual((dst / "READY").read_text(), winner)
            self.assertEqual((dst / "hidden.f16").read_text(), winner)
            self.assertEqual(list(Path(tmp).iterdir()), [dst])

    def test_empty_directory_created_mid_run_is_not_replaced(self):
        with tempfile.TemporaryDirectory() as tmp:
            dst = Path(tmp) / "teacher-5120"

            def produce(stage):
                stage.mkdir()
                (stage / "READY").write_text("cpu")
                dst.mkdir()

            with self.assertRaises(FileExistsError):
                ref.publish_trace(dst, produce)
            self.assertEqual(list(dst.iterdir()), [])


@unittest.skipIf(np is None, "NumPy is only required for CPU forward")
class NumericalTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        ref.np = np

    def test_full_oracle_rejects_short_trace_and_invalid_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "17").mkdir()
            ids = root / "ids"
            ids.write_text(" ".join(map(str, range(17))))
            np.save(root / "tokens.npy", np.arange(17))
            path = root / "17/logits.npy"
            rows = np.zeros((17, 120832), dtype=np.float32)
            np.save(path, rows[:16])
            with self.assertRaisesRegex(ValueError, "one full-vocabulary"):
                ref.check_all_logits(root, ids)
            np.save(path, rows)
            ref.check_all_logits(root, ids)
            rows[-1, -1] = np.nan
            np.save(path, rows)
            with self.assertRaisesRegex(ValueError, "nonfinite"):
                ref.check_all_logits(root, ids)
            np.save(root / "tokens.npy", np.arange(17)[::-1])
            with self.assertRaisesRegex(ValueError, "token mismatch"):
                ref.check_all_logits(root, ids)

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
            with (out / "hidden.f16").open("wb") as f:
                f.truncate(41 * len(ids) * 3072 * 2 - 2)
            with self.assertRaisesRegex(ValueError, "truncated"):
                ref.seal_trace(out, ids, picks, 5)
            self.assertFalse((out / "READY").exists())
            np.ones((41, len(ids), 3072), dtype="<f2").tofile(out / "hidden.f16")
            ref.seal_trace(out, ids, picks, 5)
            self.assertEqual(json.loads((out / "READY").read_text())["records"], 410)
        x = np.array([[1.0, -5.0]], dtype="f")
        self.assertAlmostEqual(ref.compare(x, x + 3)["kl_mean"], 0)

    @unittest.skipUnless(importlib.util.find_spec("threadpoolctl"), "requires optional threadpoolctl")
    def test_parallel_heads_and_causal_tail(self):
        rng = np.random.default_rng(9)
        q = rng.standard_normal((520, 2, 256), dtype="f") / 8
        kv = rng.standard_normal((520, 576), dtype="f") / 8
        kb = rng.standard_normal((2, 512, 192), dtype="f") / 8
        vb = rng.standard_normal((2, 256, 512), dtype="f") / 8
        sink = np.ones((1, 2, 1), dtype="f")
        with ref.ThreadPoolExecutor(2) as pool:
            for mask in (np.tri(520, dtype=bool), None):
                serial = ref.serial_heads(q, kv, kb, vb, sink, mask)
                parallel = ref.parallel_heads(pool, q, kv, kb, vb, sink, mask)
                np.testing.assert_allclose(parallel, serial, atol=1e-6, rtol=2e-5)

    @unittest.skipUnless(importlib.util.find_spec("threadpoolctl"), "requires optional threadpoolctl")
    def test_each_selected_expert_expanded_once(self):
        rng = np.random.default_rng(2)
        x = rng.standard_normal((80, 8), dtype="f")
        router = rng.standard_normal((512, 8), dtype="f")
        calls = []

        def weight(name, expert=None):
            if name == "ffn_gate_inp":
                return router
            if name == "exp_probs_b.bias":
                return np.zeros(512, dtype="f")
            if name == "post_ffw_norm":
                return np.ones(8, dtype="f")
            if expert is not None:
                calls.append((name, int(expert)))
                return np.eye(8, dtype="f") * (1 + int(expert) / 512)
            return np.eye(8, dtype="f")

        inputs = (weight, x, 1, lambda *_: None)
        a = np.empty((80, 1, 16), dtype="<u2")
        b = np.empty_like(a)
        ref_out = ref.ffn(*inputs, a, None)
        calls.clear()
        with ref.ThreadPoolExecutor(3) as pool:
            parallel = ref.ffn(*inputs, b, None, pool)
        np.testing.assert_array_equal(a, b)
        np.testing.assert_allclose(ref_out, parallel, atol=1e-6)
        self.assertEqual(len(calls), 3 * len(np.unique(b)))
        self.assertEqual(len(calls), len(set(calls)))


if __name__ == "__main__":
    unittest.main()

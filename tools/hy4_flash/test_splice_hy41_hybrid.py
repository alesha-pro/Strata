#!/usr/bin/env python3
"""Unit tests for splice_hy41_hybrid.py - synthetic tiny GGUFs, no model files needed."""
import json, os, struct, sys, tempfile, unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import splice_hy41_hybrid as SP


def build_gguf(path, name, tensors):
    """tensors: list of (name, type, dims, fill_seed). Writes a valid GGUF v3."""
    kv = [("general.architecture", 8, "hy_v4_flash"), ("general.name", 8, name)]
    with open(path, "wb") as f:
        f.write(b"GGUF")
        f.write(struct.pack("<I", 3))
        f.write(struct.pack("<QQ", len(tensors), len(kv)))
        for k, t, v in kv:
            SP.write_str(f, k)
            f.write(struct.pack("<I", t))
            SP.write_kv_value(f, t, v)
        at = 0
        meta = []
        for tname, ttype, dims, seed in tensors:
            nb = SP.tensor_bytes({"name": tname, "type": ttype, "dims": dims})
            meta.append((tname, ttype, dims, seed, at, nb))
            at = (at + nb + 31) & ~31
        for tname, ttype, dims, seed, off, nb in meta:
            SP.write_str(f, tname)
            f.write(struct.pack("<I", len(dims)))
            f.write(struct.pack("<%dQ" % len(dims), *dims))
            f.write(struct.pack("<I", ttype))
            f.write(struct.pack("<Q", off))
        f.write(b"\0" * ((32 - f.tell() % 32) % 32))
        data_start = f.tell()
        for tname, ttype, dims, seed, off, nb in meta:
            here = f.tell() - data_start
            f.write(b"\0" * (off - here))
            f.write(bytes((seed + i) % 251 for i in range(0, min(nb, 1 << 20))))
            if nb > (1 << 20):
                f.seek(nb - (1 << 20), 1)
                f.write(bytes((seed + i) % 251 for i in range(1 << 20)))
    return path


def triples(types_by_layer, dims=(256, 4, 8), seed0=11):
    out = []
    for layer, (g, u, d) in types_by_layer.items():
        out.append(("blk.%d.ffn_gate_exps.weight" % layer, g, list(dims), seed0 + layer))
        out.append(("blk.%d.ffn_up_exps.weight" % layer, u, list(dims), seed0 + 40 + layer))
        out.append(("blk.%d.ffn_down_exps.weight" % layer, d, list(dims), seed0 + 80 + layer))
    return out


class SpliceTest(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.mkdtemp(prefix="splice_test_")

    def p(self, *parts):
        return os.path.join(self.dir, *parts)

    def test_basic_splice(self):
        base = build_gguf(self.p("base.gguf"), "base",
            [("token_embd.weight", 8, [256, 4], 7)] + triples({0: (12,)*3, 1: (12,)*3}))
        donor = build_gguf(self.p("donor.gguf"), "donor",
            triples({1: (14,)*3}, seed0=101))
        out = self.p("out", "hybrid.gguf")
        rep = self.p("report.json")
        rc = SP.main(["--base", base, "--overlay", "1:%s" % donor,
                      "--name", "H", "--out", out, "--report", rep])
        self.assertEqual(rc, 0)
        m = SP.Model(out)
        self.assertEqual(m.kv_map["general.name"], "H")
        self.assertEqual(m.kv_map["hy41.hybrid.pool_shapes"].count(":"), 2)
        for tname in m.order:
            self.assertEqual(m.tensors[tname]["offset"] % 32, 0, tname)
        # blk.1 payload == donor's blk.1 payload; blk.0 == base's.
        d = SP.Model(donor); b = SP.Model(base)
        for tname in ("blk.1.ffn_gate_exps.weight",):
            m.f.seek(m.data_start + m.tensors[tname]["offset"])
            d.f.seek(d.data_start + d.tensors[tname]["offset"])
            self.assertEqual(m.f.read(4096), d.f.read(4096))
        for tname in ("blk.0.ffn_gate_exps.weight", "token_embd.weight"):
            m.f.seek(m.data_start + m.tensors[tname]["offset"])
            b.f.seek(b.data_start + b.tensors[tname]["offset"])
            self.assertEqual(m.f.read(4096), b.f.read(4096))
        report = json.load(open(rep))
        self.assertEqual(report["layers"]["1"], "donor.gguf")
        self.assertEqual(report["layers"]["0"], "base")

    def test_dims_mismatch_rejected(self):
        base = build_gguf(self.p("base.gguf"), "base", triples({0: (12,)*3, 1: (12,)*3}))
        donor = build_gguf(self.p("donor.gguf"), "donor",
            triples({1: (14,)*3}, dims=(512, 4, 8)))
        with self.assertRaises(SystemExit) as cm:
            SP.main(["--base", base, "--overlay", "1:%s" % donor,
                     "--out", self.p("never.gguf")])
        self.assertIn("dims mismatch", str(cm.exception))
        self.assertFalse(os.path.exists(self.p("never.gguf")))

    def test_missing_triple_rejected(self):
        base = build_gguf(self.p("base.gguf"), "base", triples({0: (12,)*3, 1: (12,)*3}))
        donor = build_gguf(self.p("donor.gguf"), "donor",
            [t for t in triples({1: (14,)*3}) if "down" not in t[0]])
        with self.assertRaises(SystemExit) as cm:
            SP.main(["--base", base, "--overlay", "1:%s" % donor,
                     "--out", self.p("never.gguf")])
        self.assertIn("lacks", str(cm.exception))

    def test_pool_shape_gate(self):
        # 6 distinct rounded pool shapes across the final layers -> must refuse.
        base = build_gguf(self.p("base.gguf"), "base",
            triples({i: (12,)*3 for i in range(6)}))
        donor_types = [(14, 14, 14), (12, 12, 14), (12, 14, 12), (14, 12, 12), (12, 14, 14)]
        overlays = []
        for layer, types in enumerate(donor_types, start=1):
            d = build_gguf(self.p("d%d.gguf" % layer), "d%d" % layer,
                triples({layer: types}, seed0=10 + layer))
            overlays.append("%d:%s" % (layer, d))
        argv = ["--base", base, "--out", self.p("never.gguf")]
        for ov in overlays:
            argv += ["--overlay", ov]
        with self.assertRaises(SystemExit) as cm:
            SP.main(argv)
        self.assertIn("pool shapes", str(cm.exception))

    def test_alignment_realigned(self):
        # Same dims on both packs, but 720-byte payloads (not a multiple of 32): the
        # output must realign every tensor after the replaced one.
        base = build_gguf(self.p("base.gguf"), "base",
            triples({0: (12,)*3, 1: (12,)*3}, dims=(32, 5, 8)))
        donor = build_gguf(self.p("donor.gguf"), "donor",
            triples({1: (2, 2, 2)}, dims=(32, 5, 8)))
        out = self.p("hybrid.gguf")
        rc = SP.main(["--base", base, "--overlay", "1:%s" % donor, "--out", out])
        self.assertEqual(rc, 0)
        m = SP.Model(out)
        for tname in m.order:
            self.assertEqual(m.tensors[tname]["offset"] % 32, 0, tname)

    def test_dry_run_writes_nothing(self):
        base = build_gguf(self.p("base.gguf"), "base",
            triples({0: (12,)*3, 1: (12,)*3}))
        rc = SP.main(["--base", base, "--out", self.p("never.gguf"), "--dry-run"])
        self.assertEqual(rc, 0)
        self.assertFalse(os.path.exists(self.p("never.gguf")))

    def test_unknown_type_rejected(self):
        path = self.p("bad.gguf")
        t = [("blk.0.ffn_gate_exps.weight", 77, [256, 4, 8], 1)]  # fake raw write
        kv = [("general.name", 8, "bad")]
        with open(path, "wb") as f:
            f.write(b"GGUF")
            f.write(struct.pack("<I", 3))
            f.write(struct.pack("<QQ", 1, len(kv)))
            for k, vt, v in kv:
                SP.write_str(f, k)
                f.write(struct.pack("<I", vt))
                SP.write_kv_value(f, vt, v)
            SP.write_str(f, t[0][0])
            f.write(struct.pack("<I", 3))
            f.write(struct.pack("<3Q", *t[0][2]))
            f.write(struct.pack("<I", 77))
            f.write(struct.pack("<Q", 0))
        with self.assertRaises(SystemExit) as cm:
            SP.Model(path)
        self.assertIn("unknown ggml type", str(cm.exception))


if __name__ == "__main__":
    unittest.main()

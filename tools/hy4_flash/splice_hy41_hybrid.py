#!/usr/bin/env python3
"""splice_hy41_hybrid.py - layer-level GGUF splicing for Hy4.1-Flash hybrid quants.

Builds a non-uniform hybrid GGUF: take every tensor from a BASE pack, except the
routed-expert triples (blk.L.ffn_{gate,up,down}_exps.weight) of the layers named by
--overlay rules, which come from other packs (layer-level replacement only - never
per-expert surgery inside a tensor).

Hard gates, all failure-exit before a single byte of output is written:
1. Every replaced tensor exists in its donor with the exact same name and dims.
2. All expert tensor types are known ggml quant types (payload sizes computable).
3. Distinct expert pool shapes across the whole trunk <= 4, where a pool shape is
   keyed exactly like the engine's ExpertSlices::open_tier: the three per-expert
   byte strides each rounded by align_for(bytes) (144 if %144==0 else 210 if
   %210==0 else 5040). The engine holds kMaxPools=4 pools.
4. Output tensor data keeps 32-byte alignment (or base's general.alignment), with
   a fresh contiguous layout; header kv is rewritten with the new offsets.

Usage:
  splice_hy41_hybrid.py --base PATH [(--overlay RANGE:PATH [--overlay ...])] \
      [--name NAME] --out PATH [--dry-run] [--report PATH] [--progress]

Example (P2-B = Maya-S with blk.1..4 experts from AngelSlim Q4_K_M):
  splice_hy41_hybrid.py --base Maya-S/...00001-of-00002.gguf \
      --overlay 1-4:Q4_K_M/Hy4.1-flash-Q4_K_M-00001-of-00002.gguf \
      --name Hy4.1-Flash-W13-H2 --out W13-H2/hy41-h2-00001-of-00002.gguf --progress

The output replaces only shard 1 (the trunk); the shard-2 Engram file is shared and
must be copied or symlinked next to the output by the caller.
"""
import argparse, json, math, os, struct, sys

# ggml type: (block_size, block_bytes)
GGML = {
    0: (1, 4), 1: (1, 2), 2: (32, 18), 3: (32, 20), 6: (32, 22), 7: (32, 24),
    8: (32, 34), 9: (32, 40), 10: (256, 84), 11: (256, 110), 12: (256, 144),
    13: (256, 176), 14: (256, 210), 15: (256, 292), 16: (256, 66), 17: (256, 74),
    18: (256, 98), 19: (256, 50), 20: (32, 18), 21: (256, 110), 22: (256, 82),
    23: (32, 20), 24: (1, 1), 25: (1, 2), 26: (1, 4), 27: (1, 8), 28: (1, 8),
    29: (256, 56), 30: (1, 2), 39: (32, 17),
}
KVT_SIMPLE = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 10: "Q", 11: "q", 12: "d"}  # u8 i8 u16 i16 u32 i32 f32 u64 i64 f64
KV_STRING, KV_ARRAY, KV_BOOL = 8, 9, 7

def tensor_bytes(t):
    bs, tb = GGML[t["type"]]
    n = 1
    for d in t["dims"]:
        n *= d
    if n % bs != 0:
        raise SystemExit("tensor %s: %d elems not a whole block for type %d" % (t["name"], n, t["type"]))
    return n // bs * tb

def engine_align_for(nbytes):
    # ExpertSlices::open_tier: 144 covers Q4_K and 210 Q6_K; otherwise the 5040 both divide.
    if nbytes % 144 == 0:
        return 144
    if nbytes % 210 == 0:
        return 210
    return 5040

def pool_shape_key(g, u, d):
    out = []
    for t in (g, u, d):
        per = tensor_bytes(t) // t["dims"][2]
        a = engine_align_for(per)
        out.append((per + a - 1) // a * a)
    return tuple(out)

class Model:
    def __init__(self, path):
        self.path = path
        with open(path, "rb") as f:
            head = f.read(4 + 4 + 8 + 8)
            if head[:4] != b"GGUF":
                raise SystemExit("%s: not a GGUF" % path)
            version = struct.unpack("<I", head[4:8])[0]
            if version != 3:
                raise SystemExit("%s: unsupported GGUF version %d" % (path, version))
            n_tensors, n_kv = struct.unpack("<QQ", head[8:24])
            self.kv = []
            self.kv_map = {}
            for _ in range(n_kv):
                key = self._read_str(f)
                vtype = struct.unpack("<I", f.read(4))[0]
                value = self._read_kv_value(f, vtype)
                self.kv.append((key, vtype, value))
                self.kv_map[key] = value
            self.tensors = {}   # name -> dict(name, dims, type, offset)
            self.order = []     # names in file order
            for _ in range(n_tensors):
                name = self._read_str(f)
                n_dims = struct.unpack("<I", f.read(4))[0]
                dims = struct.unpack("<%dQ" % n_dims, f.read(8 * n_dims))
                ttype = struct.unpack("<I", f.read(4))[0]
                offset = struct.unpack("<Q", f.read(8))[0]
                if ttype not in GGML:
                    raise SystemExit("%s: tensor %s has unknown ggml type %d" % (path, name, ttype))
                self.tensors[name] = {"name": name, "dims": list(dims), "type": ttype, "offset": offset}
                self.order.append(name)
            self.data_start = self._align(f.tell())
        self.f = open(path, "rb")
        self.header_pad = self.data_start - (4 + 4 + 8 + 8)

    @staticmethod
    def _align(n):
        return (n + 31) & ~31

    @staticmethod
    def _read_str(f):
        n = struct.unpack("<Q", f.read(8))[0]
        return f.read(n).decode("utf-8")

    def _read_kv_value(self, f, vtype):
        if vtype in KVT_SIMPLE:
            return struct.unpack("<" + KVT_SIMPLE[vtype], f.read(struct.calcsize(KVT_SIMPLE[vtype])))[0]
        if vtype == KV_BOOL:
            return struct.unpack("<?", f.read(1))[0]
        if vtype == KV_STRING:
            return self._read_str(f)
        if vtype == KV_ARRAY:
            inner = struct.unpack("<I", f.read(4))[0]
            count = struct.unpack("<Q", f.read(8))[0]
            return (inner, [self._read_kv_value(f, inner) for _ in range(count)])
        raise SystemExit("%s: unsupported kv value type %d" % (self.path, vtype))

    def read_tensor(self, t, out, progress_tag=None):
        """Stream tensor payload into `out` (file object). Returns bytes written."""
        want = tensor_bytes(t)
        self.f.seek(self.data_start + t["offset"])
        left = want
        done = 0
        while left:
            chunk = self.f.read(min(left, 256 << 20))
            if not chunk:
                raise SystemExit("%s: short read on %s" % (self.path, t["name"]))
            out.write(chunk)
            left -= len(chunk)
            done += len(chunk)
        return done

def write_str(buf, s):
    b = s.encode("utf-8")
    buf.write(struct.pack("<Q", len(b)))
    buf.write(b)

def write_kv_value(buf, vtype, value):
    if vtype in KVT_SIMPLE:
        buf.write(struct.pack("<" + KVT_SIMPLE[vtype], value))
    elif vtype == KV_BOOL:
        buf.write(struct.pack("<?", bool(value)))
    elif vtype == KV_STRING:
        write_str(buf, value)
    elif vtype == KV_ARRAY:
        inner, items = value
        buf.write(struct.pack("<I", inner))
        buf.write(struct.pack("<Q", len(items)))
        for v in items:
            write_kv_value(buf, inner, v)
    else:
        raise SystemExit("cannot write kv value type %d" % vtype)

def parse_overlay(spec):
    rng, _, path = spec.partition(":")
    if not rng or not os.path.isfile(path):
        raise SystemExit("bad --overlay %r (want L1[-L2]:path.gguf)" % spec)
    if "-" in rng:
        a, b = rng.split("-", 1)
        lo, hi = int(a), int(b)
    else:
        lo = hi = int(rng)
    if lo < 0 or hi < lo or hi > 1000:
        raise SystemExit("bad layer range %r" % rng)
    return list(range(lo, hi + 1)), path

EXPERT_ROLES = ("ffn_gate_exps.weight", "ffn_up_exps.weight", "ffn_down_exps.weight")

def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True)
    ap.add_argument("--overlay", action="append", default=[],
                    help="L1[-L2]:path.gguf - donor expert triples for those trunk layers")
    ap.add_argument("--name", default=None, help="general.name for the hybrid")
    ap.add_argument("--out", required=True)
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--report", default=None, help="write a JSON provenance report here")
    ap.add_argument("--progress", action="store_true")
    args = ap.parse_args(argv)

    base = Model(args.base)
    # Routed-expert layers of the base file.
    exp_layers = sorted(
        int(n.split(".")[1]) for n in base.order if n.endswith(EXPERT_ROLES[0]))
    if not exp_layers:
        raise SystemExit("base has no routed expert tensors")

    # layer -> (Model, tensors)
    donors = []   # (layer, Model)
    donor_of = {}
    for spec in args.overlay:
        layers, path = parse_overlay(spec)
        donor = None
        for layer in layers:
            if layer not in exp_layers:
                raise SystemExit("overlay layer blk.%d is not a routed layer of the base" % layer)
            if layer in donor_of:
                raise SystemExit("layer blk.%d given by two overlays" % layer)
            if donor is None:
                donor = Model(path)
            donor_of[layer] = donor
            donors.append((layer, donor))

    # Validate every replacement: same name, same dims, complete triple.
    replacements = {}   # tensor name -> (Model, donor tensor)
    for layer, donor in donors:
        for role in EXPERT_ROLES:
            name = "blk.%d.%s" % (layer, role)
            b = base.tensors.get(name)
            d = donor.tensors.get(name)
            if b is None:
                raise SystemExit("base lacks %s" % name)
            if d is None:
                raise SystemExit("%s lacks %s" % (donor.path, name))
            if list(d["dims"]) != list(b["dims"]):
                raise SystemExit("dims mismatch on %s: base %s vs donor %s" % (name, b["dims"], d["dims"]))
            replacements[name] = (donor, d)

    # Every routed layer still has a complete triple (from base or a donor).
    for layer in exp_layers:
        for role in EXPERT_ROLES:
            name = "blk.%d.%s" % (layer, role)
            if name not in base.tensors:
                raise SystemExit("base lacks %s" % name)

    # Pool-shape gate, counted over the final per-layer expert triples.
    shapes = {}
    layer_source = {}
    for layer in exp_layers:
        triple = []
        srcs = []
        for role in EXPERT_ROLES:
            name = "blk.%d.%s" % (layer, role)
            if name in replacements:
                donor, d = replacements[name]
                triple.append(d)
                srcs.append(os.path.basename(donor.path))
            else:
                triple.append(base.tensors[name])
                srcs.append("base")
        key = pool_shape_key(*triple)
        shapes.setdefault(key, []).append(layer)
        layer_source[layer] = srcs[0] if len(set(srcs)) == 1 else "+".join(srcs)
    if len(shapes) > 4:
        detail = "; ".join("shape %s layers %s" % (k, v[:6]) for k, v in shapes.items())
        raise SystemExit("hybrid has %d distinct expert pool shapes (> kMaxPools=4): %s"
                         % (len(shapes), detail))

    # All Hy4.1 packs use the default 32-byte tensor alignment; the writer realigns
    # everything to 32 and the round-trip checker reads it back with the same value.
    alignment = 32
    # The engine reads only the base metadata; keep it verbatim and append provenance.
    kv = list(base.kv)
    name = args.name or (base.kv_map.get("general.name", "hy41-hybrid"))
    kv = [(k, t, v) for (k, t, v) in kv if k not in (
        "general.name", "hy41.hybrid.base", "hy41.hybrid.overlays", "hy41.hybrid.pool_shapes")]
    kv.append(("general.name", KV_STRING, name))
    kv.append(("hy41.hybrid.base", KV_STRING, os.path.abspath(args.base)))
    kv.append(("hy41.hybrid.overlays", KV_STRING, ";".join(args.overlay)))
    kv.append(("hy41.hybrid.pool_shapes", KV_STRING, ",".join("%d:%d/%d/%d" % (len(v), *k) for k, v in sorted(shapes.items()))))
    if "split.tensors.count" in base.kv_map:
        kv = [(k, t, (len(base.order) if k == "split.tensors.count" else v)) for (k, t, v) in kv]

    # Fresh contiguous layout in base file order.
    layout = []   # (name, Model, tensor, new_offset)
    at = 0
    for tname in base.order:
        t = base.tensors[tname]
        if tname in replacements:
            donor, dt = replacements[tname]
            nbytes = tensor_bytes(dt)
            layout.append((tname, donor, dt, at, nbytes))
        else:
            nbytes = tensor_bytes(t)
            layout.append((tname, base, t, at, nbytes))
        at = (at + nbytes + alignment - 1) & ~(alignment - 1)

    report = {
        "name": name,
        "base": os.path.abspath(args.base),
        "out": os.path.abspath(args.out),
        "layers": {str(l): layer_source[l] for l in exp_layers},
        "pool_shapes": [{"count": len(v), "strides": list(k), "layers": v} for k, v in sorted(shapes.items())],
        "n_tensors": len(layout),
        "payload_bytes": at,
    }
    if args.report:
        with open(args.report, "w") as f:
            json.dump(report, f, indent=1)
    total = sum(1 for _, m, _, _, _ in layout if m is not base)
    print("hybrid %s: %d tensors (%d replaced from %d donors), %d pool shapes, payload %.3f GiB"
          % (name, len(layout), total, len(donors and set(d.path for _, d in donors)) or 0,
             len(shapes), at / 2**30))
    if args.dry_run:
        return 0

    if os.path.exists(args.out):
        raise SystemExit("output exists: %s" % args.out)
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    with open(args.out, "wb") as out:
        out.write(b"GGUF")
        out.write(struct.pack("<I", 3))
        out.write(struct.pack("<QQ", len(layout), len(kv)))
        for key, vtype, value in kv:
            write_str(out, key)
            out.write(struct.pack("<I", vtype))
            write_kv_value(out, vtype, value)
        for tname, model, t, new_off, _ in layout:
            write_str(out, tname)
            dims = t["dims"]
            out.write(struct.pack("<I", len(dims)))
            out.write(struct.pack("<%dQ" % len(dims), *dims))
            out.write(struct.pack("<I", t["type"]))
            out.write(struct.pack("<Q", new_off))
        pad = (alignment - out.tell() % alignment) % alignment
        out.write(b"\0" * pad)
        data_start = out.tell()
        for i, (tname, model, t, new_off, nbytes) in enumerate(layout):
            here = (out.tell() - data_start)
            if here != new_off:
                if here > new_off:
                    raise SystemExit("layout overflow at %s" % tname)
                out.write(b"\0" * (new_off - here))
            model.read_tensor(t, out)
            if args.progress and (i % 32 == 0 or i + 1 == len(layout)):
                print("  %d/%d %s" % (i + 1, len(layout), tname))
                sys.stdout.flush()
    # Verify the written header round-trips.
    check = Model(args.out)
    if len(check.order) != len(base.order):
        raise SystemExit("round-trip tensor count mismatch")
    for tname, _, _, new_off, _ in layout:
        if check.tensors[tname]["offset"] != new_off:
            raise SystemExit("round-trip offset mismatch on %s" % tname)
    print("verified header round-trip of %s" % args.out)
    return 0

if __name__ == "__main__":
    sys.exit(main())

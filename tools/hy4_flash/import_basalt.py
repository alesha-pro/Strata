#!/usr/bin/env python3
"""Import a Hy4.1 Q6_K BASALTMF v2 text target without requantizing it."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "terminal" / "tools"))
from gguf_writer import GGUFWriter  # noqa: E402


def read_exact(f, size):
    data = f.read(size)
    if len(data) != size:
        raise ValueError("truncated Basalt section")
    return data


def directory(f):
    magic, version, count, size = struct.unpack("<8sIIQ40x", read_exact(f, 64))
    if magic != b"BASALTMF" or version != 2 or not 1 <= count <= 256 or size != os.fstat(f.fileno()).st_size:
        raise ValueError("expected a complete BASALTMF v2 file")
    sections = {}
    end = 64 + 128 * count
    for _ in range(count):
        raw, offset, length, digest = struct.unpack("<64sQQ32s16x", read_exact(f, 128))
        name = raw.rstrip(b"\0").decode()
        if name in sections or offset < end or not 0 < length <= size - offset:
            raise ValueError(f"invalid Basalt section {name}")
        sections[name] = offset, length, digest
        end = offset + length
    return sections


def chunks(f, section, chunk_size=8 << 20):
    offset, left, digest = section
    f.seek(offset)
    sha = hashlib.sha256()
    while left:
        data = read_exact(f, min(left, chunk_size))
        sha.update(data)
        left -= len(data)
        yield data
    if sha.digest() != digest:
        raise ValueError(f"section checksum mismatch at {offset}")


def plan(f):
    sections = directory(f)
    for key in ("meta", "experts.layout"):
        if sections[key][1] > 32 << 20:
            raise ValueError(f"oversized {key}")
    meta = json.loads(b"".join(chunks(f, sections["meta"])))
    layout = b"".join(chunks(f, sections["experts.layout"])).decode().splitlines()
    if meta["arch"] != "hy4flash" or meta["geometry"]["block_count"] != 42 or meta.get("mtp"):
        raise ValueError("expected a Hy4.1 target with 42 blocks and no appended MTP")
    if len(layout) != 42 or not layout[0].startswith("# experts v6:"):
        raise ValueError("expected experts.layout v6, 41 routed blocks")

    writer = GGUFWriter()
    kv = meta["gguf_kv"]
    kv["general.architecture"] = "hy_v4_flash"
    for k, value in kv.items():
        if k.startswith(("general.", "hy_v4_flash.", "tokenizer.")):
            writer.add(k, value, "array:u64" if k.endswith(".layer_multipliers") else None)

    dense = sections["gguf"][1]
    expert_bytes = sections["experts"][1]
    tensors = []
    for name, entry in meta["tensors"].items():
        section = entry.get("section", "gguf")
        kind, dims = entry["type_id"], entry["shape"]
        block, width = {0: (1, 4), 8: (32, 34), 30: (1, 2), 43: (1, 1)}[kind]
        start, size = entry["offset"], entry["bytes"]
        if (section not in ("gguf", "engram") or not 1 <= len(dims) <= 3 or min(dims) <= 0
                or dims[0] % block or math.prod(dims) // block * width != size
                or start < 0 or start + size > sections[section][1] or start % 32):
            raise ValueError(f"invalid tensor {name}")
        base = dense + expert_bytes if section == "engram" else 0
        tensors.append((name, dims, kind, base + start))

    plane = 1536 * 1536 // 256 * 210
    layer_bytes = plane * 3 * 512
    if expert_bytes != layer_bytes * 41:
        raise ValueError("unexpected expert section length")
    for b, line in enumerate(layout[1:], 1):
        if list(map(int, line.split())) != [b, 14, 14, (b - 1) * layer_bytes, 3 * plane]:
            raise ValueError(f"unsupported expert layout at block {b}")
        for r, role in enumerate(("gate", "up", "down")):
            offset = dense + (b - 1) * layer_bytes + r * plane * 512
            tensors.append((f"blk.{b}.ffn_{role}_exps.weight", [1536, 1536, 512], 14, offset))
    if len(set(t[0] for t in tensors)) != 1380 or len(tensors) != 1380:
        raise ValueError("unexpected Hy4.1 tensor inventory")
    header = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, len(tensors), len(writer.metadata)))
    for key, (kind, value) in writer.metadata.items():
        header += writer._kv_bytes(key, kind, value)
    for name, dims, kind, start in tensors:
        header += writer._scalar("string", name)
        header += struct.pack("<I" + "Q" * len(dims) + "IQ", len(dims), *dims, kind, start)
    header += bytes(-len(header) % 32)
    return header, sections, plane


def transpose_experts(out, blobs, plane, count=512):
    # Basalt packs [expert, role]. GGUF uses one [expert, row, col] per role.
    start = out.tell()
    for i, blob in enumerate(blobs):
        if len(blob) != 3 * plane:
            raise ValueError("incomplete expert triple")
        layer, expert = divmod(i, count)
        for role in range(3):
            out.seek(start + ((layer * 3 + role) * count + expert) * plane)
            out.write(blob[role * plane:(role + 1) * plane])


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("source", type=Path)
    ap.add_argument("output", nargs="?", type=Path, help="new single-file GGUF, omit for metadata check only")
    args = ap.parse_args()
    with args.source.open("rb") as f:
        header, sections, plane = plan(f)
        size = len(header) + sum(sections[k][1] for k in ("gguf", "experts", "engram"))
        print(f"Hy4.1 Q6_K, 1380 tensors, {size} output bytes")
        if not args.output:
            return
        tmp = args.output.with_name(args.output.name + ".partial")
        if args.output.exists():
            raise FileExistsError(args.output)
        out = tmp.open("xb")
        try:
            with out:
                out.write(header)
                out.writelines(chunks(f, sections["gguf"]))
                transpose_experts(out, chunks(f, sections["experts"], 3 * plane), plane)
                out.writelines(chunks(f, sections["engram"]))
                if out.tell() != size:
                    raise ValueError("wrong output length")
            os.link(tmp, args.output)
        finally:
            tmp.unlink()


if __name__ == "__main__":
    main()

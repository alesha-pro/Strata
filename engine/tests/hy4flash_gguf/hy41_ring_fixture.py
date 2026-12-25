"""Build a two-layer GGUF with 16 routed experts copied from hy41_samples.py."""
import argparse
from pathlib import Path
import struct


def write_gguf(samples: Path, path: Path):
    header = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, 6, 0))
    tensors = []
    sizes = {16: 66, 18: 98, 12: 144, 14: 210}
    offset = 0
    for layer, (gu, dn) in enumerate([(16, 18), (12, 14)]):
        with (samples / f"{gu}-{dn}.bin").open("rb") as f:
            for r, kind in enumerate(("gate", "up", "down")):
                name = f"blk.{layer}.ffn_{kind}_exps.weight".encode()
                dtype = (gu, gu, dn)[r]
                row = 6 * sizes[dtype]
                size = 1536 * row
                data = f.read(size)
                if len(data) != size:
                    raise ValueError("short sample")
                header.extend(struct.pack("<Q", len(name)) + name)
                header.extend(struct.pack("<IQQQIQ", 3, 1536, 1536, 512, dtype, offset))
                tensors.append((offset, data, row * (r + 1)))
                offset += 512 * size
    header.extend(bytes(-len(header) % 32))
    with path.open("xb") as f:
        f.write(header)
        for at, data, step in tensors:
            f.seek(len(header) + at)
            for expert in range(16):
                i = step * expert
                f.write(data[i:] + data[:i])
        f.truncate(len(header) + offset)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("samples", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write_gguf(args.samples, args.output)

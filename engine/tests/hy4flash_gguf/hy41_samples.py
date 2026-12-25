"""Print the GGUF type inventory and optionally extract benchmark triplets.

Use trusted GGUF v3 files, a local path or repo@revision/path with huggingface_hub.
Remote reads use byte ranges. No tensor payload is read unless --samples is set.
"""
import argparse
import collections
import hashlib
from pathlib import Path
import struct


def header(f):
    def num(fmt="Q"):
        return struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))[0]

    def string():
        return f.read(num()).decode()

    def skip(t, count=1):
        if t == 8:
            for _ in range(count):
                f.seek(num(), 1)
        elif t == 9:
            skip(num("I"), num())
        else:
            f.seek(count * struct.calcsize("<" + "BbHhIif?xxQqd"[t]), 1)

    if f.read(4) != b"GGUF" or num("I") != 3:
        raise ValueError("Expected GGUF v3")
    nt, nk = num(), num()
    alignment = 32
    for _ in range(nk):
        name, dtype = string(), num("I")
        if name == "general.alignment" and dtype == 4:
            alignment = num("I")
        else:
            skip(dtype)
    tensors = {}
    for _ in range(nt):
        name = string()
        dims = tuple(num() for _ in range(num("I")))
        tensors[name] = num("I"), dims, num()
    return tensors, (f.tell() + alignment - 1) // alignment * alignment


def inspect(f, samples):
    tensors, base = header(f)
    print("all types", dict(collections.Counter(t[0] for t in tensors.values())))
    layers = collections.defaultdict(list)
    for layer in range(1, 43):
        names = [f"blk.{layer}.ffn_{role}_exps.weight" for role in ("gate", "up", "down")]
        if names[0] not in tensors:
            continue
        planes = [tensors[k] for k in names]
        if any(shape != (1536, 1536, 512) for _, shape, _ in planes):
            raise ValueError(f"unexpected geometry at {layer}")
        types = tuple(t[0] for t in planes)
        layers[types].append(layer)
        if not samples or layer == 42 or len(layers[types]) != 1:
            continue
        sizes = {11: 110, 12: 144, 13: 176, 14: 210, 16: 66, 18: 98, 22: 82, 23: 136, 40: 144}
        blob = bytearray()
        for t, _, offset in planes:
            f.seek(base + offset)
            size = sizes[t] * 9216
            data = f.read(size)
            if len(data) != size:
                raise EOFError("short GGUF payload")
            blob.extend(data)
        dest = samples / f"blk{layer}-{types[0]}-{types[1]}-{types[2]}.bin"
        with dest.open("xb") as out:
            out.write(blob)
        print(dest, hashlib.sha256(blob).hexdigest())
    for types, blocks in layers.items():
        print("gate/up/down", types, blocks)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file")
    parser.add_argument("--samples", type=Path)
    args = parser.parse_args()
    if args.samples:
        args.samples.mkdir(parents=True, exist_ok=True)
    if "@" in args.file:
        from huggingface_hub import HfFileSystem

        repo, target = args.file.split("@", 1)
        revision, path = target.split("/", 1)
        source = HfFileSystem().open(repo + "/" + path, "rb", revision=revision, block_size=1 << 22)
    else:
        source = open(args.file, "rb")
    with source:
        inspect(source, args.samples)

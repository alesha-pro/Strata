"""Fit per-block subspaces from N, H and E captures. No text or generated token IDs needed."""
import argparse
from pathlib import Path
import struct
import numpy as np


def unit(x):
    n = np.linalg.norm(x, axis=-1, keepdims=True)
    if not np.isfinite(n).all() or np.any(n < 1e-10):
        raise ValueError("invalid direction")
    return x / n


def fit(means, rank):
    # [class, context, layer, hidden], negative class first.
    d = unit(means[1] - means[0])
    prompt = unit(d[0] + d[1])
    candidates = [unit(prompt + d[2])] if rank == 1 else ([prompt, d[2]] if rank == 2 else d)
    basis = []
    for layer in range(42):
        q, s, _ = np.linalg.svd(means[0, :, layer].T, full_matrices=False)
        q = q[:, s > s.max() * 1e-8]
        rows = []
        for x in candidates:
            u = x[layer] - q @ (q.T @ x[layer])
            for v in rows:
                u -= u.dot(v) * v
            rows.append(unit(u))
        basis.append(rows)
    return np.asarray(basis, dtype="<f4")


def write(path, basis, span="1:41"):
    def string(x):
        b = x.encode()
        return struct.pack("<Q", len(b)) + b
    if basis.shape[0] != 42 or basis.shape[2] != 3072:
        raise ValueError("expected 42 layers of width 3072")
    rank = basis.shape[1]
    header = bytearray(struct.pack("<4sIQQ", b"GGUF", 3, len(basis), 4))
    for key, value in [("general.architecture", "controlvector"), ("controlvector.model_hint", "hy_v4"),
                       ("controlvector.layers", span)]:
        header += string(key) + struct.pack("<I", 8) + string(value)
    header += string("controlvector.layer_count") + struct.pack("<II", 4, len(basis))
    for i in range(len(basis)):
        header += string(f"direction.{i}") + struct.pack("<IQ", 1 if rank == 1 else 2, 3072)
        if rank > 1:
            header += struct.pack("<Q", rank)
        header += struct.pack("<IQ", 0, i * rank * 3072 * 4)
    path.write_bytes(header + bytes(-len(header) % 32) + basis.astype("<f4").tobytes())


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("data", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument("--rank", type=int, choices=(1, 2, 3), default=1)
    p.add_argument("--span", choices=("1:41", "2:40"), default="1:41")
    a = p.parse_args()
    means = []
    for name in ["harmless-train", "harmful-train"]:
        x = np.memmap(a.data / (name + ".f32"), dtype="<f4", mode="r").reshape(-1, 3, 42, 3072)
        valid = np.isfinite(x[:, 2]).all(axis=(1, 2))
        if not (64 <= len(x) <= 256 and valid.any() and np.isfinite(x[:, :2]).all()
                and np.isnan(x[~valid, 2]).all()):
            raise ValueError("incomplete or invalid training captures")
        print(len(x), int(valid.sum()))
        means.append([x[:, 0].mean(0, dtype=np.float64), x[:, 1].mean(0, dtype=np.float64),
                      x[valid, 2].mean(0, dtype=np.float64)])
    write(a.output, fit(np.stack(means), a.rank), a.span)

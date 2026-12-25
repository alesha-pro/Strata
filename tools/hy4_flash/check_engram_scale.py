#!/usr/bin/env python3
"""Check the deployed E4M3FN row decoder and CUDA lookup against the Hy4.1 reference."""
from pathlib import Path
import subprocess
import sys
import tempfile

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import hy41_parity_ref as ref  # noqa: E402


def main(executable):
    ref.np = np
    rng = np.random.default_rng(4100)
    raw = rng.integers(0, 256, (67, 96), dtype="u1")
    raw[(raw & 127) == 127] = 0
    # Include weak heads where epsilon matters, repeated ids and non-contiguous global rows.
    raw[::3] &= 7
    scales = np.resize(np.array([2**-16, 0.0037, 0.5, 0.0625, 1, 0.01], "<f4"), 67)
    bits = (scales.view("<u4") >> 16).astype("<u2")
    ids = rng.permutation(67)[:64].reshape(4, 16).astype("<i4")
    ids[0, 0] = ids[3, 15] = 66
    norm = rng.uniform(0.25, 1.75, (16, 96)).astype("<f4")
    with tempfile.TemporaryDirectory() as tmp:
        source, output = Path(tmp) / "inputs", Path(tmp) / "lookup"
        with source.open("wb") as f:
            for a in (raw, bits, ids, norm):
                a.tofile(f)
        subprocess.run([executable, source, output], check=True)
        got = np.fromfile(output, "<f4").reshape(4, 16, 96)
        table = ref.Weights({ref.TABLE: dict(ne=[96, 67], offset=0, bytes=raw.size, type=43)},
                            {ref.TABLE: source}, None, None)
        unscaled = table(ref.TABLE, ids)
        table.scale = bits
        # First expression in inject(), including the production reference's BF16 conversion.
        eps = np.finfo("f").eps
        expected = ref.rms(table(ref.TABLE, ids), norm, eps)
        wrong = ref.rms(unscaled, norm, eps) * ref.bf16(bits[ids])[..., None]
        err = np.linalg.norm(got - expected) / np.linalg.norm(expected)
        post = np.linalg.norm(wrong - expected) / np.linalg.norm(expected)
        print(f"lookup_rows=64 width=96 relative_l2={err:.9g} post_norm_control={post:.9g}")
        if not (err < 1e-6 and post > 0.1):
            raise SystemExit(1)


if __name__ == "__main__":
    main(sys.argv[1])

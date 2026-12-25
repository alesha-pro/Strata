#!/usr/bin/env python3
"""Check full-vocabulary logits before collecting a Hy4.1 teacher trace."""
import argparse
import json
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import hy41_parity_ref as reference  # noqa: E402

reference.np = np


def validate_trace(path, tokens, split):
    meta = json.loads((path / "trace.json").read_text())
    shape = [len(tokens), 41, 3072]
    if meta["shape"] != shape or meta["dtype"] != "<f2" or meta["decode_start"] != split:
        raise ValueError("trace geometry or phase mismatch")
    hidden = np.memmap(path / "hidden.f16", mode="r", dtype="<f2").reshape(shape)
    with (path / "router_trace.jsonl").open() as rows:
        for pos, token in enumerate(tokens):
            phase = "prefill" if pos < split else "decode"
            for block in range(1, 42):
                top = json.loads(next(rows))
                ids = top["true_top16"]
                if top != dict(pos=pos, token_id=token, phase=phase, block_id=block, true_top16=ids):
                    raise ValueError(f"wrong metadata at position {pos}, layer {block}")
                if (len(ids) != 16 or len(set(ids)) != 16 or
                        any(type(x) is not int or x < 0 or x >= 512 for x in ids)):
                    raise ValueError(f"bad top-k at position {pos}, layer {block}")
        if next(rows, None) is not None:
            raise ValueError("extra trace rows")
    for start in range(0, len(hidden), 128):
        if not np.isfinite(hidden[start:start + 128]).all():
            raise ValueError("nonfinite hidden states")
    return dict(rows=len(tokens) * 41, hidden_bytes=hidden.nbytes, **meta)


def parity(root, logits, tokens, states=None):
    if not np.array_equal(np.load(root / "tokens.npy"), tokens[:16]):
        raise ValueError("reference IDs do not match the trace prefix")
    ref = np.load(root / "16/logits.npy")
    if ref.shape != (16, 120832) or not np.isfinite(ref).all():
        raise ValueError("invalid reference logits")
    gpu = np.fromfile(logits, "<f4").reshape(ref.shape)
    metrics = reference.compare(ref, gpu)
    metrics.update(cpu_top1=ref.argmax(1).tolist(), gpu_top1=gpu.argmax(1).tolist(),
                   first=reference.compare(np.load(root / "1/logits.npy"), gpu[:1]))
    if states is not None:
        values = np.fromfile(states, "<f4").reshape(42, 16, 4, 3072)
        errors = []
        for block, x in enumerate(values):
            target = np.load(root / f"16/{block:02d}.state.npy")
            if x.shape != target.shape or not np.isfinite(x).all() or not np.isfinite(target).all():
                raise ValueError(f"bad checkpoint at block {block}")
            diff = np.sum((target - x)**2, dtype="d")
            norm = np.sum(target**2, dtype="d")
            errors.append(float(np.sqrt(diff / max(norm, 1e-30))))
        metrics["state_rel_l2"] = errors
    return metrics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ids", type=Path, required=True)
    p.add_argument("--reference", type=Path)
    p.add_argument("--logits", type=Path, help="raw FP32 rows from --dump-logits")
    p.add_argument("--states", type=Path, help="optional --hy41-states FP32 residuals from the 16-token batch")
    p.add_argument("--trace", type=Path)
    p.add_argument("--prefix-tokens", type=int, default=4096)
    args = p.parse_args()
    if bool(args.reference) != bool(args.logits) or not (args.logits or args.trace):
        p.error("pass --reference and --logits, --trace, or both")
    if args.states and not args.logits:
        p.error("--states requires --logits")
    tokens = [int(x) for x in args.ids.read_text().split()]
    if args.logits:
        metrics = parity(args.reference, args.logits, tokens, args.states)
        print(json.dumps(metrics, allow_nan=False))
        if not metrics["kl_mean"] < 1e-4:
            raise SystemExit(1)
    if args.trace:
        print(json.dumps(validate_trace(args.trace, tokens, args.prefix_tokens)))


if __name__ == "__main__":
    main()

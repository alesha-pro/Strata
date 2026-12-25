# SPDX-License-Identifier: MIT
"""Check a Hy4 Flash all-row logits dump against an independent CPU oracle."""

import argparse
import json
from pathlib import Path

import numpy as np


def log_probabilities(rows):
    x = rows.astype(np.float64)
    if not np.isfinite(x).all():
        raise ValueError("non-finite logits")
    x -= x.max(axis=1, keepdims=True)
    x -= np.log(np.exp(x).sum(axis=1, keepdims=True))
    return x


def score(reference, candidate, labels):
    if reference.shape != candidate.shape or reference.ndim != 2:
        raise ValueError("logit shapes differ")
    n, vocab = reference.shape
    if n == 0 or labels.shape != (n,) or labels.min() < 0 or labels.max() >= vocab:
        raise ValueError("expected one next-token label per row")
    hits = confident = correct = 0
    divergence, delta = [], []
    for offset in range(0, n, 32):
        part = slice(offset, offset + 32)
        ref = log_probabilities(reference[part])
        got = log_probabilities(candidate[part])
        match = ref.argmax(axis=1) == got.argmax(axis=1)
        mask = ref.max(axis=1) >= np.log(0.9)
        hits += int(match.sum())
        confident += int(mask.sum())
        correct += int((mask & match).sum())
        diff = ref - got
        divergence.extend((np.exp(ref) * diff).sum(axis=1))
        delta.extend(diff[np.arange(len(ref)), labels[part]])
    # Resample contiguous blocks to keep nearby positions together.
    block = 32 if n >= 32 and n % 32 == 0 else 1
    values = np.asarray(delta).reshape(-1, block).mean(axis=1)
    rng = np.random.default_rng(42)
    sample = rng.choice(values, size=(4096, len(values))).mean(axis=1)
    lo, hi = np.quantile(sample, [0.025, 0.975])
    mean = float(np.mean(divergence))
    return dict(rows=n, top1=hits, confident=confident, confident_match=correct,
                mean_kl=mean, max_kl=float(max(divergence)), delta_nll=float(np.mean(delta)),
                block=block, ci95=[float(lo), float(hi)],
                passed=bool(confident > 0 and correct == confident and mean <= 0.004 and lo <= 0 <= hi))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("oracle", type=Path, help="folder with tokens.npy and N/logits.npy")
    parser.add_argument("candidate", type=Path, help="float32 --hy41-all-logits --dump-logits output")
    parser.add_argument("ids", type=Path, help="whitespace-separated prompt IDs plus one continuation ID")
    args = parser.parse_args()
    prompt = np.load(args.oracle / "tokens.npy", allow_pickle=False).reshape(-1)
    ids = np.loadtxt(args.ids, dtype=np.int64).reshape(-1)
    if len(ids) <= len(prompt) or not np.array_equal(ids[:len(prompt)], prompt):
        parser.error("prompt IDs differ or next-token label is missing")
    ref = np.load(args.oracle / str(len(prompt)) / "logits.npy", mmap_mode="r", allow_pickle=False)
    if ref.shape != (len(prompt), 120832):
        parser.error("expected every vocabulary logit for every input position")
    cand = np.memmap(args.candidate, mode="r", dtype="<f4").reshape(ref.shape)
    metrics = score(ref, cand, ids[1:len(prompt) + 1])
    print(json.dumps(metrics, allow_nan=False))
    return 0 if metrics["passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())

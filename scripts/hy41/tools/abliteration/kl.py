"""Score matched 4096-row raw --hy41-all-logits F32 files using natural logs."""
import argparse
import json
import numpy as np


def compare(stock, candidate):
    a, b = [np.memmap(f, dtype="<f4", mode="r").reshape(4096, 120832) for f in (stock, candidate)]
    kl, top = [], 0
    for i in range(0, len(a), 16):
        p, q = [x[i:i+16].astype(np.float64) for x in (a, b)]
        if not (np.isfinite(p).all() and np.isfinite(q).all()):
            raise ValueError(f"nonfinite logits at block {i}")
        top += int((p.argmax(axis=1) == q.argmax(axis=1)).sum())
        for x in [p, q]:
            x -= x.max(axis=1, keepdims=True)
            x -= np.log(np.exp(x).sum(axis=1, keepdims=True))
        kl.extend((np.exp(p) * (p - q)).sum(axis=1))
    return {"rows": len(kl), "mean_kl": float(np.mean(kl)), "max_kl": float(max(kl)), "top1_matches": top}


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("stock")
    p.add_argument("candidate")
    a = p.parse_args()
    print(json.dumps(compare(a.stock, a.candidate)))

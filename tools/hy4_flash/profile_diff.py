#!/usr/bin/env python3
"""Compare two independent Hy4 event reports, grouped by width, mode and stage.

Example: profile_diff.py wave1.json wave3.json --rows 8 --mode replay
For legacy reports supply the measured pass count with --before-steps or
--after-steps for that width and mode. Never infer passes or nodes from calls.
"""
import argparse
import math
from pathlib import Path

if __package__:
    from .profile_table import read_profile
else:
    from profile_table import read_profile


def index(path, rows, mode, steps):
    if steps is not None and (steps < 1 or rows is None or not mode):
        raise ValueError("step counts require positive values and both --rows and --mode")
    result = {}
    for stage in read_profile(path):
        key = stage["rows"], stage["mode"], stage["stage"]
        if (rows is not None and rows != key[0]) or (mode and mode != key[1]):
            continue
        if key in result:
            raise ValueError(f"duplicate stage {key} in {path}")
        count = stage.get("steps", steps)
        nodes = stage.get("nodes")
        if count is not None and (type(count) is not int or not 0 < count <= stage["calls"]):
            raise ValueError(f"invalid step count for {key}")
        if nodes is not None and (type(nodes) is not int or nodes < 0):
            raise ValueError(f"invalid node count for {key}")
        metrics = dict(us=stage["us"], mean=stage["mean_us"])
        if count:
            metrics["ms"] = stage["us"] / count / 1000
            if nodes is not None:
                metrics["nodes"] = nodes / count
        for field in ("tflops", "gbs"):
            if field in stage:
                value = stage[field]
                if not math.isfinite(value) or value < 0:
                    raise ValueError(f"invalid {field} for {key}")
                metrics[field] = value
        result[key] = metrics
    if not result:
        raise ValueError(f"no matching stages in {path}")
    return result


def markdown(before, after, rows=None, mode=None, before_steps=None, after_steps=None):
    left = index(before, rows, mode, before_steps)
    right = index(after, rows, mode, after_steps)
    yield f"Before `{before}` / after `{after}`"
    yield ""
    yield "| T | Mode | Stage | Total us | us/call | ms/step | TF/s | GB/s | Nodes/step | Speedup |"
    yield "|---:|---|---|---:|---:|---:|---:|---:|---:|---:|"
    for key in sorted(left.keys() | right.keys()):
        a, b = left.get(key, {}), right.get(key, {})
        unit, label = ("ms", "step") if "ms" in a and "ms" in b else ("mean", "call")
        ratio = f'{a[unit] / b[unit]:.3f}x/{label}' if a.get(unit) and b.get(unit) else "-"
        cells = [str(v).replace("|", r"\|") for v in key]
        for field in ("us", "mean", "ms", "tflops", "gbs", "nodes"):
            cells.append(" / ".join(f"{r[field]:.3f}" if field in r else "-" for r in (a, b)))
        yield "| " + " | ".join([*cells, ratio]) + " |"
    yield ""
    yield ("Values are before / after. Rates use logical work. Steps count passes containing "
           "the stage. Captured nodes include nested work. Times overlap. Missing values show as -.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("before", type=Path)
    parser.add_argument("after", type=Path)
    parser.add_argument("--rows", type=int)
    parser.add_argument("--mode")
    parser.add_argument("--before-steps", type=int)
    parser.add_argument("--after-steps", type=int)
    args = parser.parse_args()
    try:
        print("\n".join(markdown(**vars(args))))
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()

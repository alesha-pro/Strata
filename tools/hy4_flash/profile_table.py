#!/usr/bin/env python3
"""Print a Hy4 event report. Nested and concurrent stage times are not additive."""
import argparse
import json
import math
from pathlib import Path


def read_profile(path):
    report = json.loads(path.read_text())
    if report["version"] != 1 or report["errors"]:
        raise ValueError("invalid or incomplete Hy4 profile")
    rows = report["stages"]
    if not rows:
        raise ValueError("no recorded stages")
    for row in rows:
        if (row["calls"] < 1 or not math.isfinite(row["us"]) or row["us"] < 0
                or not math.isfinite(row["mean_us"])
                or abs(row["us"] / row["calls"] - row["mean_us"]) > 0.001):
            raise ValueError("invalid Hy4 timing aggregate")
    return rows


def difference(rows, prior):
    """Isolate a request from two cumulative reports taken in one process."""
    def key(row):
        return row["rows"], row["stage"], row["mode"]

    previous = {key(r): r for r in prior}
    delta = []
    for row in rows:
        old = previous.pop(key(row), None)
        if old is None:
            delta.append(row)
            continue
        out = {k: row[k] for k in ("rows", "stage", "mode")}
        for name in ("calls", "us", "logical_flops", "logical_bytes"):
            if name in row or name in old:
                out[name] = row.get(name, 0) - old.get(name, 0)
                if out[name] < 0:
                    raise ValueError("cumulative profile counter decreased")
        if not out["calls"]:
            if out["us"]:
                raise ValueError("time advanced without a call")
            continue
        us = out["us"]
        out["mean_us"] = us / out["calls"]
        if us and out.get("logical_flops"):
            out["tflops"] = out["logical_flops"] / (us * 1e6)
            out["peak_devices"] = row.get("peak_devices", 1)
            out["fp16_peak_pct"] = 100 * out["tflops"] / (142 * out["peak_devices"])
        if us and out.get("logical_bytes"):
            out["gbs"] = out["logical_bytes"] / (us * 1e3)
            for name, peak in (("pcie4x16_peak_pct", 31.508), ("gddr_peak_pct", 936)):
                if name in row:
                    out[name] = 100 * out["gbs"] / peak
        delta.append(out)
    if previous:
        raise ValueError("cumulative profile lost stages")
    return delta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("json", type=Path)
    parser.add_argument("--rows", type=int)
    parser.add_argument("--mode")
    parser.add_argument("--after", type=Path, help="earlier cumulative report in the same run")
    args = parser.parse_args()
    stages = read_profile(args.json)
    if args.after:
        stages = difference(stages, read_profile(args.after))
    print("| T | Mode | Stage | Calls | Total us | Mean us | TFLOP/s | GB/s | FP16 % | GDDR % | PCIe % |")
    print("|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for row in sorted(stages, key=lambda r: (r["rows"], r["mode"], -r["us"])):
        if args.rows is not None and row["rows"] != args.rows:
            continue
        if args.mode and row["mode"] != args.mode:
            continue
        keys = ("us", "mean_us", "tflops", "gbs", "fp16_peak_pct", "gddr_peak_pct", "pcie4x16_peak_pct")
        values = [f'{row[k]:.3f}' if k in row else "-" for k in keys]
        print("|", " | ".join([str(row["rows"]), row["mode"], row["stage"], str(row["calls"]), *values]), "|")


if __name__ == "__main__":
    main()

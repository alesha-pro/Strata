#!/usr/bin/env python3
"""Print a Hy4 event report. Nested and concurrent stage times are not additive."""
import argparse
import json
from pathlib import Path


def read_profile(path):
    report = json.loads(path.read_text())
    if report["version"] != 1 or report["errors"]:
        raise ValueError("invalid or incomplete Hy4 profile")
    rows = report["stages"]
    if not rows:
        raise ValueError("no recorded stages")
    for row in rows:
        if not row["calls"] or abs(row["us"] / row["calls"] - row["mean_us"]) > 0.001:
            raise ValueError("invalid Hy4 timing aggregate")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("json", type=Path)
    parser.add_argument("--rows", type=int)
    parser.add_argument("--mode")
    args = parser.parse_args()
    stages = read_profile(args.json)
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

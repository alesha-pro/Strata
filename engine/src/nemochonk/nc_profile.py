#!/usr/bin/env python3
"""Build static placement counts from one or more Nano split route traces."""

import argparse
from pathlib import Path


def read_counts(paths):
    counts = {}
    for path in paths:
        with path.open() as trace:
            for number, line in enumerate(trace, 1):
                try:
                    key, rows, *fields = line.split()
                    if int(rows) < 1 or len(fields) != 10 * int(rows):
                        raise ValueError("expected ten top-k IDs per row")
                    bins = counts.setdefault(key, [0] * 512)
                    for field in fields:
                        expert = int(field)
                        if not 0 <= expert < len(bins):
                            raise ValueError("expert outside 0..511")
                        bins[expert] += 1
                except ValueError as exc:
                    raise ValueError(f"{path}:{number}: {exc}") from exc
    if not counts:
        raise ValueError("no partial layers recorded")
    return counts


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("traces", type=Path, nargs="+")
    args = parser.parse_args()
    try:
        for prefix, frequencies in read_counts(args.traces).items():
            print(prefix, *frequencies)
    except (OSError, ValueError) as error:
        parser.error(str(error))

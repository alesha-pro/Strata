"""Summarize the 21 synchronized streaming requests per variant."""

import csv
import sys
from pathlib import Path
from statistics import median

path = (
    Path(sys.argv[1])
    if len(sys.argv) > 1
    else Path(__file__).with_name("batched-decode.csv")
)
with path.open(newline="") as stream:
    rows = list(csv.DictReader(stream))
print("concurrent | version | median TTFT (s) | median decode TPS per request")
for n in (1, 2, 4):
    for version in sorted({row["version"] for row in rows}, reverse=True):
        group = [
            r for r in rows if r["version"] == version and int(r["concurrency"]) == n
        ]
        expected = {(i, j) for i in range(1, 4) for j in range(1, n + 1)}
        if (
            len(group) != 3 * n
            or {(int(r["run"]), int(r["request"])) for r in group} != expected
        ):
            raise ValueError(f"Incomplete or duplicate rows for {version} at {n}")
        if any(
            r["completion_tokens"] != "384" or r["finish"] != "length" for r in group
        ):
            raise ValueError("At least one request did not reach the 384-token limit")
        print(
            n,
            version,
            round(median(float(r["ttft_s"]) for r in group), 4),
            round(median(float(r["decode_tps"]) for r in group), 2),
            sep=" | ",
        )

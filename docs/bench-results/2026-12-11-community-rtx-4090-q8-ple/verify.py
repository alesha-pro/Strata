#!/usr/bin/env python3
"""Validate the packed historical evidence and print its paired results as JSON."""
import gzip
import hashlib
import json
import statistics
import tempfile
from pathlib import Path

from analyze_pairs import analyze
from bench_client import payload

HERE = Path(__file__).resolve().parent


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def canonical_sha(value):
    raw = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(raw).hexdigest()


def require(condition, message):
    if not condition:
        raise ValueError(message)


def historical_report():
    arms = read(HERE / "data/http.json")
    text = read(HERE / "data/responses.json")
    labels = [[f"pair{i}-a", f"pair{i}-b"] for i in range(1, 5)]
    parity = [["token-off", "token-on"], ["token-ref", "token-on"]]
    with tempfile.TemporaryDirectory() as name:
        tmp = Path(name)
        for label, arm in arms.items():
            d = tmp / label
            d.mkdir()
            samples = arm["samples"]
            for row in samples["runs"]:
                req = payload(row["case"], samples["profile"], samples["model"])
                require(canonical_sha(req) == row["request_sha256"], f"request mismatch: {label}/{row['case']}")
                row.update(request=req, **text[row["case"]])
            (d / "samples.json").write_text(json.dumps(samples))
            (d / "meta.json").write_text(json.dumps(arm["meta"]))
            source = HERE / "traces" / f"{label}.jsonl.gz"
            if source.exists():
                (d / "ids.jsonl").write_bytes(gzip.decompress(source.read_bytes()))
        report = analyze(tmp, labels, parity, set())
        # The native reference is an additional independent replay, outside the four timed pairs.
        from analyze_pairs import compare_samples, load_arm
        ref, _ = load_arm(tmp, "compare-ref")
        rerun, _ = load_arm(tmp, "token-ref")
        compare_samples(ref, rerun, "native reference replay")
    held = read(HERE / "data/stock.json")
    results = []
    ref = held["stock1-a"]
    for i in range(1, 4):
        a, b = (held[f"stock{i}-{s}"] for s in ("a", "b"))
        for item in (a, b):
            require(item["ok"] and item["err"] is None and item["reused_tokens"] == 0, "held-out run failed")
            for k in ("prompt_sha256", "words", "prompt_tokens", "read_tokens", "generated_tokens", "text"):
                require(ref[k] == item[k], f"held-out output/input mismatch: {i}/{k}")
        gains = {k: (1 if k.endswith("tps") else -1) * 100 * (b[k] - a[k]) / a[k]
                 for k in ("ttft_s", "total_s", "prompt_tps", "decode_tps")}
        results.append(gains)
    report["held_out_improvement_pct"] = {"pairs": results,
                                           "median": {k: statistics.median(r[k] for r in results)
                                                      for k in results[0]}}
    return report


if __name__ == "__main__":
    print(json.dumps(historical_report(), indent=2, ensure_ascii=False, allow_nan=False))

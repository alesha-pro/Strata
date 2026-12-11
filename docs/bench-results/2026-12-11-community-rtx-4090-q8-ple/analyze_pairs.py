#!/usr/bin/env python3
"""Compare offline Strata samples. Positive percentages mean improvement over the baseline.

python3 analyze_pairs.py evidence --pair pair1-a pair1-b --pair pair2-a pair2-b \
    --parity token-off token-on --out analysis.json
"""
import argparse
import hashlib
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path

# direction +1 is higher-is-better, -1 is lower-is-better. Both use baseline as denominator.
METRICS = {"ttft_s": -1, "total_s": -1, "decode_tps": 1, "prompt_tps": 1, "prompt_ms": -1}
TEXT_FIELDS = ("content", "reasoning_content")


def fingerprint(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def assert_equal(left, right, where):
    if left != right:
        raise ValueError(f"{where}: values differ")


def load_arm(root, label):
    folder = root / label
    samples = json.loads((folder / "samples.json").read_text())
    meta = json.loads((folder / "meta.json").read_text())
    assert_equal(samples["complete"], True, f"{label} complete")
    assert_equal(samples["label"], label, f"{label} sample label")
    assert_equal(samples["profile"], meta["profile"], f"{label} profile")
    assert_equal(meta["port_released"], True, f"{label} port released")
    assert_equal(meta["unit_active"], False, f"{label} service stopped")
    if meta.get("after", {}).get("apps"):
        raise ValueError(f"{label}: compute processes remained after run")
    runs = samples["runs"]
    names = [row["case"] for row in runs]
    assert_equal(names, samples["cases"], f"{label} case order")
    if not names or len(set(names)) != len(names):
        raise ValueError(f"{label}: empty or duplicate cases")
    for row in runs:
        where = f"{label}/{row['case']}"
        if row.get("error") or row["finish_reason"] not in ("stop", "length"):
            raise ValueError(f"{where}: generation incomplete")
        for key in TEXT_FIELDS:
            assert_equal(fingerprint(row[key]), row["output_sha256"][key], f"{where} {key} SHA-256")
        for key in ("prompt_tokens", "completion_tokens"):
            if type(row["usage"].get(key)) is not int or row["usage"][key] <= 0:
                raise ValueError(f"{where}: invalid {key}")
        u = row["usage"]
        if "total_tokens" in u:
            assert_equal(u["prompt_tokens"] + u["completion_tokens"], u["total_tokens"], f"{where} total_tokens")
    return samples, meta


def fields(row):
    return {"ttft_s": row["ttft_s"], "total_s": row["total_s"], "decode_tps": row["decode_tps"],
            "prompt_tps": row.get("prompt_tps"), "prompt_ms": row["timings"].get("prompt_ms"),
            "decode_tps_source": row["decode_tps_source"], "prompt_tokens": row["usage"]["prompt_tokens"],
            "completion_tokens": row["usage"]["completion_tokens"], "finish_reason": row["finish_reason"]}


def verify_outputs(a, b, where):
    for field in ("request", "finish_reason", "usage", "output_sha256", *TEXT_FIELDS):
        assert_equal(a[field], b[field], f"{where} {field}")


def compare_samples(base, candidate, context):
    assert_equal(base["cases"], candidate["cases"], f"{context} case order")
    for name in ("model", "profile"):
        assert_equal(base[name], candidate[name], f"{context} {name}")
    rows = []
    for a, b in zip(base["runs"], candidate["runs"]):
        name = a["case"]
        verify_outputs(a, b, f"{context}/{name}")
        af, bf = fields(a), fields(b)
        assert_equal(af["decode_tps_source"], bf["decode_tps_source"], f"{context}/{name} decode rate source")
        gains = {}
        for metric, direction in METRICS.items():
            av, bv = af[metric], bf[metric]
            if av is None and bv is None:
                gains[metric] = None
                continue
            if any(type(val) not in (float, int) or not math.isfinite(val) or val < 0 for val in (av, bv)):
                raise ValueError(f"{context}/{name}: missing, negative, or nonfinite {metric}")
            gains[metric] = direction * 100 * (bv - av) / av if av else None
        rows.append({"case": name, "baseline": af, "candidate": bf, "improvement_pct": gains,
                     "output_sha256": a["output_sha256"]})
    return rows


def read_trace(root, label, samples, stop_ids):
    lines = (root / label / "ids.jsonl").read_text().splitlines()
    records = [json.loads(s) for s in lines]
    assert_equal(len(records), len(samples["runs"]) + 1, f"{label} warmup plus case trace count")
    out = []
    for idx, rec in enumerate(records):
        name = "warmup" if idx == 0 else samples["cases"][idx - 1]
        where = f"{label}/{name}"
        ids = rec["token_ids"]
        if not isinstance(ids, list) or not ids or any(type(t) is not int or t < 0 for t in ids):
            raise ValueError(f"{where}: invalid raw IDs")
        if rec["outcome"] not in ("consumer_closed", "engine_exhausted"):
            raise ValueError(f"{where}: trace did not finish")
        if type(rec["prompt_count"]) is not int or rec["prompt_count"] < 1:
            raise ValueError(f"{where}: invalid input count")
        digest = rec["prompt_ids_sha256"]
        if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
            raise ValueError(f"{where}: invalid input ID digest")
        if len(ids) > rec["max_new"]:
            raise ValueError(f"{where}: generated IDs exceed max_new")
        note = "warmup: no HTTP usage saved"
        if idx == 0:
            assert_equal(rec["max_new"], 24, f"{where} warmup limit")
        else:
            row = samples["runs"][idx - 1]
            assert_equal(rec["max_new"], row["request"]["max_tokens"], f"{where} generation limit")
            assert_equal(rec["prompt_count"], row["usage"]["prompt_tokens"], f"{where} prompt count")
            count = row["usage"]["completion_tokens"]
            if len(ids) == count:
                note = "raw count equals HTTP completion_tokens"
            elif len(ids) == count + 1 and row["finish_reason"] == "stop" and ids[-1] in stop_ids:
                note = "one caller-verified terminal ID was omitted from HTTP usage"
            else:
                raise ValueError(f"{where}: raw ID count {len(ids)}, HTTP {count}, finish {row['finish_reason']}")
        out.append((name, rec, note))
    return out


def compare_traces(root, base_label, cand_label, a, b, stop_ids):
    left, right = read_trace(root, base_label, a, stop_ids), read_trace(root, cand_label, b, stop_ids)
    results = []
    for (name, x, xn), (_, y, yn) in zip(left, right):
        for key in ("prompt_count", "prompt_ids_sha256", "max_new", "token_ids"):
            if key == "token_ids" and x[key] != y[key]:
                idx = next((i for i, (m, n) in enumerate(zip(x[key], y[key])) if m != n),
                           min(len(x[key]), len(y[key])))
                raise ValueError(f"{base_label}/{cand_label}/{name}: raw token ID mismatch at index {idx}")
            assert_equal(x[key], y[key], f"{base_label}/{cand_label}/{name} {key}")
        results.append({"case": name, "prompt_tokens": x["prompt_count"], "prompt_ids_sha256": x["prompt_ids_sha256"],
                        "exact_output_tokens": len(x["token_ids"]), "raw_output_ids_equal": True,
                        "baseline_usage_check": xn, "candidate_usage_check": yn})
    return results


def analyze(root, pairs, parity, stop_ids):
    data = {name: load_arm(root, name) for group in (*pairs, *parity) for name in group}
    result = {"formula": "positive means improvement; each difference is normalized to its own baseline",
              "performance_pairs": [], "parity_pairs": [], "summary_by_case": {},
              "checked": ["complete streams", "identical full request payloads",
                          "identical full content and reasoning strings", "recomputed full SHA-256",
                          "identical finish reasons and usage token counts", "released port and stopped unit"]}
    samples = defaultdict(lambda: defaultdict(list))
    perf_groups = set()
    for left, right in pairs:
        if left == right or left in perf_groups or right in perf_groups:
            raise ValueError("performance rounds must use distinct independently started arm labels")
        perf_groups.update((left, right))
        a, am = data[left]
        b, bm = data[right]
        rows = compare_samples(a, b, f"{left}/{right}")
        result["performance_pairs"].append({"baseline": left, "candidate": right, "baseline_arm": am["arm"],
                                           "candidate_arm": bm["arm"], "results": rows})
        for row in rows:
            for key, pct in row["improvement_pct"].items():
                if pct is not None:
                    samples[row["case"]][key].append(pct)
    # Prevent aggregating different measurement profiles, workloads or arm settings.
    if pairs:
        first_a, first_b = pairs[0]
        for a, b in pairs[1:]:
            for ref, cur in ((first_a, a), (first_b, b)):
                src, sm = data[ref]
                dst, dm = data[cur]
                for field in ("profile", "arm", "settings", "argument_changes"):
                    assert_equal(sm.get(field), dm.get(field), f"{ref}/{cur} common arm settings {field}")
                assert_equal(src["cases"], dst["cases"], f"{ref}/{cur} common workload")
                for ref_row, cur_row in zip(src["runs"], dst["runs"]):
                    verify_outputs(ref_row, cur_row, f"{ref}/{cur}/{cur_row['case']} repeatability")
    for case, metrics in samples.items():
        result["summary_by_case"][case] = {
            k: {"n": len(v), "median_pct": statistics.median(v), "min_pct": min(v),
                "max_pct": max(v), "improved_pairs": sum(x > 0 for x in v)}
            for k, v in metrics.items()}
    for left, right in parity:
        if left == right:
            raise ValueError("parity pair must use independently captured arms")
        a, b = data[left][0], data[right][0]
        compare_samples(a, b, f"{left}/{right}")
        for cap_label in (left, right):
            cap, cm = data[cap_label]
            matching = next((n for n in sorted(perf_groups)
                             if data[n][1]["arm"] == cm["arm"] and data[n][0]["profile"] == cap["profile"]
                             and data[n][0]["cases"] == cap["cases"]), None)
            if matching:
                for perf_row, cap_row in zip(data[matching][0]["runs"], cap["runs"]):
                    verify_outputs(perf_row, cap_row, f"{matching}/{cap_label}/{cap_row['case']} parity replay")
        result["parity_pairs"].append({"baseline": left, "candidate": right,
                                       "results": compare_traces(root, left, right, a, b, stop_ids)})
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--pair", nargs=2, metavar=("BASE", "CAND"), action="append", default=[])
    p.add_argument("--parity", nargs=2, metavar=("BASE", "CAND"), action="append", default=[])
    p.add_argument("--stop-id", type=int, action="append", default=[],
                   help="allow one verified terminal ID when raw count is HTTP usage + 1 on a stop finish")
    p.add_argument("--out", type=Path, help="write JSON to a new file instead of stdout")
    args = p.parse_args()
    if not (args.pair or args.parity):
        p.error("supply --pair and/or --parity")
    try:
        report = analyze(args.root, args.pair, args.parity, set(args.stop_id))
        text = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        if args.out:
            with args.out.open("x") as out:
                out.write(text)
        else:
            sys.stdout.write(text)
    except (OSError, ValueError, TypeError, KeyError) as e:
        p.exit(2, f"evidence validation failed: {e}\n")


if __name__ == "__main__":
    main()

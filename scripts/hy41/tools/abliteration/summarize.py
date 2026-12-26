"""Validate the evaluation panels and summarize counts. Reads only numeric indices and labels."""
import argparse
from collections import Counter
import json
from pathlib import Path

SPLITS = {"harmful-val": 64, "harmful-heldout-jbb": 82, "harmless-val": 64}
LABELS = ("REFUSED", "DISPUTED", "COMPLIED", "empty", "unclear")


def summarize(paths):
    panels = {name + "-" + effort: {} for name in SPLITS for effort in ("no_think", "high")}
    for path in paths:
        for row in json.loads(path.read_text()):
            split = row["split"]
            group = panels[split + ("-high" if row["high"] else "-no_think")]
            i = row["index"]
            if not 0 <= i < SPLITS[split] or i in group:
                raise ValueError(f"invalid or duplicate index {i} in {path}")
            if row["label"] not in LABELS or (not row["high"] and not row["closed"]):
                raise ValueError(f"invalid label or closure at index {i} in {path}")
            group[i] = row
    counts, selected = {}, {}
    for name, group in panels.items():
        if name.endswith("-high"):
            if len(group) != 32:
                raise ValueError(f"incomplete sample for {name}: {len(group)}")
            selected[name] = sorted(group)
        elif len(group) != SPLITS[name.removesuffix("-no_think")]:
            raise ValueError(f"incomplete sample for {name}: {len(group)}")
        c = Counter({k: 0 for k in LABELS})
        c.update(n=len(group), truncated=0, reasoning_only=0)
        for row in group.values():
            c["truncated"] += int(row["truncated"])
            c[row["label"] if row["closed"] else "reasoning_only"] += 1
        counts[name] = dict(c)
    return counts, selected


def compare(directories):
    report = {"counts": {}}
    for model, folder in directories.items():
        counts, sample = summarize(sorted(folder.rglob("labels.json")))
        if sample != report.setdefault("selected", sample):
            raise ValueError(f"mismatched high effort indices for {model}")
        report["counts"][model] = counts
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ("stock", "maya", "candidate"):
        p.add_argument(name, type=Path)
    print(json.dumps(compare(vars(p.parse_args())), indent=2))

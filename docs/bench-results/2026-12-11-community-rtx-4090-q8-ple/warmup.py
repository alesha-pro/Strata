#!/usr/bin/env python3
"""Run the single unmeasured startup request used before each arm."""
import argparse
import json
from pathlib import Path
from bench_client import measure, payload

p = argparse.ArgumentParser(description=__doc__)
p.add_argument("config", type=Path)
args = p.parse_args()
cfg = json.loads(args.config.read_text())
body = payload("zh-chat", "screen", cfg["model_name"])
body["messages"] = [{"role": "user", "content": "请从一数到十。"}]
body["max_tokens"] = 24
measure(body, cfg.get("api_key", ""), 240)

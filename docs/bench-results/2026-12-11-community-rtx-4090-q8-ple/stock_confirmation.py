"""Independent held-out prompt using Strata's community benchmark generator, HTTP client and metrics."""
import hashlib
import json
import sys
import urllib.request
from pathlib import Path
cfgpath, out, toolpath = map(Path, sys.argv[1:4])
cfg = json.loads(cfgpath.read_text())
assert cfg["port"] == 28295 and cfg["host"] == "127.0.0.1"
sys.path.insert(0, str(toolpath))
import strata_bench as bench
urllib.request.install_opener(urllib.request.build_opener(urllib.request.ProxyHandler({})))
prompt = bench.long_prompt(24576)
r = bench.chat("http://127.0.0.1:28295", cfg["api_key"], [{"role":"user", "content":prompt}], bench.LONG_MAX_TOKENS)
row = bench.digest(r)
if not row["ok"] or int(row["reused_tokens"] or 0) != 0:
    raise RuntimeError("held-out prompt failed or reused the cache")
row.update(prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(), text=r["text"], words=24576)
out.write_text(json.dumps(row,indent=2))
print("STOCK",row["prompt_tokens"],row["ttft_s"],row["total_s"],flush=True)

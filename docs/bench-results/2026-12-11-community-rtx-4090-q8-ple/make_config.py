#!/usr/bin/env python3
"""Create a local 4090 test config. Point each argument at the corresponding local asset."""
import argparse
import json
import os
import re
import subprocess
import secrets
from pathlib import Path

def gpu_index(value):
    if re.fullmatch(r"[0-9]+", value):
        return int(value)
    if not re.fullmatch(r"GPU-[0-9a-fA-F]{8}(?:-[0-9a-fA-F]{4}){3}-[0-9a-fA-F]{12}", value):
        raise argparse.ArgumentTypeError("use a nonnegative nvidia-smi index or a full GPU UUID")
    try:
        row = subprocess.check_output(["nvidia-smi", "-i", value, "--query-gpu=index,uuid",
                                       "--format=csv,noheader,nounits"], text=True).strip()
        index, uuid = (x.strip() for x in row.split(","))
        if uuid.casefold() != value.casefold() or not index.isdigit():
            raise ValueError("unexpected GPU identity")
        return int(index)
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        raise argparse.ArgumentTypeError("could not resolve the GPU UUID using nvidia-smi") from exc


p = argparse.ArgumentParser(description=__doc__)
p.add_argument("--gpu", type=gpu_index, required=True, help="nvidia-smi GPU index or full GPU UUID")
p.add_argument("--terminal", required=True, type=Path)
p.add_argument("--engine", required=True, type=Path)
p.add_argument("--model-dir", required=True, type=Path)
p.add_argument("--ple-gguf", required=True, type=Path)
p.add_argument("--expert-profile", required=True, type=Path)
p.add_argument("--draft-vocab", required=True, type=Path)
p.add_argument("--lib-dir", type=Path, action="append", default=[])
p.add_argument("--compact", choices=("0", "1"), required=True)
p.add_argument("--out", required=True, type=Path)
opt = p.parse_args()
base = opt.model_dir.resolve(strict=True)
pack = base / "pack-gsq-iq3xxs-trunk40"
native = base / "gsq-iq3xxs-trunk40.gguf"
cfg = {"exe": str(opt.engine.resolve(strict=True)), "cwd": str(opt.terminal.resolve(strict=True)),
       "model_name": "qwen4-35b-a3b-gsq-iq3xxs-uncensored", "host": "127.0.0.1", "port": 28295,
       "api_key": secrets.token_hex(24), "gpu": opt.gpu, "gpus_asked": True, "api_monitor": False, "tokenizer": str(pack / "tokenizer"),
       "env": {"STRATA_NO_ARENA_THP": "1", "STRATA_PLE_COMPACT": opt.compact},
       "lib_dirs": [str(x.resolve(strict=True)) for x in opt.lib_dir],
       "args": ["--pack", str(pack), "--native", str(native), "--native-dense-gguf", str(native),
                "--ple-gguf", str(opt.ple_gguf.resolve(strict=True)),
                "--expert-profile", str(opt.expert_profile.resolve(strict=True)), "--expert-cache", "auto",
                "--prefill", "4096", "--max-context", "262144", "--kv", "int8", "--vram-reserve-mib", "1536",
                "--spec", "8", "--prompt-cache", "0", "--conversation-cache-slots", "0",
                "--conversation-cache-min-tokens", "8192",
                "--control-vector-scaled", str(base / "qwen4-35b-a3b-cvec-nht.gguf") + ":1.0",
                "--cvec-mode", "project", "--control-vector-layer-range", "1", "39",
                "--draft", "dflash2", "--draft-model", str(base / "dflash2-q4_0-sel4.pack"),
                "--draft-tap", "block-input", "--draft-conf", "0.35",
                "--mtp-draft-vocab", str(opt.draft_vocab.resolve(strict=True)),
                "--draft-cap", "64", "--lookup-max-t", "64", "--lookup-sizes", "16,32,48,64"]}
fd = os.open(opt.out, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
with os.fdopen(fd, "w") as f:
    json.dump(cfg, f, indent=2)
    f.write("\n")

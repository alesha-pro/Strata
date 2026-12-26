"""Materialize a Hy4 direct GGUF HTTP config and run the pinned Strata server."""
import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[1]


def build(n, model, context, mode, vision):
    preset = json.loads((ROOT / "configs" / f"{n}gpu.json").read_text())
    env = preset["env"]
    env["CUDA_VISIBLE_DEVICES"] = os.getenv("CUDA_VISIBLE_DEVICES", ",".join(map(str, range(n))))
    if len(env["CUDA_VISIBLE_DEVICES"].split(",")) != n:
        raise ValueError("CUDA_VISIBLE_DEVICES must match the chosen GPU count")
    env["CUDA_DEVICE_ORDER"] = "PCI_BUS_ID"
    maya = model.startswith("Maya-")
    folder = ROOT / model if maya else ROOT / "AngelSlim" / model
    trunk, = folder.glob("*00001-of-00002.gguf*")
    args = ["--native", str(trunk), "--hy41-direct", "--context", str(context), "--engram-mode", mode]
    if maya:
        shard, = (ROOT / "Engram").glob("*00002-of-00002.gguf*")
        scales, = (ROOT / "Engram").glob("*.bf16")
        env["STRATA_HY41_ENGRAM_SHARD"] = str(shard)
        args += ["--hy41-scales", str(scales)]
    else:
        shard, = folder.glob("*00002-of-00002.gguf")
        env["STRATA_HY41_ENGRAM_SHARD"] = str(shard)
        if n == 1:
            env["STRATA_HY4_FLASH_PREFILL_SUPERCHUNK"] = "14336"
        elif n == 2:
            env["STRATA_HY4_FLASH_EP_SLOTS"] = "56,112"
        else:
            env["STRATA_HY4_FLASH_PREFILL_CHUNK"] = "512"
            env["STRATA_HY4_FLASH_PREFILL_SUPERCHUNK"] = "4096"
        if os.getenv("STRATA_HY41_ENGRAM_SCALES"):
            raise ValueError("unset STRATA_HY41_ENGRAM_SCALES for AngelSlim")
    if n == 1:
        args += ["--expert-vram", os.getenv("EXPERT_GIB", "12.5")]
    profile = ROOT / "answer_counts.txt"
    if profile.is_file():
        env["STRATA_HY4_FLASH_SMART_PROFILE" if n == 1 else "STRATA_HY4_FLASH_EP_PROFILE"] = str(profile)
    predictor = ROOT / ("expertnet.bin" if n == 1 else "expertnet_variant_a.bin")
    if n != 4 and predictor.is_file() and "STRATA_HY4_EXPERTNET_PATH" not in os.environ:
        env["STRATA_HY4_EXPERTNET_PATH"] = str(predictor)
    draft = ROOT / "Hy4.1-flash-DFly2.1-Q8_0.gguf"
    if draft.is_file():
        args += ["--draft", "dfly", "--draft-model", str(draft), "--draft-max", "7"]
    if vision:
        args += ["--vision-shard", str(ROOT / "mmproj-Hy4.1-flash-bf16.gguf")]
    return dict(exe=str(Path(os.environ["ENGINE"]).resolve()), cwd=str(ROOT), arch="hy4-flash",
                backend="cuda", model_name="hy4-flash", tokenizer=str(ROOT / "tokenizer"),
                args=args, env=env, parallel=1)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("cards", type=int, choices=[1, 2, 4])
    p.add_argument("--model", default="Maya-S")
    p.add_argument("--context", type=int, default=262400)
    p.add_argument("--engram-mode", default="nvme")
    p.add_argument("--vision", action="store_true")
    p.add_argument("--cvec", type=Path)
    p.add_argument("--cvec-scale", type=float)
    p.add_argument("--cvec-layers")
    p.add_argument("--print-config", action="store_true")
    a, extra = p.parse_known_args()
    cfg = build(a.cards, a.model, a.context, a.engram_mode, a.vision)
    # The HTTP process starts from terminal/, so resolve relative vector
    # paths in the directory where the user invoked the launcher.
    filename = a.cvec or os.getenv("STRATA_HY4_CVEC")
    if filename:
        vector = Path(filename).expanduser().resolve(strict=True)
        cfg["args"] += ["--cvec", str(vector)]
    if a.cvec_scale is not None:
        cfg["args"] += ["--cvec-scale", str(a.cvec_scale)]
    if a.cvec_layers is not None:
        cfg["args"] += ["--cvec-layers", a.cvec_layers]
    if a.print_config:
        print(json.dumps(cfg))
    else:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "hy41.json"
            path.write_text(json.dumps(cfg))
            sys.exit(subprocess.call([sys.executable, "-m", "serve.server", "--engine", "strata",
                                      "--config", str(path), *extra], cwd=Path(os.environ["STRATA"]) / "terminal"))

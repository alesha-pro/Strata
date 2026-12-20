#!/usr/bin/env python3
"""Standalone CPU vision-embedding service for the Strata Muse-Glimmer server.

Strata's own weight loader skips every `model.vision_*` tensor on purpose
(see glimmer/weights/loader.cpp), so the packed-int4 checkpoint's vision
tower is never loaded by the CUDA engine. This process dequantizes that
same vision tower (the real Meta weights, per packed_quant_config.json's
documented formulas) into plain PyTorch modules from the actual transformers
reference implementation, runs it on CPU, and serves per-image embeddings
over a tiny local HTTP API. glimmer_serve.py calls this, then splices the
returned embeddings into the running CUDA engine via the new patch_image
kernel and image_embeds wire field.

Run with a Python environment that has torch, torchvision, PIL and a
transformers build that includes the muse_glimmer model (glimmer15's own
.venv has none of these):
    python3 vision_bridge.py --model-dir <path to the model dir>
"""
import argparse
import base64
import json
import sys
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import torch
from PIL import Image
import io

from transformers.models.muse_glimmer.configuration_muse_glimmer import MuseGlimmerConfig
from transformers.models.muse_glimmer.modeling_muse_glimmer import (
    MuseGlimmerVisionModel, MuseGlimmerVisionAdapter, MuseGlimmerRMSNorm,
)
from transformers.models.muse_glimmer.image_processing_muse_glimmer import MuseGlimmerImageProcessor

from safetensors import safe_open

MAX_IMAGE_TOKENS_TOTAL = 8192  # must match IMAGE_EMBED_CAP in glimmer_runner.cu


def dequant_int4_affine(f, name):
    packed = f.get_tensor(name + ".weight_packed")
    scale = f.get_tensor(name + ".weight_scale").float()
    wmin = f.get_tensor(name + ".weight_min").float()
    n, half = packed.shape
    k = half * 2
    packed = packed.to(torch.int64)
    q_even = packed & 0x0F
    q_odd = (packed >> 4) & 0x0F
    q = torch.stack([q_even, q_odd], dim=-1).reshape(n, k).float()
    groups = k // scale.shape[1]
    dequant = (q.view(n, scale.shape[1], groups) * scale[..., None] + wmin[..., None]).view(n, k)
    return dequant.to(torch.float32)


def dequant_int8_symmetric(f, name):
    w = f.get_tensor(name + ".weight").to(torch.float32)
    scale = f.get_tensor(name + ".weight_scale").float()
    n, k = w.shape
    groups = k // scale.shape[1]
    dequant = (w.view(n, scale.shape[1], groups) * scale[..., None]).view(n, k)
    return dequant.to(torch.float32)


def load_vision_stack(model_dir: Path):
    config_json = json.loads((model_dir / "config.json").read_text())
    config = MuseGlimmerConfig(
        text_config=config_json["text_config"],
        vision_config=config_json["vision_config"],
        image_token_id=config_json["image_token_id"],
        out_hidden_size=config_json["out_hidden_size"],
        projector_hidden_size=config_json["projector_hidden_size"],
        projector_hidden_act=config_json["projector_hidden_act"],
    )
    vision_model = MuseGlimmerVisionModel(config.vision_config)
    vision_adapter = MuseGlimmerVisionAdapter(config)
    vision_projection = torch.nn.Linear(config.projector_hidden_size, config.text_config.hidden_size, bias=False)
    perception_emb_norm = MuseGlimmerRMSNorm(eps=config.text_config.rms_norm_eps, with_scale=False)

    shard = model_dir / "model-00004-of-00004.safetensors"
    with safe_open(str(shard), framework="pt") as f:
        def plain(name):
            return f.get_tensor(name).to(torch.float32)

        tower_state = {}
        for i in range(config.vision_config.num_hidden_layers):
            p = f"model.vision_tower.layers.{i}."
            for proj in ("attn.q_proj", "attn.k_proj", "attn.proj", "mlp.fc1"):
                tower_state[f"layers.{i}.{proj}.weight"] = dequant_int4_affine(f, p + proj)
                tower_state[f"layers.{i}.{proj}.bias"] = plain(p + proj + ".bias")
            for proj in ("attn.v_proj", "mlp.fc2"):
                tower_state[f"layers.{i}.{proj}.weight"] = dequant_int8_symmetric(f, p + proj)
                tower_state[f"layers.{i}.{proj}.bias"] = plain(p + proj + ".bias")
            for norm in ("norm1", "norm2"):
                tower_state[f"layers.{i}.{norm}.weight"] = plain(p + norm + ".weight")
                tower_state[f"layers.{i}.{norm}.bias"] = plain(p + norm + ".bias")
        for name in ("ln_pre.weight", "ln_pre.bias", "ln_post.weight", "ln_post.bias",
                     "patch_embedder.patch_embedding.weight",
                     "patch_embedder.position_embedding_table.weight"):
            tower_state[name] = plain("model.vision_tower." + name)

        missing, unexpected = vision_model.load_state_dict(tower_state, strict=True)
        assert not missing and not unexpected, (missing, unexpected)

        vision_adapter.load_state_dict({
            "fc1.weight": plain("model.vision_adapter.fc1.weight"),
            "fc2.weight": plain("model.vision_adapter.fc2.weight"),
        }, strict=True)
        vision_projection.load_state_dict({"weight": plain("model.vision_projection.weight")}, strict=True)

    vision_model.eval()
    vision_adapter.eval()
    vision_projection.eval()
    processor = MuseGlimmerImageProcessor()
    return config, vision_model, vision_adapter, vision_projection, perception_emb_norm, processor


class Bridge:
    def __init__(self, model_dir: Path):
        (self.config, self.vision_model, self.vision_adapter, self.vision_projection,
         self.perception_emb_norm, self.processor) = load_vision_stack(model_dir)
        self.hidden = self.config.text_config.hidden_size

    @torch.no_grad()
    def embed(self, image_bytes: bytes):
        img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        batch = self.processor(images=[img], return_tensors="pt")
        pixel_values, grid_thw = batch["pixel_values"], batch["image_grid_thw"]
        vision_out = self.vision_model(pixel_values=pixel_values, grid_thw=grid_thw)
        feats = self.vision_adapter(vision_out.last_hidden_state)
        feats = self.vision_projection(feats)
        feats = self.perception_emb_norm(feats)
        n = feats.shape[0]
        if n > MAX_IMAGE_TOKENS_TOTAL:
            raise ValueError(f"image needs {n} tokens, over the {MAX_IMAGE_TOKENS_TOTAL} cap")
        return feats.contiguous().numpy(), n


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        sys.stderr.write("%s\n" % (fmt % args))

    def do_GET(self):
        if self.path == "/health":
            body = json.dumps({"status": "ok", "hidden": self.server.bridge.hidden}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        else:
            self.send_response(404)
            self.end_headers()

    def do_POST(self):
        if self.path != "/embed":
            self.send_response(404)
            self.end_headers()
            return
        try:
            size = int(self.headers.get("Content-Length", 0))
            if not 0 < size <= 32 * 1024 * 1024:
                raise ValueError("expected 1 to 33554432 bytes")
            image_bytes = self.rfile.read(size)
            embeds, count = self.server.bridge.embed(image_bytes)
            payload = {
                "embeds_b64": base64.b64encode(embeds.astype("<f4").tobytes()).decode("ascii"),
                "count": count,
                "hidden": self.server.bridge.hidden,
            }
            body = json.dumps(payload).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
        except Exception as exc:
            body = json.dumps({"error": str(exc)}).encode()
            self.send_response(400)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True, type=Path,
                     help="directory containing packed-int4/ (the Strata model-dir convention)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=18001)
    args = ap.parse_args()
    model_dir = args.model_dir / "packed-int4"
    print(f"loading vision tower from {model_dir} ...", file=sys.stderr)
    bridge = Bridge(model_dir)
    print("vision tower ready", file=sys.stderr)
    server = HTTPServer((args.host, args.port), Handler)
    server.bridge = bridge
    print(f"Serving on {(args.host, args.port)}", file=sys.stderr)
    server.serve_forever()


if __name__ == "__main__":
    main()

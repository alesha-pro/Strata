"""Build a Strata MTP runtime directory (experts.bin, experts.txt, dense.bin, dense.txt)
for Qwen4-35B-A3B from either MTP/mtp-Qwen4-35B-A3B-Q8_0.gguf or shard 1 blk.40."""
from __future__ import annotations
import argparse
import sys
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import iq_pack  # noqa: E402
from _paths import gguf_lib  # noqa: E402
gguf = gguf_lib()

H, FF, NE, LR, HC = 2048, 512, 256, 256, 4


def f32_to_bf16_bytes(x: np.ndarray) -> bytes:
    u32 = np.ascontiguousarray(x, dtype=np.float32).view(np.uint32)
    # round to nearest even
    l = (u32 >> 16) & 1
    rounded = u32 + 0x7FFF + l
    return (rounded >> 16).astype(np.uint16).tobytes()


def q8_0_bytes(x: np.ndarray) -> bytes:
    b = np.ascontiguousarray(x, dtype=np.float32).reshape(-1, 32)
    amax = np.abs(b).max(axis=1)
    d = amax / 127.0
    inv = np.where(d > 0, 1.0 / np.where(d > 0, d, 1.0), 0.0).astype(np.float32)
    v = b * inv[:, None]
    q = (np.sign(v) * np.floor(np.abs(v) + 0.5)).astype(np.int8)
    out = np.empty((b.shape[0], 34), dtype=np.uint8)
    out[:, :2] = d.astype(np.float16).view(np.uint8).reshape(-1, 2)
    out[:, 2:] = q.view(np.uint8)
    return out.tobytes()


def q4_0_bytes(x: np.ndarray) -> bytes:
    b = np.ascontiguousarray(x, dtype=np.float32).reshape(-1, 32)
    idx = np.argmax(np.abs(b), axis=1)
    maxv = b[np.arange(b.shape[0]), idx]
    d = maxv / -8.0
    inv = np.where(d != 0, 1.0 / np.where(d != 0, d, 1.0), 0.0).astype(np.float32)
    q = np.clip(np.trunc(b * inv[:, None] + 8.5), 0, 15).astype(np.uint8)
    packed = (q[:, :16] | (q[:, 16:] << 4)).astype(np.uint8)
    out = np.empty((b.shape[0], 18), dtype=np.uint8)
    out[:, :2] = d.astype(np.float16).view(np.uint8).reshape(-1, 2)
    out[:, 2:] = packed
    return out.tobytes()


def dequant_tensor(t) -> np.ndarray:
    tname = gguf.GGMLQuantizationType(int(t.tensor_type)).name
    raw = np.ascontiguousarray(t.data).view(np.uint8).reshape(-1)
    if tname == "F32":
        vals = raw.view(np.float32)
    elif tname == "BF16":
        vals = (raw.view(np.uint16).astype(np.uint32) << 16).view(np.float32)
    elif tname == "F16":
        vals = raw.view(np.float16).astype(np.float32)
    else:
        vals = iq_pack.dequantize(raw, tname)
    # GGUF shape is [ne0, ne1, ...]; row-major numpy shape is reversed (..., ne1, ne0)
    np_shape = tuple(int(d) for d in reversed(t.shape))
    return vals.reshape(np_shape)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--gguf", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--experts", default="native", choices=["native", "q4_0"])
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    r = gguf.GGUFReader(a.gguf)
    tens = {t.name: t for t in r.tensors}

    # 1. Experts (blk.40.ffn_{gate,up,down}_exps.weight)
    gt = tens["blk.40.ffn_gate_exps.weight"]
    ut = tens["blk.40.ffn_up_exps.weight"]
    dt = tens["blk.40.ffn_down_exps.weight"]
    if a.experts == "native":
        gu_type = int(gt.tensor_type)
        d_type = int(dt.tensor_type)
        assert int(ut.tensor_type) == gu_type
        gu_enum = gguf.GGMLQuantizationType(gu_type)
        d_enum = gguf.GGMLQuantizationType(d_type)
        gu_blk, gu_bsz = gguf.GGML_QUANT_SIZES[gu_enum]
        d_blk, d_bsz = gguf.GGML_QUANT_SIZES[d_enum]
        gu_row = (H // gu_blk) * gu_bsz
        d_row = (FF // d_blk) * d_bsz
        g_raw = np.asarray(gt.data).reshape(NE, FF, gu_row)
        u_raw = np.asarray(ut.data).reshape(NE, FF, gu_row)
        d_raw = np.asarray(dt.data).reshape(NE, H, d_row)
        blob_bytes = 2 * FF * gu_row + H * d_row
        with open(out / "experts.bin", "wb") as f:
            for e in range(NE):
                f.write(np.ascontiguousarray(g_raw[e]).tobytes())
                f.write(np.ascontiguousarray(u_raw[e]).tobytes())
                f.write(np.ascontiguousarray(d_raw[e]).tobytes())
        desc = f"native {gu_enum.name}/{d_enum.name}"
    else:
        gu_type = int(gguf.GGMLQuantizationType.Q4_0)
        d_type = gu_type
        gu_row = (H // 32) * 18
        d_row = (FF // 32) * 18
        blob_bytes = 2 * FF * gu_row + H * d_row
        g_f = dequant_tensor(gt)  # (NE, FF, H)
        u_f = dequant_tensor(ut)
        d_f = dequant_tensor(dt)  # (NE, H, FF)
        with open(out / "experts.bin", "wb") as f:
            for e in range(NE):
                f.write(q4_0_bytes(g_f[e]))
                f.write(q4_0_bytes(u_f[e]))
                f.write(q4_0_bytes(d_f[e]))
        desc = "q4_0"

    (out / "experts.txt").write_text(
        f"format native\ngu_type {gu_type}\nd_type {d_type}\n"
        f"n_expert {NE}\nn_embd {H}\nn_ff {FF}\nblob_bytes {blob_bytes}\n",
        encoding="utf-8",
    )

    # 2. Dense tensors
    lines = []
    off = 0
    with open(out / "dense.bin", "wb") as f:
        def emit(name: str, kind: str, rows: int, cols: int, raw: bytes):
            nonlocal off
            pad = (-off) % 256
            if pad:
                f.write(b"\0" * pad)
                off += pad
            f.write(raw)
            lines.append(f"{name} {kind} {rows} {cols} {off} {len(raw)}")
            off += len(raw)

        # F32 norms (GGUF already has +1 baked in!)
        norm_map = {
            "blk.40.nextn.enorm.weight": "pre_fc_norm_embedding.weight",
            "blk.40.nextn.hnorm.weight": "pre_fc_norm_hidden.weight",
            "blk.40.attn_q_norm.weight": "self_attn.q_norm.weight",
            "blk.40.attn_k_norm.weight": "self_attn.k_norm.weight",
            "blk.40.hc_attn_norm.weight": "attn_hyper_connection.hc_norm.weight",
            "blk.40.hc_ffn_norm.weight": "mlp_hyper_connection.hc_norm.weight",
            "blk.40.nextn.hc_head_norm.weight": "hyper_connection_mixer.hc_norm.weight",
        }
        for src, dst in norm_map.items():
            arr = dequant_tensor(tens[src]).reshape(-1)
            emit(dst, "f32", 1, arr.size, arr.astype(np.float32).tobytes())

        # Split eh_proj [ne0=4096, ne1=2048] -> (2048, 4096) -> fc_embedding (2048, 2048) + fc_hidden (2048, 2048)
        eh = dequant_tensor(tens["blk.40.nextn.eh_proj.weight"])
        assert eh.shape == (H, 2 * H), eh.shape
        emit("fc_embedding.weight", "q8_0", H, H, q8_0_bytes(eh[:, :H]))
        emit("fc_hidden.weight", "q8_0", H, H, q8_0_bytes(eh[:, H:]))

        # Q8_0 projections
        q8_map = {
            "blk.40.attn_q.weight": "self_attn.q_proj.weight",
            "blk.40.attn_k.weight": "self_attn.k_proj.weight",
            "blk.40.attn_v.weight": "self_attn.v_proj.weight",
            "blk.40.attn_output.weight": "self_attn.o_proj.weight",
            "blk.40.ffn_gate_shexp.weight": "mlp.shared_expert.gate_proj.weight",
            "blk.40.ffn_up_shexp.weight": "mlp.shared_expert.up_proj.weight",
            "blk.40.ffn_down_shexp.weight": "mlp.shared_expert.down_proj.weight",
        }
        for src, dst in q8_map.items():
            t = tens[src]
            rows, cols = int(t.shape[1]), int(t.shape[0])
            if int(t.tensor_type) == int(gguf.GGMLQuantizationType.Q8_0):
                raw = np.ascontiguousarray(t.data).tobytes()
            else:
                raw = q8_0_bytes(dequant_tensor(t))
            emit(dst, "q8_0", rows, cols, raw)

        # Split hc_{attn,ffn}_down_inject (260, 8192) -> down (256, 8192) + inject (4, 8192)
        for which, prefix in [("attn", "attn_hyper_connection"), ("ffn", "mlp_hyper_connection")]:
            di = dequant_tensor(tens[f"blk.40.hc_{which}_down_inject.weight"])
            assert di.shape == (LR + HC, HC * H), di.shape
            emit(f"{prefix}.input_mix_weight_down.weight", "bf16", LR, HC * H, f32_to_bf16_bytes(di[:LR, :]))
            emit(f"{prefix}.block_inject_weight.weight", "bf16", HC, HC * H, f32_to_bf16_bytes(di[LR:, :]))
            up = dequant_tensor(tens[f"blk.40.hc_{which}_up.weight"])
            assert up.shape == (HC * H, LR), up.shape
            emit(f"{prefix}.input_mix_weight_up.weight", "bf16", HC * H, LR, f32_to_bf16_bytes(up))

        # Head HC mixer
        hd = dequant_tensor(tens["blk.40.nextn.hc_head_down.weight"])
        hu = dequant_tensor(tens["blk.40.nextn.hc_head_up.weight"])
        emit("hyper_connection_mixer.input_mix_weight_down.weight", "bf16", hd.shape[0], hd.shape[1], f32_to_bf16_bytes(hd))
        emit("hyper_connection_mixer.input_mix_weight_up.weight", "bf16", hu.shape[0], hu.shape[1], f32_to_bf16_bytes(hu))

        # Router & shared expert gate
        rg = dequant_tensor(tens["blk.40.ffn_gate_inp.weight"])
        emit("mlp.gate.weight", "bf16", rg.shape[0], rg.shape[1], f32_to_bf16_bytes(rg))
        sg = dequant_tensor(tens["blk.40.ffn_gate_inp_shexp.weight"]).reshape(1, H)
        emit("mlp.shared_expert_gate.weight", "bf16", 1, H, f32_to_bf16_bytes(sg))

    (out / "dense.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"OK {out}: experts={NE*blob_bytes/1048576:.1f} MiB [{desc}], dense={off/1048576:.1f} MiB, {len(lines)} tensors")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

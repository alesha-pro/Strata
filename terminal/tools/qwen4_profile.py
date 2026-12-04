#!/usr/bin/env python3
"""Expert profile for Qwen4-35B-A3B (40 layers x 256 experts) in the STRP v1 format that --expert-profile reads.

make_profile.py is fixed at 48 layers x 512 experts (Flash-Next). With every pair resident (--expert-cache 10240), the order
only decides load order, so this writes make_profile.py's fill order: experts interleaved across layers.

usage: python3 terminal/tools/qwen4_profile.py OUT
"""
import struct
import sys

N_LAYER, N_EXPERT = 40, 256


def main() -> None:
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    ranked = [(layer, expert) for expert in range(N_EXPERT) for layer in range(N_LAYER)]
    table = [[-1] * N_EXPERT for _ in range(N_LAYER)]
    for slot, (layer, expert) in enumerate(ranked):
        table[layer][expert] = slot
    with open(sys.argv[1], "wb") as f:
        f.write(b"STRP" + struct.pack("<5I", 1, N_LAYER, N_EXPERT, len(ranked), len(ranked)))
        for layer, expert in ranked:
            f.write(struct.pack("<HH", layer, expert))
        for layer in range(N_LAYER):
            f.write(struct.pack("<%di" % N_EXPERT, *table[layer]))
    print(f"{sys.argv[1]}: {len(ranked)} pairs")


if __name__ == "__main__":
    main()

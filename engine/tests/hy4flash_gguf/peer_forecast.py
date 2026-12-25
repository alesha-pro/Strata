"""Emit a synthetic cross-layer EXPN fixture for peer_sample_test, not a trained model."""

import struct
import sys


def fixture():
    # One 3072 -> 128 -> 512 INT8 head, block 1 -> 2. Only ID 511
    # crosses the default probability threshold; it is cold under 160,256.
    blob = bytearray(64 + 80)

    def append(data):
        blob.extend(bytes(-len(blob) % 64))
        offset = len(blob)
        blob.extend(data)
        return offset

    struct.pack_into("<4s15I", blob, 0, b"EXPN", 1, 1, 0, 42, 3072, 512, 128, 1, 0, 1, 0, 0, 0, 0, 0)
    offsets = (
        append(bytes(128 * 3072)),
        append(struct.pack("<e", 1) * 128),
        append(bytes(128 * 2)),
        append(bytes(512 * 128)),
        append(struct.pack("<e", 1) * 512),
        append(struct.pack("<e", -8) * 511 + struct.pack("<e", 8)),
    )
    struct.pack_into("<iiII8Q", blob, 64, 1, 2, 1, 128, *offsets, 0, 0)
    return blob


if __name__ == "__main__":
    with open(sys.argv[1], "xb") as output:
        output.write(fixture())

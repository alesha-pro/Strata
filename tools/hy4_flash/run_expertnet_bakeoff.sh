#!/usr/bin/env bash
# SPDX-License-Identifier: MIT
# End-to-end ExpertNet training, Blind Bakeoff (Variant A vs Variant B), route_sim.py
# cache curve analysis (1x and 2x RTX 3090 budgets), W06 answer-only counts export,
# and C++/CUDA binary roundtrip verification.
#
# Usage:
#   # From W01 teacher-forced 5120-token trace (router_trace.jsonl + hidden.f16):
#   CUDA_VISIBLE_DEVICES=1 ./tools/hy4_flash/run_expertnet_bakeoff.sh \
#       --w01-dir /mnt/nvme2/scratch/hy41-strata-opt/w01/teacher-5120/16 \
#       --out-dir /mnt/ssd2/models/hy4.1-flash/expertnet
#
#   # Or from a Strata TRC1 trace (STRATA_HY4_EXPERTNET_TRACE_OUT=/path/to/trace.trc1):
#   CUDA_VISIBLE_DEVICES=1 ./tools/hy4_flash/run_expertnet_bakeoff.sh \
#       --trace /mnt/nvme2/scratch/hy41-strata-opt/w05/hy41_real.trc1 \
#       --out-dir /mnt/ssd2/models/hy4.1-flash/expertnet
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/../.." && pwd)"
PYTHON_BIN="${PYTHON_BIN:-/mnt/nvme/engines/benchmark-environments/bench-env/bin/python3}"
ROUTE_SIM="${ROUTE_SIM:-/mnt/nvme/projects/hy41-strata-opt/route_sim.py}"
CPP_TEST_BIN="${CPP_TEST_BIN:-/mnt/nvme2/scratch/hy41-strata-opt/w05/build/hy4_flash_expert_predictor_test}"

SRC_FLAG=""
SRC_VAL=""
OUT_DIR="/mnt/ssd2/models/hy4.1-flash/expertnet"
MAX_TOKENS=20000

while [[ $# -gt 0 ]]; do
    case "$1" in
        --w01-dir) SRC_FLAG="--w01-dir"; SRC_VAL="$2"; shift 2 ;;
        --trace) SRC_FLAG="--trace"; SRC_VAL="$2"; shift 2 ;;
        --out-dir) OUT_DIR="$2"; shift 2 ;;
        --max-tokens) MAX_TOKENS="$2"; shift 2 ;;
        *) echo "Unknown arg: $1" >&2; exit 2 ;;
    esac
done

if [[ -z "${SRC_FLAG}" ]]; then
    echo "Specify --w01-dir <dir> or --trace <trc1_file>" >&2
    exit 2
fi

mkdir -p "${OUT_DIR}"
JSONL="${OUT_DIR}/router_trace_route_sim.jsonl"
W06_COUNTS="${OUT_DIR}/answer_counts.txt"

echo "[1/3] Training Variant A (delta=2,3,4) & Variant B (SpecDec K=5,6,8)..."
"${PYTHON_BIN}" "${REPO_ROOT}/tools/hy4_flash/train_expertnet.py" \
    "${SRC_FLAG}" "${SRC_VAL}" \
    --out-dir "${OUT_DIR}" \
    --export-jsonl "${JSONL}" \
    --export-w06-counts "${W06_COUNTS}" \
    --max-tokens "${MAX_TOKENS}" \
    --deltas 2,3,4 \
    --export-delta 3

echo "[2/3] Running route_sim.py baseline curves (1x and 2x RTX 3090 budgets)..."
if [[ -f "${ROUTE_SIM}" ]]; then
    # Maya-S IQ2_S: 1.82 MB/expert -> 17 GB ~ 224 slots/layer (1 GPU), 40 GB ~ 512 slots/layer (2 GPU)
    # AngelSlim Q3_K: 3.98 MB/expert -> 17 GB ~ 108 slots/layer (1 GPU), 40 GB ~ 256 slots/layer (2 GPU)
    : > "${OUT_DIR}/route_sim_summary.txt"
    for SLOTS in 108 224 256 512; do
        echo "=== route_sim.py --slots ${SLOTS} --phase decode ===" | tee -a "${OUT_DIR}/route_sim_summary.txt"
        "${PYTHON_BIN}" "${ROUTE_SIM}" "${JSONL}" \
            --slots "${SLOTS}" \
            --experts 512 \
            --phase decode \
            --split 0.5 \
            | tee -a "${OUT_DIR}/route_sim_summary.txt"
    done
else
    echo "route_sim.py not found at ${ROUTE_SIM}; skipping."
fi

echo "[3/3] Verifying exported expertnet.bin with C++/CUDA ExpertPredictor..."
if [[ -x "${CPP_TEST_BIN}" ]]; then
    "${CPP_TEST_BIN}" --load-bin "${OUT_DIR}/expertnet_variant_a.bin"
    "${CPP_TEST_BIN}" --load-bin "${OUT_DIR}/expertnet_variant_b.bin"
    "${CPP_TEST_BIN}" --load-bin "${OUT_DIR}/expertnet.bin"
else
    echo "C++ binary ${CPP_TEST_BIN} not found; build hy4_flash_expert_predictor_test first."
fi

echo "Done. Artifacts in ${OUT_DIR}:"
ls -lh "${OUT_DIR}"

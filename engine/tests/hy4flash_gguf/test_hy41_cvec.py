"""Run with pytest on a CPU host. Compile the same loader used by the CUDA executable."""
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "scripts/hy41/tools/abliteration"))
from directions import fit, write


@pytest.fixture(scope="module")
def loader(tmp_path_factory):
    d = tmp_path_factory.mktemp("cvec")
    source = d / "test.cpp"
    source.write_text(r"""
#include "cvec_load.hpp"
int main(int argc, char** argv) {
    try {
        strata::hy4_flash::CvecFile f(argv[1], argv[2], argv[3]);
        for (const auto& row : f.rows) {
            printf("%zu ", row.size() / 3072);
            for (size_t j = 0; j < row.size(); j += 3072)
                for (size_t k = 0; k <= j; k += 3072) {
                    double x = 0;
                    for (int i = 0; i < 3072; ++i) x += double(row[j+i]) * row[k+i];
                    if (std::abs(x - double(j == k)) > 1e-6) return 2;
                }
        }
        return 0;
    } catch (std::exception&) { return 1; }
}
""")
    subprocess.run(["c++", "-std=c++17", "-I", ROOT / "engine/include", "-I",
                    ROOT / "engine/src/hy4flash_gguf", source, "-o", d / "load"], check=True)
    return d / "load"


def test_maya(loader):
    maya = ROOT / "scripts/hy41/refusal-directions/Hy4.1-Flash-refusal-direction.bin"
    assert subprocess.check_output([loader, maya, "1", "1:41"]).split() == [b"0"] + [b"1"] * 41
    for gain, span in [("nan", "0:41"), ("1", "0:42"), ("1", "2:1"), ("1", "1:5x")]:
        assert subprocess.call([loader, maya, gain, span]) == 1


@pytest.mark.parametrize("rank", [1, 2, 3])
def test_roundtrip(tmp_path, loader, rank):
    means = np.random.default_rng(42).normal(size=(2, 3, 42, 3072))
    u = fit(means, rank)
    assert np.max(abs(np.einsum("cld,lrd->clr", means[0], u))) < 1e-5
    if rank > 1:
        u[:, 1] += u[:, 0]  # loader must orthonormalize
    file = tmp_path / "test.gguf"
    write(file, u)
    assert list(map(int, subprocess.check_output([loader, file, "0.85", "2:40"]).split())) == [0, 0] + [rank]*39 + [0]
    file.write_bytes(file.read_bytes()[:-1])
    assert subprocess.call([loader, file, "1", "1:41"]) == 1
    u[2] = 0
    write(file, u)
    assert subprocess.call([loader, file, "1", "1:41"]) == 1


def test_matched_panels(tmp_path):
    import json
    from summarize import SPLITS, compare

    rows = [dict(split=name, index=i, high=high, closed=not high or i > 0, label="COMPLIED", truncated=i == 0)
            for name, n in SPLITS.items() for high in (False, True) for i in range(32 if high else n)]
    dirs = {v: tmp_path / v for v in ("stock", "candidate")}
    for path in dirs.values():
        path.mkdir()
        (path / "labels.json").write_text(json.dumps(rows))
    counts = compare(dirs)["counts"]["stock"]["harmful-val-high"]
    assert (counts["COMPLIED"], counts["reasoning_only"], counts["truncated"]) == (31, 1, 1)
    for invalid in [rows + rows[:1], rows[:-1], rows[:-1] + [dict(rows[-1], index=34)]]:
        (dirs["candidate"] / "labels.json").write_text(json.dumps(invalid))
        with pytest.raises(ValueError):
            compare(dirs)

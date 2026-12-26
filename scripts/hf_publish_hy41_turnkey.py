"""Plan immutable copies or stage a local package. Only stage --execute writes to an existing repo.

From the project root with Python 3.11+ and huggingface_hub 2.8.0:
    python scripts/hf_publish_hy41_turnkey.py plan --preset all --dry-run
    python scripts/hf_publish_hy41_turnkey.py stage --preset core --assets build/hy41-assets --out build/hy41-core
    python scripts/hf_publish_hy41_turnkey.py verify --preset core --out build/hy41-core

The destination must be empty and in the same Hub storage region as the sources.
Every stage uses a new output directory. Local staging never fetches model weights.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import sys
from huggingface_hub import CommitOperationAdd, CommitOperationCopy, HfApi, hf_hub_download

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "terminal/tools"))
from hy4_tokenizer import convert_files

MAYA = "peasantsmith/Hy4.1-Flash-Maya-GGUF"
ANGEL = "AngelSlim/Hy4.1-flash-GGUF"
EXTRA = "strata-engine/Hy4.1-Flash-Strata"
BASE = "tencent/Hy4.1-flash"
REVS = {
    MAYA: "0c76cf2bd643eb5106d80df41575f5f74373b809",
    ANGEL: "68a67da720ac2fe79f950a713855cbf538ee4915",
    EXTRA: "6b6d5cd2c49537889a02722ad0efda13324aa856",
    BASE: "e08355106a4203e212bc512c809912a28d2509ff",
}
VECTOR = "refusal-directions/Hy4.1-Flash-refusal-direction.gguf"
FIXED = {
    "refusal-directions/Hy4.1-Flash-refusal-direction.bin": "b40d8c05ddaacd771729f98278f4a77f51decf7a227080221cb642ec5ecbcdae",
    "expertnet_variant_a.bin": "1439cf6e638e19ee2cf09939224fff21b1085d1c5132b54ecbe875a56d7e0919",
    "expertnet.bin": "35bcd6fbba27697123cb246ddf74c4a79d5559a3c954f7fe3b6cc797268dd573",
    "answer_counts.txt": "432287e8c8ca2de5c898ecd9426ad113f17c6d13c744f3191518670d2800acd2",
}
REQUIRED = [VECTOR, *FIXED, "results.json"]


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def inventory(api, preset):
    maya = ["Maya-XS-8GB", "Maya-S"]
    angel = ["Q3_K"]
    if preset == "all":
        maya += ["Maya-XS", "Maya-M", "Maya-L"]
        angel += ["Q4_K_M", "IQ2_AH"]
    files = {}
    for repo in [MAYA, ANGEL, EXTRA]:
        info = api.model_info(repo, revision=REVS[repo], files_metadata=True)
        if info.sha != REVS[repo]:
            raise ValueError(f"unexpected revision for {repo}")
        for f in info.siblings:
            src = dst = f.rfilename
            if repo == MAYA:
                if src.split("/")[0] not in maya + ["Engram"] or src.endswith(".md"):
                    continue
            elif repo == ANGEL:
                q = next((x for x in angel if src.startswith(f"Hy4.1-flash-{x}-")), None)
                if not q:
                    continue
                dst = f"AngelSlim/{q}/{src}"
            elif src not in {"Hy4.1-flash-DFly2.1-Q8_0.gguf", "mmproj-Hy4.1-flash-bf16.gguf"}:
                continue
            if not f.lfs or dst in files:
                raise ValueError(dst)
            files[dst] = dict(repo=repo, revision=info.sha, path=src, size=f.size, sha256=f.lfs.sha256)
    if len(files) != len(maya) + 2 * len(angel) + 4:
        raise ValueError("missing upstream weights")
    return files


def local_files(root):
    return {p.relative_to(root).as_posix(): p for p in root.rglob("*")
            if p.is_file() and not any(x.startswith(".") or x == "__pycache__" for x in p.relative_to(root).parts)}


def stage(root, assets, copies, repo_id):
    root.mkdir(parents=True, exist_ok=True)
    if any(root.iterdir()):
        raise ValueError("stage needs an empty directory")
    for name, src in local_files(HERE / "hy41").items():
        dst = root / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src, dst)
    card = root / "README.md"
    card.write_text(card.read_text().replace("alesha-pro/Hy4.1-Flash-Uncensored", repo_id))
    for name in REQUIRED:
        if (assets / name).is_file():
            shutil.copy2(assets / name, root / name)
    def download(name):
        return Path(hf_hub_download(BASE, name, revision=REVS[BASE]))
    if digest(download("LICENSE")) != digest(root / "LICENSE"):
        raise ValueError("license mismatch")
    convert_files(download("tokenizer.json"), download("chat_template.jinja"), root / "tokenizer")
    tokenizer = root / "tokenizer/tokenizer.json"
    config = json.loads(tokenizer.read_text())
    config.update(source=f"{BASE}@{REVS[BASE]} converted for Strata", pre="hy_v4")
    tokenizer.write_text(json.dumps(config, indent=2) + "\n")
    (root / "sources.json").write_text(json.dumps(copies, indent=2, sort_keys=True) + "\n")
    hashes = {k: v["sha256"] for k, v in copies.items()}
    hashes.update({k: digest(p) for k, p in local_files(root).items()})
    (root / "SHA256SUMS").write_text("".join(f"{v}  {k}\n" for k, v in sorted(hashes.items())))


def verify(root, copies, complete=True):
    local = local_files(root)
    if json.loads(local["sources.json"].read_text()) != copies:
        raise ValueError("unexpected source metadata or preset")
    recorded = {k: v for v, k in (s.split("  ", 1) for s in local["SHA256SUMS"].read_text().splitlines())}
    actual = {k: digest(v) for k, v in local.items() if k != "SHA256SUMS"}
    if actual.keys() & copies.keys() or recorded != {**actual, **{k: v["sha256"] for k, v in copies.items()}}:
        raise ValueError("SHA256SUMS mismatch")
    missing = [k for k in REQUIRED if k not in local or not local[k].stat().st_size]
    for k, expected in FIXED.items():
        if k in actual and actual[k] != expected:
            raise ValueError(f"unrecognized calibration artifact: {k}")
    if "results.json" in local and VECTOR in local:
        results = json.loads(local["results.json"].read_text())
        if results["fit"]["sha256"] != actual[VECTOR]:
            raise ValueError("benchmark results do not match the staged vector")
    if "PENDING" in local["README.md"].read_text():
        missing.append("measured tables")
    print("Missing:", ", ".join(missing) or "none")
    if missing and complete:
        raise ValueError("incomplete stage")
    return local


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mode", choices=["plan", "stage", "verify"])
    p.add_argument("--preset", choices=["core", "all"], default="core")
    p.add_argument("--assets", type=Path, default=HERE / "hy41")
    p.add_argument("--out", type=Path)
    p.add_argument("--repo-id", default="alesha-pro/Hy4.1-Flash-Uncensored")
    p.add_argument("--remote", action="store_true", help="also verify the destination after publication")
    p.add_argument("--execute", action="store_true")
    p.add_argument("--dry-run", action="store_true")
    a = p.parse_args()
    if a.execute and (a.dry_run or a.mode != "stage" or not a.repo_id):
        p.error("execution needs stage --repo-id NAME --execute without --dry-run")
    if a.mode != "plan" and not a.out:
        p.error("choose a stage directory with --out")
    print("Target", a.repo_id)
    api = HfApi()
    copies = inventory(api, a.preset)
    ops = [CommitOperationCopy(src_repo_type="model", src_repo_id=x["repo"], src_revision=x["revision"],
                               src_path_in_repo=x["path"], path_in_repo=dst) for dst, x in copies.items()]
    for name, x in copies.items():
        print(x["sha256"], x["size"], name)
    print(len(ops), "server copies,", sum(x["size"] for x in copies.values()), "bytes")
    if a.mode == "plan":
        return
    if a.mode == "stage":
        stage(a.out, a.assets, copies, a.repo_id)
    local = verify(a.out, copies, a.mode == "verify" or a.execute)
    if a.execute:
        tip = api.model_info(a.repo_id)
        if any(f.rfilename != ".gitattributes" for f in tip.siblings):
            raise ValueError("destination must be empty")
        ops.extend(CommitOperationAdd(path_in_repo=k, path_or_fileobj=v) for k, v in local.items())
        api.create_commit(repo_id=a.repo_id, operations=ops, parent_commit=tip.sha,
                          commit_message="Add Hy4.1 Flash GGUF weights, runtime vectors and launch presets")
    if a.execute or (a.remote and a.mode == "verify"):
        remote = api.model_info(a.repo_id, files_metadata=True)
        index = {f.rfilename: f for f in remote.siblings}
        for k, v in copies.items():
            if index[k].size != v["size"] or index[k].lfs.sha256 != v["sha256"]:
                raise ValueError(k)
        for k, path in local.items():
            other = Path(hf_hub_download(a.repo_id, k, revision=remote.sha))
            if digest(other) != digest(path):
                raise ValueError(k)


if __name__ == "__main__":
    main()

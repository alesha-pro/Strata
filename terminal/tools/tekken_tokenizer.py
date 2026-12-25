"""tools/tekken_tokenizer.py - the serve-form tokenizer directory of a Mistral model's `tekken.json` (Mistral 5 Nano / NemoChonk-Nano).

The Nemochonk engine reads `tekken.json` itself; the Python server reads a directory of `vocab.json`, `merges.txt`, `token_type.json` and
`tokenizer.json` (tools/strata_tokenizer.py Tokenizer, `pre: tekken`), and takes the chat template from the same directory. Nothing ships either for
this model: the checkpoint has `tekken.json` and no chat template. So this module builds the directory, template included, and the server calls it
at its start when the directory is missing (serve/server.py `_ensure_tekken_tokenizer`); `python tools/tekken_tokenizer.py --tekken DIR --out DIR`
builds one by hand.

THE RENAME.  Mistral spells its reasoning markers `[THINK]` (id 34) and `[/THINK]` (id 35). Strata's shared code keys on `<think>` / `</think>`
as THE reasoning marker (serve/frontend.py, every other family's dialect, clients that read `reasoning_content`), so the directory names those two
tokens the house way. The ids do not move, and the model sees the same ids. A directory made by another converter with Mistral's spelling is
renamed in memory by the server when it loads it (`spell_think`).
"""
from __future__ import annotations

import base64
import hashlib
import json
import sys
from pathlib import Path

_TOOLS = Path(__file__).resolve().parent
if str(_TOOLS) not in sys.path:
    sys.path.insert(0, str(_TOOLS))

PRE = "tekken"                # tools/strata_tokenizer.py: any name in TEKKEN_PRES splits with TEKKEN_PATTERN and merges by whole-piece lookup
FILE = "tekken.json"
FILES = ("vocab.json", "merges.txt", "token_type.json", "tokenizer.json")
TEMPLATE_NAME = "chat_template.jinja"
TEMPLATE = _TOOLS.parent / "serve" / "mistral_chat_template.jinja"      # Mistral 5 Nano's (the v15 layout of mistral-common): the server reads it from the directory

# Mistral's spelling -> Strata's. The ids stay.
THINK_MAP = {"[THINK]": "<think>", "[/THINK]": "</think>"}


class NotTekkenTokenizer(ValueError):
    """The file is not the Tekken vocabulary this module knows."""


def load(tekken_json) -> dict:
    """The parsed file: a path, a file's text, or the dict itself."""
    if isinstance(tekken_json, dict):
        return tekken_json
    if isinstance(tekken_json, Path):
        return json.loads(tekken_json.read_text(encoding="utf-8"))
    if "\n" not in tekken_json and Path(tekken_json).is_file():
        return json.loads(Path(tekken_json).read_text(encoding="utf-8"))
    return json.loads(tekken_json)


def convert(tekken_json, out_dir, *, rename_think: bool = True) -> dict:
    """Write the directory from tekken.json (a path, its text or the dict); returns the tokenizer.json config written.
    A byte token's id is `default_num_special_tokens` + its rank; a special token's id is its rank. Every special token is type 3 (CONTROL:
    matched only with parse_special) and the byte tokens type 1. `is_control` is false for `[THINK]` and `[/THINK]`, but the reference encoding
    (tiktoken) matches them only while special tokens are allowed, and type 3 gives the same ids. There is no merge list."""
    data = load(tekken_json)
    from strata_tokenizer import BYTE_TO_UNICODE, TEKKEN_PATTERN
    cfg = data.get("config") if isinstance(data, dict) else None
    cfg = cfg if isinstance(cfg, dict) else {}
    if cfg.get("pattern") != TEKKEN_PATTERN.pattern:
        raise NotTekkenTokenizer("the file's splitting rule (config.pattern) is not the Tekken rule this Strata splits with")
    if not isinstance(data.get("vocab"), list) or not isinstance(data.get("special_tokens"), list):
        raise NotTekkenTokenizer("the file has no vocab and special_tokens lists")
    n_special = int(cfg.get("default_num_special_tokens") or 1000)
    size = int(cfg.get("num_vocab_tokens") or (n_special + len(data["vocab"])))
    tokens: list[str | None] = [None] * size
    types = [1] * size
    for s in data["special_tokens"]:
        i, name = int(s["rank"]), str(s["token_str"])
        if not 0 <= i < n_special:
            raise NotTekkenTokenizer(f"the special token {name!r} has rank {i}, outside the first {n_special} ids")
        if tokens[i] is not None:
            raise NotTekkenTokenizer(f"token id {i} is given twice")
        tokens[i] = THINK_MAP.get(name, name) if rename_think else name
        types[i] = 3
    for e in data["vocab"]:
        i = n_special + int(e["rank"])
        if not n_special <= i < size:
            raise NotTekkenTokenizer(f"the token {e.get('token_str')!r} has rank {e['rank']}, outside the vocabulary of {size}")
        if tokens[i] is not None:
            raise NotTekkenTokenizer(f"token id {i} is given twice")
        tokens[i] = "".join(BYTE_TO_UNICODE[b] for b in base64.b64decode(e["token_bytes"]))
    if any(t is None for t in tokens):
        raise NotTekkenTokenizer("the vocabulary has holes")
    names = {t: i for i, t in enumerate(tokens)}
    special = {k: names[n] for k, n in (("unk", "<unk>"), ("bos", "<s>"), ("eos", "</s>"), ("pad", "<pad>")) if n in names}
    config = {"model": "gpt2", "pre": PRE, "normalizer": None, "vocab_size": size, "n_merges": 0, "special_ids": special, "add_bos_token": False,
              "think": "renamed" if rename_think else "mistral", "tekken": {"version": cfg.get("version"), "num_special_tokens": n_special}}
    write(out_dir, tokens, types, config)
    ensure_template(out_dir)
    return config


def ensure_template(out_dir) -> bool:
    """The chat template of Mistral 5 Nano in the directory when it has none (a model's own template there is left alone). The server takes
    the template from the tokenizer's directory and would otherwise fall back to another model's. False when this Strata has no template to give."""
    dst = Path(out_dir) / TEMPLATE_NAME
    if dst.exists():
        return True
    if not TEMPLATE.is_file():
        return False
    dst.write_bytes(TEMPLATE.read_bytes())
    return True


def write(out_dir, tokens: list[str], types: list[int], config: dict) -> None:
    """The four files. `merges.txt` is empty: Tekken has no merge list, a pair merges when its concatenation is a token."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "vocab.json").write_text(json.dumps({t: i for i, t in enumerate(tokens)}, ensure_ascii=False), encoding="utf-8")
    (out / "merges.txt").write_text("", encoding="utf-8")
    (out / "token_type.json").write_text(json.dumps(types), encoding="utf-8")
    (out / "tokenizer.json").write_text(json.dumps(config, ensure_ascii=False, indent=1), encoding="utf-8")


def stamp(tekken_path) -> dict:
    """What a built directory records of its file: name, size and SHA-256."""
    p = Path(tekken_path)
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return {"file": p.name, "size": p.stat().st_size, "sha256": h.hexdigest()}


def is_built(out_dir, source: dict) -> bool:
    """True when out_dir is a complete directory that records this source."""
    try:
        out = Path(out_dir)
        cfg = json.loads((out / "tokenizer.json").read_text(encoding="utf-8"))
        return isinstance(cfg, dict) and cfg.get("source") == source and all((out / n).is_file() for n in FILES[:3])
    except (OSError, ValueError):
        return False


def convert_files(tekken_path, out_dir, *, rename_think: bool = True) -> dict:
    """The file -> the directory. A directory already built from the same file is left as it is; a partial one is written again."""
    src, out = Path(tekken_path), Path(out_dir)
    st = stamp(src)
    if (out / "vocab.json").is_file() and is_built(out, st):
        return json.loads((out / "tokenizer.json").read_text(encoding="utf-8"))
    cfg = convert(src, out, rename_think=rename_think)
    cfg["source"] = st
    (out / "tokenizer.json").write_text(json.dumps(cfg, ensure_ascii=False, indent=1), encoding="utf-8")
    return cfg


def find_tekken(path) -> Path | None:
    """`tekken.json` where a `tokenizer` setting may point: the file itself, or a directory holding it (the model's). None for any other file:
    this is not the place another model's tokenizer is read."""
    p = Path(path)
    if p.is_file():
        return p if p.name.lower() == FILE else None
    if p.is_dir():
        for c in (p / FILE, p / "tokenizer" / FILE):
            if c.is_file():
                return c
    return None


def spell_think(tokens: list[str]) -> list[str]:
    """The vocabulary with Mistral's `[THINK]` / `[/THINK]` spelled `<think>` / `</think>` (a directory another converter made), where the
    house spelling is not a token of its own. The list is returned unchanged when there is nothing to rename."""
    have = set(tokens)
    out = list(tokens)
    for mistral, house in THINK_MAP.items():
        if mistral in have and house not in have:
            out[out.index(mistral)] = house
    return out


def main(argv=None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--tekken", required=True, help="the model's tekken.json, or the directory holding it")
    ap.add_argument("--out", required=True, help="the tokenizer directory to write")
    ap.add_argument("--text", help="after writing: encode this text (special tokens allowed) and print the ids")
    a = ap.parse_args(argv)
    src = find_tekken(a.tekken)
    if src is None:
        print(f"no {FILE} at {a.tekken}", file=sys.stderr)
        return 2
    try:
        cfg = convert_files(src, a.out)
    except NotTekkenTokenizer as e:
        print(f"not a Tekken tokenizer: {e}", file=sys.stderr)
        return 2
    print(f"{a.out}: {cfg['vocab_size']} tokens, {len(cfg['special_ids'])} named ids, thinking markers {cfg['think']}")
    if a.text:
        import strata_tokenizer as ST
        vocab = json.loads((Path(a.out) / "vocab.json").read_text(encoding="utf-8"))
        toks = [None] * len(vocab)
        for t, i in vocab.items():
            toks[i] = t
        tok = ST.Tokenizer(toks, [], json.loads((Path(a.out) / "token_type.json").read_text(encoding="utf-8")), cfg.get("pre"), cfg.get("special_ids"))
        print(",".join(str(i) for i in tok.encode(a.text, parse_special=True)))
    return 0


if __name__ == "__main__":
    sys.exit(main())

"""The serve-form tokenizer directory of a Mistral `tekken.json` (tools/tekken_tokenizer.py): the synthetic file's ids, types and files; the rename of the
thinking markers; the refusal of another splitting rule; and, where the real Mistral 5 Nano file is on this machine, its ids against tiktoken's (the model's own
encoding, taken with tiktoken 0.14.0 from the same tekken.json)."""
import json
import os
import sys
import time
from pathlib import Path

import pytest

TOOLS = Path(__file__).resolve().parent
if str(TOOLS) not in sys.path:
    sys.path.insert(0, str(TOOLS))

import strata_tokenizer as ST
import tekken_tokenizer as T

REAL = Path(os.environ.get("TEKKEN_JSON") or "")
needs_real = pytest.mark.skipif(not REAL.is_file(), reason="the real tekken.json of Mistral 5 Nano is not on this machine (TEKKEN_JSON)")


def small_tekken(n_special=8, pattern=None):
    """The file's shape, small: the 256 single bytes and the merged pieces "ab" and "aab", `n_special` special tokens first (`[THINK]` among them).
    Ranks: "a" 0, "b" 1, "ab" 2, "aab" 3, then the other 254 bytes in order (byte 0 is rank 4): 258 pieces.
    Byte ranks: below 97 it is 4 + byte, above 98 it is 2 + byte."""
    from strata_tokenizer import TEKKEN_PATTERN
    import base64
    pieces = {b"a": 0, b"b": 1, b"ab": 2, b"aab": 3}
    specials = [{"rank": 0, "token_str": "<unk>", "is_control": True}, {"rank": 1, "token_str": "<s>", "is_control": True},
                {"rank": 2, "token_str": "</s>", "is_control": True}, {"rank": 3, "token_str": "[INST]", "is_control": True},
                {"rank": 4, "token_str": "[THINK]", "is_control": False}, {"rank": 5, "token_str": "[/THINK]", "is_control": False},
                {"rank": 6, "token_str": "<SPECIAL_6>", "is_control": True}, {"rank": 7, "token_str": "<pad>", "is_control": True}]
    for b in range(256):
        pieces.setdefault(bytes([b]), len(pieces))
    vocab = [{"rank": r, "token_bytes": base64.b64encode(p).decode(), "token_str": p.decode("latin-1")} for p, r in sorted(pieces.items(), key=lambda x: x[1])]
    return {"config": {"pattern": pattern or TEKKEN_PATTERN.pattern, "num_vocab_tokens": n_special + len(vocab), "default_vocab_size": n_special + len(vocab),
                       "default_num_special_tokens": n_special, "version": "v15"}, "vocab": vocab, "special_tokens": specials[:n_special]}


def read_dir(d):
    d = Path(d)
    vocab = json.loads((d / "vocab.json").read_text(encoding="utf-8"))
    toks = [None] * len(vocab)
    for t, i in vocab.items():
        toks[i] = t
    cfg = json.loads((d / "tokenizer.json").read_text(encoding="utf-8"))
    return toks, json.loads((d / "token_type.json").read_text(encoding="utf-8")), cfg, (d / "merges.txt").read_text(encoding="utf-8")


def tokenizer(d):
    toks, types, cfg, _ = read_dir(d)
    return ST.Tokenizer(toks, [], types, cfg["pre"], cfg["special_ids"], normalizer=cfg["normalizer"]), toks


def test_convert_writes_the_directory_with_ids_types_and_no_merges(tmp_path):
    cfg = T.convert(small_tekken(), tmp_path)
    toks, types, cfg2, merges = read_dir(tmp_path)
    assert cfg == {k: v for k, v in cfg2.items() if k != "source"} and "source" not in cfg
    assert merges == "" and cfg2["n_merges"] == 0 and cfg2["pre"] == "tekken" and cfg2["model"] == "gpt2" and cfg2["normalizer"] is None
    # the special tokens are the first ids, the byte tokens follow at 8 + rank
    assert toks[:8] == ["<unk>", "<s>", "</s>", "[INST]", "<think>", "</think>", "<SPECIAL_6>", "<pad>"]
    assert toks[8:12] == [ST.BYTE_TO_UNICODE[97], ST.BYTE_TO_UNICODE[98], ST.BYTE_TO_UNICODE[97] + ST.BYTE_TO_UNICODE[98], 2 * ST.BYTE_TO_UNICODE[97] + ST.BYTE_TO_UNICODE[98]]
    assert toks[8 + 4] == ST.BYTE_TO_UNICODE[0] and toks[8 + 258 - 1] == ST.BYTE_TO_UNICODE[255] and len(toks) == 8 + 258 and None not in toks
    assert types == [3] * 8 + [1] * 258
    assert cfg2["special_ids"] == {"unk": 0, "bos": 1, "eos": 2, "pad": 7} and cfg2["think"] == "renamed" and cfg2["tekken"] == {"version": "v15", "num_special_tokens": 8}
    # the server reads its chat template from the same directory: Mistral 5 Nano's is put there, and a model's own is never replaced
    assert (tmp_path / "chat_template.jinja").read_bytes() == T.TEMPLATE.read_bytes()
    (tmp_path / "chat_template.jinja").write_text("the model's own", encoding="utf-8")
    T.convert(small_tekken(), tmp_path)
    assert (tmp_path / "chat_template.jinja").read_text(encoding="utf-8") == "the model's own"


def test_the_directory_encodes_as_tekken_and_round_trips(tmp_path):
    T.convert(small_tekken(), tmp_path)
    tok, _ = tokenizer(tmp_path)
    assert tok.encode("aab b\n") == [11, 44, 9, 22]        # "aab" is one piece; " b" is one piece that is no token, so its bytes; "\n"
    assert tok.encode(" ab") == [44, 10] and tok.encode("ab") == [10]
    for s in ("The capital of France is", "Hello, мир!", "日本語 👍🏽", "e\u0301 a\u030a", "\x00\x01", ""):
        assert tok.decode(tok.encode(s)) == s
    # the thinking markers are one token each only where special tokens are allowed
    assert tok.encode("<think>", parse_special=True) == [4] and tok.encode("</think>", parse_special=True) == [5]
    assert tok.encode("[THINK]", parse_special=True) != [4]
    assert tok.encode("<s>[INST]x</s>", parse_special=True) == [1, 3, 130, 2]      # "x": the byte 120, rank 4 + 118


def test_without_the_rename_mistrals_spelling_stays(tmp_path):
    T.convert(small_tekken(), tmp_path, rename_think=False)
    tok, toks = tokenizer(tmp_path)
    assert toks[4:6] == ["[THINK]", "[/THINK]"]
    assert tok.encode("[THINK]", parse_special=True) == [4] and tok.encode("<think>", parse_special=True) != [4]


def test_convert_refuses_another_splitting_rule_and_a_broken_file(tmp_path):
    with pytest.raises(T.NotTekkenTokenizer):
        T.convert(small_tekken(pattern=r"\p{N}{1,3}|[\p{L}]+"), tmp_path)
    assert not (tmp_path / "vocab.json").exists()
    data = small_tekken()
    del data["vocab"][0]
    with pytest.raises(T.NotTekkenTokenizer, match="holes"):
        T.convert(data, tmp_path)
    data = small_tekken()
    data["special_tokens"][0]["rank"] = 3                                  # the rank [INST] has
    with pytest.raises(T.NotTekkenTokenizer, match="twice"):
        T.convert(data, tmp_path)


def test_convert_files_keeps_a_directory_built_from_the_same_file(tmp_path):
    src = tmp_path / "tekken.json"
    src.write_text(json.dumps(small_tekken()), encoding="utf-8")
    out = tmp_path / "tokenizer"
    cfg = T.convert_files(src, out)
    assert cfg["source"] == {"file": "tekken.json", "size": src.stat().st_size, "sha256": cfg["source"]["sha256"]}
    before = (out / "vocab.json").stat().st_mtime_ns
    time.sleep(0.02)
    assert T.convert_files(src, out) == cfg and (out / "vocab.json").stat().st_mtime_ns == before
    # the file changed: built again; a directory without the four files: written again
    src.write_text(json.dumps(small_tekken(n_special=7)), encoding="utf-8")
    assert T.convert_files(src, out)["source"]["size"] != cfg["source"]["size"]
    (out / "tokenizer.json").unlink()
    assert "source" in T.convert_files(src, out)


def test_find_tekken_where_the_server_may_be_pointed(tmp_path):
    assert T.find_tekken(tmp_path) is None
    src = tmp_path / "tekken.json"
    src.write_text("{}", encoding="utf-8")
    assert T.find_tekken(src) == src and T.find_tekken(str(src)) == src and T.find_tekken(tmp_path) == src
    (tmp_path / "tokenizer.json").write_text("{}", encoding="utf-8")
    assert T.find_tekken(tmp_path / "tokenizer.json") is None             # another file is not taken for the model's
    src.unlink()
    (tmp_path / "tokenizer").mkdir()
    (tmp_path / "tokenizer" / "tekken.json").write_text("{}", encoding="utf-8")
    assert T.find_tekken(tmp_path) == tmp_path / "tokenizer" / "tekken.json"


def test_spell_think_renames_only_where_the_house_spelling_is_missing():
    assert T.spell_think(["<unk>", "[THINK]", "x", "[/THINK]"]) == ["<unk>", "<think>", "x", "</think>"]
    assert T.spell_think(["<unk>", "<think>", "x", "</think>"]) == ["<unk>", "<think>", "x", "</think>"]      # nothing to do
    assert T.spell_think(["a", "b"]) == ["a", "b"]
    src = ["<unk>", "[THINK]", "x", "[/THINK]"]
    spelled = T.spell_think(src)                                                                           # the list it was given is left as it is
    assert src == ["<unk>", "[THINK]", "x", "[/THINK]"] and spelled is not src


def test_cli_writes_and_encodes(tmp_path, capsys):
    src = tmp_path / "tekken.json"
    src.write_text(json.dumps(small_tekken()), encoding="utf-8")
    assert T.main(["--tekken", str(tmp_path), "--out", str(tmp_path / "tok"), "--text", "<s>ab"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[0].startswith(str(tmp_path / "tok")) and "266 tokens" in out[0]
    assert out[1] == "1,10"
    assert T.main(["--tekken", str(tmp_path / "nope"), "--out", str(tmp_path / "tok2")]) == 2
    (tmp_path / "bad").mkdir()
    (tmp_path / "bad" / "tekken.json").write_text(json.dumps({"config": {"pattern": r"\p{L}+"}}), encoding="utf-8")
    assert T.main(["--tekken", str(tmp_path / "bad"), "--out", str(tmp_path / "tok3")]) == 2 and capsys.readouterr().err.splitlines()[-1].startswith("not a Tekken tokenizer")


@needs_real
def test_the_real_file_matches_tiktoken(tmp_path):
    cfg = T.convert_files(REAL, tmp_path)
    tok, toks = tokenizer(tmp_path)
    assert cfg["vocab_size"] == 262144 and cfg["tekken"]["num_special_tokens"] == 1000
    assert toks[34:36] == ["<think>", "</think>"] and cfg["special_ids"] == {"unk": 0, "bos": 1, "eos": 2, "pad": 11}
    plain = {"The capital of France is": [2599, 9056, 1398, 10188, 1460], "Hello, мир!": [21424, 1044, 41964, 1033],
             "日本語のテキスト 1234567 👍🏽": [238579, 5760, 248257, 1032, 1049, 16557, 28299, 71301, 1141, 138216, 1189],
             "def f(x):\n    return x**2\n": [2884, 1302, 3978, 3620, 1284, 1919, 1875, 1468, 1050, 1010],
             "e\u0301 a\u030a don't  €½": [1101, 6872, 1263, 1204, 1138, 3078, 3218, 1032, 3706, 3445]}
    special = {"<s>[INST]Say hello[/INST]": [1, 3, 83906, 67951, 4], '<think>hmm</think>[ARGS]{"k": 1}': [34, 1104, 4734, 35, 32, 3745, 1107, 1557, 1032, 1049, 1125],
               "</s><pad>": [2, 11]}
    for text, ids in plain.items():
        assert tok.encode(text) == ids and tok.decode(ids) == text
    for text, ids in special.items():
        assert tok.encode(text, parse_special=True) == ids

"""The tokenizer directory of a Mistral model at the server's start: `tekken.json` builds it where the `tokenizer` setting points (or under the
the `pack/` directory inside this Strata when that place is read-only or holds another tool's files), a directory built from the same file is kept, a directory made with Mistral's
writing of the thinking markers is read the house way, and the chat template the server reads for a Tekken tokenizer
(serve/server.py `_ensure_tekken_tokenizer`, `_house_think_spelling`, `_chat_template_path`)."""
from __future__ import annotations

import json
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))
import serve.server as server  # noqa: E402
import strata_tokenizer as ST  # noqa: E402
import tekken_tokenizer as T  # noqa: E402

MISTRAL_TEMPLATE = Path(server.__file__).resolve().parent / "mistral_chat_template.jinja"
ORIGINAL_TEMPLATE = Path(server.__file__).resolve().parent / "chat_template.jinja"


def small_tekken() -> dict:
    """The file's shape, small: six special tokens (`[THINK]` and `[/THINK]` among them, ids 4 and 5) and the bytes a, b and the piece "ab"."""
    import base64
    from strata_tokenizer import TEKKEN_PATTERN
    specials = [{"rank": r, "token_str": s, "is_control": True} for r, s in enumerate(("<unk>", "<s>", "</s>", "[INST]", "[THINK]", "[/THINK]"))]
    vocab = [{"rank": r, "token_bytes": base64.b64encode(p).decode(), "token_str": p.decode()} for p, r in ((b"a", 0), (b"b", 1), (b"ab", 2))]
    return {"config": {"pattern": TEKKEN_PATTERN.pattern, "num_vocab_tokens": 9, "default_vocab_size": 9, "default_num_special_tokens": 6, "version": "v15"},
            "vocab": vocab, "special_tokens": specials}


def as_the_server_loads(d: Path) -> ST.Tokenizer:
    """The server's own reading of a directory (the block in main() after the hooks)."""
    vocab = json.loads((d / "vocab.json").read_text(encoding="utf-8"))
    tokens = [None] * len(vocab)
    for t, i in vocab.items():
        tokens[i] = t
    tokens = server._house_think_spelling(tokens)
    merges = (d / "merges.txt").read_text(encoding="utf-8").split("\n")
    types = json.loads((d / "token_type.json").read_text(encoding="utf-8"))
    cfg = json.loads((d / "tokenizer.json").read_text(encoding="utf-8"))
    return ST.Tokenizer(tokens, merges, types, cfg.get("pre") or "qwen35", cfg.get("special_ids") or None, normalizer=cfg.get("normalizer"))


class EnsureTekkenTokenizerTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def write_model(self, name="model") -> Path:
        d = self.tmp / name
        d.mkdir()
        (d / "tekken.json").write_text(json.dumps(small_tekken()), encoding="utf-8")
        return d

    def _lines(self, out) -> str:
        return "".join(c.args[0] for c in out.write.call_args_list)

    def test_the_setting_may_name_the_file_or_the_models_directory(self):
        model = self.write_model()
        for n, setting in enumerate((model, model / "tekken.json", str(model / "tekken.json"))):
            with self.subTest(setting=setting), mock.patch("sys.stdout") as out:
                got = server._ensure_tekken_tokenizer(setting)
                self.assertEqual(got, model)                     # the four files land beside the file
                self.assertTrue(all((model / n).is_file() for n in T.FILES))
                # said once that it was built; a later start says that what is there is current
                self.assertIn("generated the tokenizer directory" if n == 0 else "is current", self._lines(out))

    def test_the_directory_loads_and_the_markers_are_one_token_each(self):
        model = self.write_model()
        tok = as_the_server_loads(server._ensure_tekken_tokenizer(model))
        self.assertEqual((tok.encode("<think>", parse_special=True), tok.encode("</think>", parse_special=True)), ([4], [5]))
        self.assertEqual(tok.encode("<s>ab", parse_special=True), [1, 8])
        self.assertEqual(tok.special_ids["eos"], 2)

    def test_a_directory_built_from_the_same_file_is_kept(self):
        model = self.write_model()
        server._ensure_tekken_tokenizer(model)
        before = (model / "vocab.json").stat().st_mtime_ns
        time.sleep(0.02)
        with mock.patch("sys.stdout") as out:
            self.assertEqual(server._ensure_tekken_tokenizer(model), model)
        self.assertEqual((model / "vocab.json").stat().st_mtime_ns, before)
        self.assertIn("is current", self._lines(out))

    def test_no_tekken_json_there_is_none(self):
        (self.tmp / "tokenizer").mkdir()
        with mock.patch("sys.stdout"):
            self.assertIsNone(server._ensure_tekken_tokenizer(self.tmp / "tokenizer"))
            self.assertIsNone(server._ensure_tekken_tokenizer(self.tmp / "missing"))

    def test_a_read_only_model_directory_builds_under_the_pack_directory(self):
        model = self.write_model()
        real = T.convert_files

        def refuse_readonly(src, out, **kw):
            if Path(out) == model:
                raise PermissionError(13, "Permission denied")
            return real(src, out, **kw)

        with mock.patch.object(T, "convert_files", refuse_readonly), mock.patch.object(server, "ROOT", self.tmp / "strata"), mock.patch("sys.stdout"):
            got = server._ensure_tekken_tokenizer(model)
        self.assertEqual(got.parent, self.tmp / "strata" / "pack")          # inside this Strata, never a place of its own choosing elsewhere
        self.assertTrue(got.name.startswith("tekken-tokenizer-") and len(got.name) == len("tekken-tokenizer-") + 16)
        self.assertTrue(all((got / n).is_file() for n in T.FILES))
        self.assertFalse((model / "vocab.json").exists())

    def test_a_directory_with_another_tools_tokenizer_is_not_written_to(self):
        model = self.write_model()
        data = small_tekken()
        data["config"]["version"] = "v15-second"             # another file: its own directory under pack/
        (model / "tekken.json").write_text(json.dumps(data), encoding="utf-8")
        for n in ("vocab.json", "tokenizer.json"):            # what another converter left beside the model
            (model / n).write_text("another tool's file", encoding="utf-8")
        with mock.patch.object(server, "ROOT", self.tmp / "strata"), mock.patch("sys.stdout") as out:
            got = server._ensure_tekken_tokenizer(model / "tekken.json")      # the setting names the file: the files come from it
        self.assertEqual(got.parent, self.tmp / "strata" / "pack")
        self.assertTrue(all((got / n).is_file() for n in T.FILES))
        self.assertEqual({n: (model / n).read_text(encoding="utf-8") for n in ("vocab.json", "tokenizer.json")},
                         {"vocab.json": "another tool's file", "tokenizer.json": "another tool's file"})
        self.assertIn("generated the tokenizer directory", self._lines(out))

    def test_a_file_that_is_not_tekken_is_refused(self):
        model = self.write_model()
        data = small_tekken()
        data["config"]["pattern"] = r"[\p{L}]+"
        (model / "tekken.json").write_text(json.dumps(data), encoding="utf-8")
        with self.assertRaises(T.NotTekkenTokenizer):
            server._ensure_tekken_tokenizer(model)
        self.assertFalse((model / "vocab.json").exists())

    def test_the_directory_carries_the_chat_template(self):
        model = self.write_model()
        server._ensure_tekken_tokenizer(model)
        template = model / "chat_template.jinja"
        self.assertTrue(template.is_file())
        self.assertEqual(template.read_bytes(), MISTRAL_TEMPLATE.read_bytes())


class ChatTemplatePathTest(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_the_directorys_own_template_wins(self):
        (self.tmp / "chat_template.jinja").write_text("mine", encoding="utf-8")
        self.assertEqual(server._chat_template_path(self.tmp, "tekken"), self.tmp / "chat_template.jinja")
        self.assertEqual(server._chat_template_path(self.tmp, "qwen35"), self.tmp / "chat_template.jinja")

    def test_a_tekken_directory_without_one_gets_mistrals(self):
        self.assertTrue(MISTRAL_TEMPLATE.is_file() and ORIGINAL_TEMPLATE.is_file() and MISTRAL_TEMPLATE != ORIGINAL_TEMPLATE)
        for pre in ST.TEKKEN_PRES:
            with self.subTest(pre=pre):
                self.assertEqual(server._chat_template_path(self.tmp, pre), MISTRAL_TEMPLATE)

    def test_any_other_directory_keeps_the_original_models(self):
        for pre in (None, "", "qwen35", "deepseek3", "a-name-this-strata-does-not-know"):
            with self.subTest(pre=pre):
                self.assertEqual(server._chat_template_path(self.tmp, pre), ORIGINAL_TEMPLATE)


class HouseThinkSpellingTest(unittest.TestCase):
    def test_mistrals_writing_is_renamed_and_said(self):
        with mock.patch("sys.stdout") as out:
            got = server._house_think_spelling(["<unk>", "[THINK]", "a", "[/THINK]"])
        self.assertEqual(got, ["<unk>", "<think>", "a", "</think>"])
        self.assertEqual(len(out.write.call_args_list), 2)      # the line and its newline
        self.assertIn("they are read as", out.write.call_args_list[0].args[0])

    def test_nothing_changes_when_the_markers_are_not_tokens_or_already_the_house_way(self):
        # the third list has Mistral's and the house spelling side by side: no id is overwritten then
        for tokens in (["<unk>", "<think>", "a", "</think>"], ["a", "b"], ["<unk>", "[THINK]", "<think>", "</think>"]):
            with self.subTest(tokens=tokens), mock.patch("sys.stdout") as out:
                self.assertEqual(server._house_think_spelling(tokens), tokens)
                self.assertEqual(out.write.call_args_list, [])


if __name__ == "__main__":
    unittest.main()

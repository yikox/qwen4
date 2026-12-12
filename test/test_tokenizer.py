import base64
import json
import tempfile
import unittest
from pathlib import Path

from tokenizer import DemoTokenizer, Qwen4Tokenizer, load_tokenizer


class TokenizerTest(unittest.TestCase):
    def test_demo_tokenizer_interface_is_unchanged(self):
        tokenizer = DemoTokenizer("aba")
        self.assertEqual(tokenizer.vocab_size, 3)
        self.assertEqual(tokenizer.decode(tokenizer.encode("ab")), "ab")

    def test_loads_tokenizer_json_and_prefers_generation_eos(self):
        try:
            from tokenizers import Tokenizer
        except ImportError:
            self.skipTest("tokenizers 尚未安装")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model = {
                "version": "1.0",
                "truncation": None,
                "padding": None,
                "added_tokens": [{"id": 2, "content": "<eos>", "single_word": False,
                                  "lstrip": False, "rstrip": False, "normalized": False,
                                  "special": True}],
                "normalizer": None,
                "pre_tokenizer": None,
                "post_processor": None,
                "decoder": None,
                "model": {"type": "WordLevel", "vocab": {"hello": 0, "world": 1}, "unk_token": "hello"},
            }
            (root / "tokenizer.json").write_text(json.dumps(model), encoding="utf-8")
            compat = root / "tokenizer-compat"
            compat.mkdir()
            (compat / "tokenizer_config.json").write_text(json.dumps({"eos_token_id": 1}), encoding="utf-8")
            (root / "generation_config.json").write_text(json.dumps({"eos_token_id": [2, 1]}), encoding="utf-8")
            tokenizer = load_tokenizer(root)
            self.assertIsInstance(tokenizer, Qwen4Tokenizer)
            self.assertEqual(tokenizer.vocab_size, 3)
            self.assertEqual(tokenizer.eos_token_id, [2, 1])
            ids = tokenizer.encode("hello")
            self.assertEqual(tokenizer.decode(ids), "hello")
            special_ids = tokenizer.encode("<eos>")
            self.assertEqual(special_ids, [2])
            self.assertEqual(tokenizer.decode(special_ids), "<eos>")
            (root / "generation_config.json").unlink()
            (compat / "tokenizer_config.json").write_text(json.dumps({"eos_token": "<eos>"}))
            self.assertEqual(load_tokenizer(root).eos_token_id, 2)

    def test_errors_when_no_local_tokenizer_exists(self):
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(FileNotFoundError):
                load_tokenizer(directory)

    def test_generation_eos_can_be_absent(self):
        class Backend:
            def encode(self, text, **kwargs):
                return [0]

            def decode(self, ids):
                return "x"

        tokenizer = Qwen4Tokenizer(Backend(), 1, None, backend_kind="tiktoken")
        self.assertIsNone(tokenizer.eos_token_id)
        self.assertEqual(tokenizer.decode(tokenizer.encode("x")), "x")

    def test_loads_tiny_tiktoken_model(self):
        try:
            import tiktoken  # noqa: F401
        except ImportError:
            self.skipTest("tiktoken 尚未安装")
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            pieces = [b"a", b"b", b"ab", b" ", b"c"]
            (root / "tiktoken.model").write_bytes(b"".join(
                base64.b64encode(piece) + b" " + str(rank).encode() + b"\n"
                for rank, piece in enumerate(pieces)
            ))
            (root / "tokenizer_config.json").write_text(json.dumps({
                "pretokenize_regex": r"(?s).+",
                "added_tokens_decoder": {"5": {"content": "<eos>", "special": True}},
                "eos_token": "<eos>",
            }), encoding="utf-8")
            tokenizer = load_tokenizer(root)
            self.assertEqual(tokenizer.encode("ab"), [2])
            self.assertEqual(tokenizer.encode("<eos>"), [5])
            self.assertEqual(tokenizer.decode([2, 5]), "ab<eos>")
            self.assertEqual(tokenizer.eos_token_id, 5)
            (root / "config.json").write_text(json.dumps({"text_config": {"vocab_size": 8}}))
            tokenizer = load_tokenizer(root)
            self.assertEqual(tokenizer.encode("<|reserved_token_7|>"), [7])
            for invalid in [-1, 8]:
                with self.assertRaises(ValueError):
                    tokenizer.decode([invalid])


if __name__ == "__main__":
    unittest.main()

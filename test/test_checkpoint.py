"""只在临时目录写入微型权重，无需下载模型。"""

import json
import sys
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from qwen4 import (
    DemoTokenizer, Qwen4Config, Qwen4ForCausalLM, Qwen4MoeConfig,
    Qwen4MoeForConditionalGeneration, Qwen4Runtime, load_checkpoint,
)


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(19)
        torch.set_num_threads(1)
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)

    def save(self, config, state, sharded=False):
        try:
            from safetensors.torch import save_file
        except ImportError:
            self.skipTest("需要 safetensors")
        (self.root / "config.json").write_text(json.dumps(config))
        if not sharded:
            save_file(state, self.root / "model.safetensors")
            return
        files = {}
        for index in range(2):
            name = f"part-{index}.safetensors"
            subset = {key: state[key] for key in list(state)[index::2]}
            save_file(subset, self.root / name)
            files.update(dict.fromkeys(subset, name))
        (self.root / "model.safetensors.index.json").write_text(json.dumps({"weight_map": files}))

    def test_native_text_and_draft_exact_roundtrip(self):
        config = Qwen4Config(vocab_size=32, d_model=32, num_layers=2)
        original = Qwen4ForCausalLM(config).eval()
        self.save(asdict(config), original.state_dict())
        loaded = load_checkpoint(self.root, require_weights=True)
        tokens = torch.tensor([[1, 3, 5, 8]])
        torch.testing.assert_close(loaded(tokens, run_mtp=True), original(tokens, run_mtp=True), rtol=0, atol=0)
        self.assertFalse(loaded.training)
        self.assertTrue(all(t.is_meta for t in load_checkpoint(self.root, device="meta").parameters()))

    def test_multimodal_shards_match_original_and_greedy(self):
        tokenizer = DemoTokenizer("测试图片")
        tokenizer.eos_token_id = None
        cfg = Qwen4MoeConfig.for_demo(tokenizer.vocab_size)
        model = Qwen4MoeForConditionalGeneration(cfg).eval()
        self.save(cfg, model.state_dict(), sharded=True)
        loaded = load_checkpoint(self.root, device="cpu")
        image = torch.rand(3, 32, 48)
        expected = Qwen4Runtime(model, tokenizer).generate_ids("测试", 7, image=image)
        runtime = Qwen4Runtime(loaded, tokenizer)
        self.assertEqual(runtime.generate_ids("测试", 7, image=image, use_mtp=True), expected)
        self.assertEqual(len(expected), 7)
        (self.root / "part-0.safetensors").rename(self.root / "missing")
        with self.assertRaisesRegex(FileNotFoundError, "part-0"):
            load_checkpoint(self.root)

    def test_config_only_allowed_explicitly_but_never_with_incomplete_shards(self):
        (self.root / "config.json").write_text('{"vocab_size": 12}')
        with self.assertRaisesRegex(FileNotFoundError, "safetensors"):
            load_checkpoint(self.root, require_weights=True)
        (self.root / "model-00001-of-00002.safetensors").touch()
        with self.assertRaisesRegex(FileNotFoundError, "index"):
            load_checkpoint(self.root)

    def test_misplaced_shard_key_and_duplicate_index_fail_before_loading(self):
        config = Qwen4Config(vocab_size=32, d_model=32, num_layers=2)
        model = Qwen4ForCausalLM(config)
        self.save(asdict(config), model.state_dict(), sharded=True)
        index = self.root / "model.safetensors.index.json"
        data = json.loads(index.read_text())
        data["weight_map"]["embed_tokens.weight"] = "part-1.safetensors"
        index.write_text(json.dumps(data))
        with self.assertRaisesRegex(ValueError, "索引不符"):
            load_checkpoint(self.root)
        index.write_text('{"weight_map":{"a":"1.safetensors","a":"2.safetensors"}}')
        with self.assertRaisesRegex(ValueError, "重复"):
            load_checkpoint(self.root)

    def test_qwen4_moe_model_type_does_not_block_native_checkpoint(self):
        config = Qwen4Config(vocab_size=32, d_model=32, num_layers=2)
        model = Qwen4ForCausalLM(config).eval()
        native_config = {"model_type": "qwen4_moe", **asdict(config)}
        self.save(native_config, model.state_dict())
        loaded = load_checkpoint(self.root, require_weights=True)
        tokens = torch.tensor([[1, 3, 5]])
        torch.testing.assert_close(loaded(tokens), model(tokens), rtol=0, atol=0)

    def test_transformers_named_weights_fail_clearly_before_materialization(self):
        config = Qwen4Config(vocab_size=32, d_model=32, num_layers=2)
        native = Qwen4ForCausalLM(config)
        self.save(asdict(config), {
            "model.language_model.embed_tokens.weight": native.embed_tokens.weight.detach().clone(),
        })
        for device in ("cpu", "meta"):
            with self.subTest(device=device), self.assertRaisesRegex(ValueError, "权重与自研模型的参数名不匹配"):
                load_checkpoint(self.root, device=device, require_weights=True)


if __name__ == "__main__":
    unittest.main()

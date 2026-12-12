"""使用缩小的官方架构和本地权重验证 Transformers 接口，不访问 Hub。"""

import importlib.util
import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from qwen4 import GenerationStats, Qwen4Runtime, load_checkpoint


class _Tokenizer:
    eos_token_id = None

    def encode(self, text):
        return [1, 2, 3, 4]

    def decode(self, ids):
        return " ".join(map(str, ids))


def _tiny_config():
    from transformers import Qwen4MoeConfig

    return Qwen4MoeConfig(
        text_config=dict(
            vocab_size=64, hidden_size=32, num_hidden_layers=2, num_attention_heads=4,
            num_key_value_heads=2, head_dim=8, layer_types=["linear_attention", "full_attention"],
            linear_key_head_dim=8, linear_value_head_dim=8, linear_num_key_heads=2,
            linear_num_value_heads=4, linear_conv_kernel_dim=3, hc_count=2, hc_lowrank=8,
            indexer_budget=8, indexer_compress_ratio=2, indexer_head_dim=8, indexer_n_heads=2,
            num_experts=4, num_experts_per_tok=2, moe_intermediate_size=16,
            shared_expert_intermediate_size=16, num_mtp_layers=1, eos_token_id=63, pad_token_id=0,
            ple_layer_ids=[1], ple_embed_dim=32, heads_per_ngram=2, ngram_vocab_size_base=23,
            make_ngram_vocab_size_divisible_by=16, split_ngram_parts=2,
            rope_parameters=dict(rope_type="default", rope_theta=10000.0,
                                 partial_rotary_factor=1.0, mrope_section=[2, 1, 1]),
        ),
        vision_config=dict(
            depth=1, hidden_size=32, num_heads=4, intermediate_size=48, out_hidden_size=32,
            patch_size=4, temporal_patch_size=2, spatial_merge_size=2, num_position_embeddings=16,
        ),
        image_token_id=58, video_token_id=59, vision_start_token_id=60, vision_end_token_id=61,
    )


def _official_state(model):
    from transformers.modeling_layers import MtpModel

    state = model.state_dict()
    embedding = "model.language_model.layers.0.ple.ple_embedding.ngram_embedding"
    for n, part in enumerate(state.pop(embedding + ".weight").chunk(2)):
        state[f"{embedding}.shard_{n}.weight"] = part.clone()
    layer = MtpModel(model, 1).layers[0]
    for module, prefix in (
        (layer.mtp_block, "layers.0"), (layer.enorm, "pre_fc_norm_embedding"),
        (layer.hnorm, "pre_fc_norm_hidden"), (layer.e_proj, "fc_embedding"),
        (layer.h_proj, "fc_hidden"), (layer.hyper_connection_mixer, "hyper_connection_mixer"),
    ):
        for name, value in module.state_dict().items():
            state[f"mtp.{prefix}.{name}"] = value
    return state


@unittest.skipUnless(importlib.util.find_spec("transformers"), "需要安装官方模型可选依赖")
class OfficialTests(unittest.TestCase):
    def setUp(self):
        from transformers import Qwen4MoeForConditionalGeneration

        torch.manual_seed(17)
        torch.set_num_threads(1)
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.model = Qwen4MoeForConditionalGeneration(_tiny_config()).eval()
        self.model.config.save_pretrained(self.root)
        self.state = _official_state(self.model)

    def test_meta_index_checks_mtp_and_ple_without_shards(self):
        index = self.root / "model.safetensors.index.json"
        files = dict.fromkeys(self.state, "part-1.safetensors")
        index.write_text(json.dumps({"weight_map": files}))
        skeleton = load_checkpoint(self.root, device="meta")
        self.assertTrue(all(p.is_meta for p in skeleton.parameters()))
        with self.assertRaises(FileNotFoundError):
            load_checkpoint(self.root, device="cpu")
        for key in ("mtp.fc_hidden.weight",
                    "model.language_model.layers.0.ple.ple_embedding.ngram_embedding.shard_1.weight"):
            with self.subTest(key=key):
                index.write_text(json.dumps({"weight_map": {k: v for k, v in files.items() if k != key}}))
                with self.assertRaisesRegex(ValueError, "缺少"):
                    load_checkpoint(self.root, device="meta")

    def test_real_official_format_and_mtp(self):
        from safetensors.torch import save_file

        names = {}
        for i in range(2):
            part = f"shard-{i}.safetensors"
            values = {k: self.state[k] for k in list(self.state)[i::2]}
            save_file(values, self.root / part, metadata={"format": "pt"})
            names.update(dict.fromkeys(values, part))
        index = {"metadata": {"total_size": sum(x.nbytes for x in self.state.values())}, "weight_map": names}
        (self.root / "model.safetensors.index.json").write_text(json.dumps(index))
        model = load_checkpoint(self.root, require_weights=True, device="cpu")
        torch.testing.assert_close(self.model.state_dict(), model.state_dict(), rtol=0, atol=0)
        runtime = Qwen4Runtime(model, _Tokenizer())
        stats = GenerationStats()
        expected = runtime.generate_ids("abc", 6)
        self.assertEqual(runtime.generate_ids("abc", 6, use_mtp=True, stats=stats), expected)
        self.assertEqual(stats.generated_tokens, len(expected))
        self.assertGreater(stats.drafted_tokens, 0)
        self.assertLessEqual(stats.accepted_tokens, stats.drafted_tokens)
        self.assertGreater(stats.model_calls, 1)
        image = torch.rand(3, 16, 16)
        expected = runtime.generate_ids("abc", 4, image=image)
        self.assertEqual(runtime.generate_ids("abc", 4, use_mtp=True, image=image), expected)


if __name__ == "__main__":
    unittest.main()

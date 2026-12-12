import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from qwen4 import Qwen4Config, Qwen4ForCausalLM, load_checkpoint
from qwen4.blocks.gated_deltanet import GatedDeltaNet
from qwen4.blocks.qsa import QwenSparseAttention
from qwen4.ops.rope import apply_partial_rope


class TutorialModelTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(42)

    def assert_model_device(self, model, expected):
        self.assertEqual({p.device.type for p in model.parameters()}, {expected})
        self.assertEqual({b.device.type for b in model.buffers()}, {expected})

    def test_tutorial_forward_and_backward(self):
        model = Qwen4ForCausalLM(Qwen4Config())
        attention = [type(layer.attn_block.sublayer) for layer in model.layers]
        self.assertEqual(attention, [GatedDeltaNet] * 3 + [QwenSparseAttention])
        tokens = torch.randint(0, 1024, (2, 40))
        logits, draft = model(tokens, run_mtp=True)
        self.assertEqual(logits.shape, (2, 40, 1024))
        self.assertEqual(draft.shape, (2, 1, 1024))
        self.assertTrue(torch.isfinite(logits).all() and torch.isfinite(draft).all())

        loss = F.cross_entropy(logits[:, :-1].flatten(0, 1), tokens[:, 1:].flatten())
        (loss + draft.square().mean()).backward()
        for param in (
            model.embed_tokens.weight,
            model.ngram_emb.table.weight,
            model.layers[0].attn_block.sublayer.w_alpha.weight,
            model.layers[-1].attn_block.sublayer.w_q.weight,
            model.layers[-1].moe_block.sublayer.router.weight,
            model.mtp.proj.weight,
            model.lm_head.weight,
        ):
            self.assertIsNotNone(param.grad)
            self.assertGreater(param.grad.abs().sum().item(), 0)
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))

    @torch.no_grad()
    def test_prefix_is_independent_of_future_tokens(self):
        model = Qwen4ForCausalLM(Qwen4Config()).eval()
        tokens = torch.randint(0, 1024, (2, 43))
        logits = model(tokens)
        for length in (1, 32, 35, 40):
            with self.subTest(length=length):
                prefix = model(tokens[:, :length])
                torch.testing.assert_close(prefix, logits[:, :length], rtol=1e-4, atol=1e-5)
        with self.assertRaises(ValueError):
            model(tokens[:, :0])

    def test_checkpoint_uses_directory_config_and_returns_only_the_model(self):
        data = dict(vocab_size=73, num_layers=2, layer_types=["full_attention", "linear_attention"])
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(FileNotFoundError):
                load_checkpoint(directory)
            path = Path(directory) / "config.json"
            path.write_text(json.dumps(data), encoding="utf-8")
            model = load_checkpoint(path.parent)
        self.assertIsInstance(model, Qwen4ForCausalLM)
        self.assertEqual(len(model.layers), 2)
        self.assertIsInstance(model.layers[0].attn_block.sublayer, QwenSparseAttention)
        self.assertEqual(model(torch.tensor([[0]])).shape, (1, 1, 73))

    def test_invalid_dimensions_are_rejected_at_configuration_time(self):
        for options in (
            dict(layer_types=["full_attention"]),
            dict(gdn_num_v_heads=7),
            dict(qsa_rope_dim=7),
            dict(top_k_experts=17),
            dict(qsa_block_size=0),
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                Qwen4Config(**options)

    def test_official_field_mapping_uses_default_device(self):
        # 用小尺寸验证官方字段的层号、哈希头和索引预算换算，避免测试依赖下载。
        text = {
            "vocab_size": 512, "hidden_size": 64, "num_hidden_layers": 2,
            "layer_types": ["linear_attention", "full_attention"], "rms_norm_eps": 1e-5,
            "linear_num_key_heads": 2, "linear_num_value_heads": 4,
            "linear_key_head_dim": 8, "linear_value_head_dim": 8, "linear_conv_kernel_dim": 3,
            "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 16,
            "rope_parameters": {"partial_rotary_factor": 0.25, "rope_theta": 10000000},
            "indexer_n_heads": 2, "indexer_head_dim": 8,
            "indexer_compress_ratio": 4, "indexer_budget": 64,
            "hc_count": 4, "hc_lowrank": 16, "num_experts": 4, "num_experts_per_tok": 2,
            "moe_intermediate_size": 32, "ple_layer_ids": [2], "ngram_size": 3,
            "ngram_vocab_size_base": 1024, "ple_embed_dim": 32, "heads_per_ngram": 4,
        }
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "config.json"
            path.write_text(json.dumps({"text_config": text, "vision_config": {}}))
            multimodal_config_model = load_checkpoint(folder)
            path.write_text(json.dumps(text))
            model = load_checkpoint(folder)
            self.assertEqual(model.cfg, Qwen4Config.from_json_file(path))

        self.assertEqual(model.cfg.qsa_top_k_blocks, 16)
        self.assertEqual(model.cfg.qsa_rope_dim, 4)
        self.assertEqual(model.cfg.ngram_layer_idx, 1)
        self.assertEqual(model.ngram_emb.table.weight.shape, (1024, 4))
        for candidate in (model, multimodal_config_model):
            self.assert_model_device(candidate, torch.empty(0).device.type)
        self.assertEqual(model(torch.tensor([[1]])).shape, (1, 1, 512))

    def test_explicit_meta_device_keeps_structure_only_forward_error(self):
        data = {
            "vocab_size": 32,
            "num_layers": 2,
            "layer_types": ["linear_attention", "full_attention"],
        }
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "config.json").write_text(json.dumps(data), encoding="utf-8")
            model = load_checkpoint(folder, device="meta")
        self.assert_model_device(model, "meta")
        with self.assertRaisesRegex(RuntimeError, "检查结构"):
            model(torch.tensor([[1]]))

    def test_device_default_follows_scope_and_explicit_device_overrides(self):
        cfg = Qwen4Config(vocab_size=32, d_model=32, num_layers=2)
        with tempfile.TemporaryDirectory() as folder:
            (Path(folder) / "config.json").write_text(json.dumps(vars(cfg)), encoding="utf-8")
            original_device = torch.empty(1).device.type
            with torch.device("meta"):
                self.assert_model_device(Qwen4ForCausalLM(cfg), "meta")
                self.assert_model_device(load_checkpoint(folder), "meta")
                for device in ("cpu", torch.device("cpu")):
                    self.assert_model_device(Qwen4ForCausalLM(cfg, device=device), "cpu")
                    self.assert_model_device(load_checkpoint(folder, device=device), "cpu")
                self.assertEqual(torch.empty(1).device.type, "meta")
            self.assertEqual(torch.empty(1).device.type, original_device)


class SparseAttentionTest(unittest.TestCase):
    def test_block_selection_and_partial_tail(self):
        # 两个样本对相同位置给出相反的块排序，暴露批量轴与块轴混用的问题。
        cfg = Qwen4Config(qsa_top_k_blocks=1, qsa_idx_heads=1, qsa_idx_dim=1)
        attention = QwenSparseAttention(cfg)
        with torch.no_grad():
            attention.idx_wq.weight.zero_()
            attention.idx_wq.weight[0, 0] = 1
            attention.idx_wk.weight.zero_()
            attention.idx_wk.weight[0, 1] = 1
        x = torch.ones(2, 11, cfg.d_model)
        x[0, :4, 1] = 3
        x[1, 4:8, 1] = 3
        visible = attention._build_sparse_mask(x)[:, 0]
        self.assertFalse(visible.triu(1).any())
        self.assertTrue(visible.diagonal(dim1=1, dim2=2).all())
        self.assertTrue(visible[:, 6, :7].all())
        self.assertEqual(visible[0, 10].nonzero().flatten().tolist(), [0, 1, 2, 3, 8, 9, 10])
        self.assertEqual(visible[1, 10].nonzero().flatten().tolist(), [4, 5, 6, 7, 8, 9, 10])

    def test_partial_rope_preserves_unrotated_coordinates_and_norm(self):
        x = torch.randn(2, 4, 17, 32)
        y = apply_partial_rope(x, 8)
        torch.testing.assert_close(y[..., 0, :], x[..., 0, :])
        torch.testing.assert_close(y[..., 8:], x[..., 8:])
        torch.testing.assert_close(y.norm(dim=-1), x.norm(dim=-1))


if __name__ == "__main__":
    unittest.main()

import sys
import unittest
from pathlib import Path

import torch
from torch import nn

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from qwen4.config import Qwen4Config
from qwen4.blocks.gated_deltanet import GatedDeltaNet
from qwen4.blocks.gated_residual import GatedResidualWrapper
from qwen4.blocks.moe import Qwen4MoE
from qwen4.blocks.ngram import Layer2NgramEmbedding
from qwen4.blocks.qsa import QwenSparseAttention


class BlockRegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(17)

    def test_moe_matches_explicit_topk_mixture(self):
        cfg = Qwen4Config(d_model=8, num_experts=3, top_k_experts=2, moe_ffn_dim=5)
        model, x = Qwen4MoE(cfg), torch.randn(2, 3, 8)
        flat = x.reshape(-1, 8)
        probs = model.router(flat).softmax(-1)
        weights, ids = probs.topk(cfg.top_k_experts, dim=-1)
        weights = weights / weights.sum(-1, keepdim=True)
        expected = model.shared_expert(flat)
        for row in range(flat.size(0)):
            expected[row] = expected[row] + sum(
                model.experts[int(ids[row, k])](flat[row:row + 1]).squeeze(0) * weights[row, k]
                for k in range(cfg.top_k_experts)
            )
        torch.testing.assert_close(model(x).reshape_as(expected), expected)

    def test_ngram_hashes_match_left_padded_token_loop(self):
        cfg = Qwen4Config()
        model = Layer2NgramEmbedding(cfg)
        for ids in (torch.tensor([[9]]), torch.tensor([[9, 4, 8, 2, 7]])):
            expected = []
            for t in range(ids.size(1)):
                tok = int(ids[0, t])
                prev = int(ids[0, t - 1]) if t else 0
                prev2 = int(ids[0, t - 2]) if t > 1 else 0
                h2 = ((prev * 131 + tok) * model.seeds_2g) % model.table_size
                h3 = ((prev2 * 17161 + prev * 131 + tok) * model.seeds_3g) % model.table_size
                emb = torch.cat((model.table(h2), model.table(h3))).reshape(1, -1)
                expected.append(model.proj(emb))
            torch.testing.assert_close(model(ids), torch.cat(expected).unsqueeze(0))

    def test_gated_residual_default_stream_writeback(self):
        cfg = Qwen4Config(d_model=8, num_streams=3, gr_rank=2)
        model = GatedResidualWrapper(cfg, nn.Identity())
        nn.init.zeros_(model.gate_up.weight)
        x = torch.randn(2, 4, cfg.num_streams, cfg.d_model)
        mixed = 0.5 * x.sum(dim=2)
        normed = mixed * torch.rsqrt(mixed.square().mean(-1, keepdim=True) + cfg.rms_norm_eps)
        torch.testing.assert_close(model(x), x + normed.unsqueeze(2))

    def test_gdn_is_causal(self):
        cfg = Qwen4Config()
        model = GatedDeltaNet(cfg).eval()
        x = torch.randn(1, 6, cfg.d_model)
        changed = x.clone()
        changed[:, 4:] += 3
        with torch.no_grad():
            y1, y2 = model(x), model(changed)
        torch.testing.assert_close(y1[:, :4], y2[:, :4])

    def test_qsa_near_ties_prefer_earlier_complete_blocks_at_cutoff(self):
        cfg = Qwen4Config(d_model=8, qsa_block_size=1, qsa_top_k_blocks=2, qsa_idx_dim=1, qsa_idx_heads=1)
        model = QwenSparseAttention(cfg)
        with torch.no_grad():
            model.idx_wq.weight.zero_()
            model.idx_wk.weight.zero_()
            model.idx_wq.weight[0, 0] = 1
            model.idx_wk.weight[0, 1] = 1
        x = torch.zeros(1, 5, cfg.d_model)
        x[0, :, 0] = 1
        x[0, :, 1] = torch.tensor([0.3, 0.3 + 1e-7, 0.3, 0.6, 0.1])
        mask = model._build_sparse_mask(x)[0, 0]
        self.assertEqual(mask[0].tolist(), [True, False, False, False, False])
        self.assertEqual(mask[-1].tolist(), [True, False, False, True, True])
        x[0, 1, 1] = 0.31
        self.assertEqual(model._build_sparse_mask(x)[0, 0, -1].tolist(), [False, True, False, True, True])


if __name__ == "__main__":
    unittest.main()

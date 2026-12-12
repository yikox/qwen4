import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch

from qwen4 import DemoTokenizer, Qwen4Cache, Qwen4Config, Qwen4ForCausalLM, Qwen4Runtime


def tiny_model(kernel=4):
    cfg = Qwen4Config(
        vocab_size=48, d_model=32, num_layers=2,
        layer_types=["linear_attention", "full_attention"],
        gdn_conv_kernel=kernel, qsa_block_size=2, qsa_top_k_blocks=1,
        ngram_layer_idx=1,
    )
    return Qwen4ForCausalLM(cfg).eval()


class CacheRegressionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(29)
        cls.model = tiny_model()

    def test_arbitrary_chunks_match_full_prefill_and_store_layer_state(self):
        tokens = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8, 9], [9, 8, 7, 6, 5, 4, 3, 2, 1]])
        cache = Qwen4Cache()
        with torch.inference_mode():
            expected = self.model(tokens)
            chunks = [tokens[:, :1], tokens[:, 1:4], tokens[:, 4:6], tokens[:, 6:]]
            actual = torch.cat([self.model(chunk, cache=cache) for chunk in chunks], dim=1)
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
        self.assertEqual(cache.seq_len, tokens.size(1))
        self.assertEqual(cache.batch_size, 2)
        self.assertIsNotNone(cache.gdn[0].state)
        for name in ("conv_q", "conv_k", "conv_v"):
            history = getattr(cache.gdn[0], name)
            self.assertIsNotNone(history)
            self.assertEqual(history.shape[1], self.model.cfg.gdn_conv_kernel - 1)
        self.assertEqual(cache.qsa[1].keys.shape[2], tokens.size(1))
        self.assertEqual(cache.qsa[1].values.shape[2], tokens.size(1))
        self.assertEqual(cache.qsa[1].block_keys.size(1), tokens.size(1) // 2)
        self.assertEqual(cache.qsa[1].tail_keys.size(1), tokens.size(1) % 2)
        torch.testing.assert_close(cache.ngram_history, tokens[:, -2:])
        with self.assertRaises(ValueError):
            self.model(tokens[:1, :1], cache=cache)

    def test_tokenwise_decode_matches_full_prefix_logits(self):
        model = tiny_model(kernel=1)
        tokens = torch.tensor([[1, 4, 2, 8, 5, 3, 7], [7, 3, 5, 8, 2, 4, 1]])
        cache = Qwen4Cache()
        pieces = []
        with torch.inference_mode():
            full = model(tokens)
            for pos in range(tokens.size(1)):
                pieces.append(model(tokens[:, pos:pos + 1], cache=cache))
        torch.testing.assert_close(torch.cat(pieces, dim=1), full, rtol=1e-4, atol=1e-5)
        self.assertEqual(cache.seq_len, tokens.size(1))
        self.assertIsNotNone(cache.gdn[0].state)
        for name in ("conv_q", "conv_k", "conv_v"):
            self.assertEqual(getattr(cache.gdn[0], name).shape[1], 0)

    def test_two_request_caches_can_be_interleaved(self):
        a = torch.tensor([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]])
        b = torch.tensor([[11, 12, 13, 14, 15], [16, 17, 18, 19, 20]])
        ca, cb = Qwen4Cache(), Qwen4Cache()
        with torch.inference_mode():
            full_a, full_b = self.model(a), self.model(b)
            a1 = self.model(a[:, :3], cache=ca)
            b1 = self.model(b[:, :2], cache=cb)
            a2 = self.model(a[:, 3:], cache=ca)
            b2 = self.model(b[:, 2:], cache=cb)
        torch.testing.assert_close(torch.cat((a1, a2), dim=1), full_a, rtol=1e-4, atol=1e-5)
        torch.testing.assert_close(torch.cat((b1, b2), dim=1), full_b, rtol=1e-4, atol=1e-5)
        self.assertEqual((ca.seq_len, cb.seq_len), (5, 5))
        self.assertIsNot(ca.gdn[0], cb.gdn[0])
        self.assertIsNot(ca.qsa[1], cb.qsa[1])

    def test_runtime_and_direct_forward_share_inference_cache(self):
        runtime = Qwen4Runtime(self.model, DemoTokenizer("示例"))
        tokens = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8, 9]])
        cache = Qwen4Cache()
        with torch.no_grad():
            expected = self.model(tokens)
        runtime.prefill(tokens[:, :5], cache)
        runtime.decode(tokens[:, 5:6], cache)
        # 缓冲区已有空位，直接调用模型时会原地追加到 Runtime 创建的推理张量。
        chunk = self.model(tokens[:, 6:8], cache=cache)
        self.assertFalse(chunk.requires_grad)
        torch.testing.assert_close(chunk, expected[:, 6:8], rtol=1e-4, atol=1e-5)
        last = runtime.decode(tokens[:, 8:], cache)
        torch.testing.assert_close(last, expected[:, -1], rtol=1e-4, atol=1e-5)
        self.assertEqual(cache.seq_len, tokens.size(1))


if __name__ == "__main__":
    unittest.main()

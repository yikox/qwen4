import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
from torch import nn

from qwen4 import (
    DemoTokenizer, Qwen4Cache, Qwen4Config, Qwen4ForCausalLM,
    Qwen4MoeConfig, Qwen4MoeForConditionalGeneration,
    Qwen4Runtime,
)
from qwen4.runtime import GenerationStats


class ScriptedTokenizer:
    def __init__(self, eos=None):
        self.eos_token_id = eos

    def encode(self, _):
        return [1, 2]

    def decode(self, ids):
        return " ".join(map(str, ids))


class ScriptedModel(nn.Module):
    """位置决定主模型预测，位置决定 MTP 草稿，便于固定接收与拒绝路径。"""

    def __init__(self, targets, drafts, vocab=12):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab, 4)
        self.targets = targets
        self.drafts = drafts
        self.calls = []

    def forward(self, input_ids, pixel_values=None, *, cache=None, last_logits_only=False, run_mtp=False):
        start = cache.seq_len
        self.calls.append((input_ids.clone(), start, pixel_values is not None, run_mtp))
        length = input_ids.size(1)
        cache.seq_len += length
        out_len = 1 if last_logits_only else length
        logits = torch.full((1, out_len, self.embed_tokens.num_embeddings), -100.0)
        for out_pos in range(out_len):
            absolute = start + (length - 1 if last_logits_only else out_pos)
            logits[:, out_pos, self.targets.get(absolute, 3)] = 100.0
        if not run_mtp:
            return logits
        draft_id = self.drafts.get(start + length - 1, 4)
        draft = torch.full_like(logits, -100.0)
        draft[:, -1, draft_id] = 100.0
        return logits, draft


class SpeculativeGenerationTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(91)

    def make_scripted(self, drafts=None, eos=None):
        # 提示词末尾在位置 1，依次预测 3、4、5 等。
        targets = {i: i + 2 for i in range(1, 10)}
        return Qwen4Runtime(ScriptedModel(targets, drafts or {1: 4}), ScriptedTokenizer(eos))

    def test_controlled_full_acceptance_and_stats(self):
        runtime = self.make_scripted({1: 4, 3: 6, 5: 8})
        stats = GenerationStats()
        self.assertEqual(runtime.generate("p", 5, use_mtp=True, stats=stats), "3 4 5 6 7")
        self.assertEqual(stats.generated_tokens, 5)
        self.assertEqual(stats.drafted_tokens, 2)
        self.assertEqual(stats.accepted_tokens, 2)
        self.assertEqual(stats.acceptance_rate, 1.0)
        self.assertEqual(stats.model_calls, 3)

    def test_rejection_commits_corrected_pair_without_redrafting(self):
        runtime = self.make_scripted({1: 9, 3: 6})
        stats = GenerationStats()
        self.assertEqual(runtime.generate("p", 5, use_mtp=True, stats=stats), "3 4 5 6 7")
        self.assertEqual(stats.accepted_tokens, 1)
        self.assertEqual(stats.drafted_tokens, 2)
        self.assertEqual(runtime.model.calls[2][0].tolist(), [[3, 4]])
        self.assertEqual(runtime.model.calls[2][1], 2)

    def test_partial_acceptance_and_last_step_avoids_speculation(self):
        runtime = self.make_scripted({1: 4, 3: 9, 4: 6})
        stats = GenerationStats()
        self.assertEqual(runtime.generate("p", 5, use_mtp=True, stats=stats), "3 4 5 6 7")
        self.assertEqual(stats.drafted_tokens, 2)
        self.assertEqual(stats.accepted_tokens, 1)
        limited = self.make_scripted({1: 9})
        self.assertEqual(limited.generate("p", 2, use_mtp=True), "3 4")
        self.assertEqual(len(limited.model.calls), 2)

    def test_accepts_eos_and_multiple_eos_ids_stop_without_emitting(self):
        accepted = self.make_scripted({1: 6}, eos=[6, 7])
        accepted.model.targets[2] = 6
        stats = GenerationStats()
        self.assertEqual(accepted.generate("p", 5, use_mtp=True, stats=stats), "3")
        self.assertEqual(stats.accepted_tokens, 1)
        self.assertEqual(stats.generated_tokens, 1)
        rejected = self.make_scripted({1: 7}, eos=[6, 7])
        self.assertEqual(rejected.generate("p", 3, use_mtp=True), "3 4 5")

    def test_all_rejected_and_every_length_still_matches_greedy(self):
        for length in range(9):
            with self.subTest(length=length):
                runtime = self.make_scripted({i: 0 for i in range(12)})
                stats = GenerationStats()
                ids = runtime.generate_ids("p", length, use_mtp=True, stats=stats)
                self.assertEqual(ids, runtime.generate_ids("p", length))
                self.assertEqual(stats.generated_tokens, length)
                self.assertEqual(stats.accepted_tokens, 0)
                self.assertLessEqual(stats.model_calls, length)
                if length > 2:
                    self.assertGreater(stats.drafted_tokens, 0)

    def test_eos_from_main_prediction_and_stats_reset(self):
        runtime = self.make_scripted({1: 4}, eos=[3, 4])
        stats = GenerationStats(8, 7, 6, 5)
        self.assertEqual(runtime.generate("p", 4, use_mtp=True, stats=stats), "")
        self.assertEqual((stats.generated_tokens, stats.drafted_tokens, stats.accepted_tokens), (0, 0, 0))

    def test_real_small_model_matches_greedy_with_no_eos(self):
        tokenizer = DemoTokenizer("abcdefgh")
        tokenizer.eos_token_id = None
        cfg = Qwen4Config(
            vocab_size=tokenizer.vocab_size, d_model=32, num_layers=2,
            layer_types=["linear_attention", "full_attention"], ngram_layer_idx=None,
            qsa_block_size=2, qsa_top_k_blocks=1,
        )
        runtime = Qwen4Runtime(Qwen4ForCausalLM(cfg).eval(), tokenizer)
        expected = runtime.generate("ab", 6)
        stats = GenerationStats()
        self.assertEqual(runtime.generate("ab", 6, use_mtp=True, stats=stats), expected)
        self.assertEqual(stats.generated_tokens, 6)

    def test_image_prefills_once_for_speculative_decode(self):
        tokenizer = DemoTokenizer("abcdefgh")
        cfg = Qwen4MoeConfig.for_demo(text_vocab_size=tokenizer.vocab_size)
        model = Qwen4MoeForConditionalGeneration(cfg).eval()
        runtime = Qwen4Runtime(model, tokenizer)
        image_calls = []
        hook = model.visual.register_forward_hook(lambda *_: image_calls.append(1))
        try:
            runtime.generate("ab", 4, image=torch.rand(3, 32, 32), use_mtp=True)
        finally:
            hook.remove()
        self.assertEqual(image_calls, [1])

    def test_cache_rollback_restores_gdn_qsa_and_ngram_state_across_block_tail(self):
        cfg = Qwen4Config(
            vocab_size=32, d_model=32, num_layers=2,
            layer_types=["linear_attention", "full_attention"], ngram_layer_idx=0,
            qsa_block_size=2, qsa_top_k_blocks=1,
        )
        model = Qwen4ForCausalLM(cfg).eval()
        cache = Qwen4Cache()
        prefix = torch.tensor([[1, 2, 3]])
        model(prefix, cache=cache)
        point = cache.checkpoint()
        old_ngram = cache.ngram_history
        old_gdn = tuple(getattr(cache.gdn[0], name) for name in ("state", "conv_q", "conv_k", "conv_v"))
        qsa = cache.qsa[1]
        old_tail = qsa.tail_keys
        old_qsa_len = qsa.length
        model(torch.tensor([[4, 5]]), cache=cache)
        self.assertNotEqual(qsa.length, old_qsa_len)
        cache.rollback(point)
        self.assertEqual(cache.seq_len, 3)
        self.assertIs(cache.ngram_history, old_ngram)
        self.assertIs(qsa.tail_keys, old_tail)
        self.assertEqual(qsa.length, old_qsa_len)
        for name, value in zip(("state", "conv_q", "conv_k", "conv_v"), old_gdn):
            self.assertIs(getattr(cache.gdn[0], name), value)
        self.assertEqual(cache.gdn[0].conv_q.size(1), cfg.gdn_conv_kernel - 1)


if __name__ == "__main__":
    unittest.main()

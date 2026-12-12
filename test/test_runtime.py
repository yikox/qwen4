import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch
from torch import nn

from qwen4 import DemoTokenizer, Qwen4Cache, Qwen4Config, Qwen4ForCausalLM, Qwen4Runtime


class TinyTokenizer:
    eos_token_id = None

    def __init__(self, prompt_ids=(1, 2)):
        self.prompt_ids = list(prompt_ids)

    def encode(self, text):
        return list(self.prompt_ids)

    def decode(self, ids):
        return " ".join(map(str, ids))


class ControlledModel(nn.Module):
    """用固定预测记录实际送入模型的新增 token 与缓存位置。"""

    def __init__(self, predictions, vocab_size=8):
        super().__init__()
        self.embed_tokens = nn.Embedding(vocab_size, 4)
        self.predictions = list(predictions)
        self.calls = []
        self.projection_lengths = []

    def forward(self, input_ids, cache=None, last_logits_only=False):
        before = cache.seq_len
        self.calls.append((input_ids.detach().clone(), before, cache))
        cache.seq_len += input_ids.size(1)
        length = 1 if last_logits_only else input_ids.size(1)
        self.projection_lengths.append(length)
        logits = torch.full((input_ids.size(0), length, self.embed_tokens.num_embeddings), -1.0)
        token = self.predictions[len(self.calls) - 1]
        logits[:, -1, token] = 1.0
        return logits


class RuntimeCacheTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(17)

    def test_prefill_decode_and_greedy_sample(self):
        runtime = Qwen4Runtime(ControlledModel([3, 4]), TinyTokenizer())
        cache = Qwen4Cache()
        logits = runtime.prefill(torch.tensor([[1, 2]]), cache)
        self.assertEqual(logits.shape, (1, 8))
        self.assertEqual(cache.seq_len, 2)
        self.assertEqual(runtime.sample(logits).tolist(), [[3]])
        logits = runtime.decode(torch.tensor([[3]]), cache)
        self.assertEqual(logits.shape, (1, 8))
        self.assertEqual(runtime.sample(logits).tolist(), [[4]])
        self.assertEqual(cache.seq_len, 3)

    def test_prefill_requires_empty_cache_and_decode_requires_prompt(self):
        runtime = Qwen4Runtime(ControlledModel([3, 4]), TinyTokenizer())
        cache = Qwen4Cache()
        with self.assertRaises(ValueError):
            runtime.decode(torch.tensor([[3]]), cache)
        runtime.prefill(torch.tensor([[1, 2]]), cache)
        with self.assertRaises(ValueError):
            runtime.prefill(torch.tensor([[1]]), cache)
        with self.assertRaises(ValueError):
            runtime.decode(torch.tensor([[3, 4]]), cache)

    def test_generate_feeds_only_unprocessed_tokens_and_stops_at_eos(self):
        tokenizer = TinyTokenizer()
        tokenizer.eos_token_id = [5, 6]
        model = ControlledModel([3, 4, 5, 7])
        self.assertEqual(Qwen4Runtime(model, tokenizer).generate("prompt", 5), "3 4")
        self.assertEqual([x.tolist() for x, _, _ in model.calls], [[[1, 2]], [[3]], [[4]]])
        self.assertEqual([pos for _, pos, _ in model.calls], [0, 2, 3])
        self.assertEqual(model.projection_lengths, [1, 1, 1])
        self.assertFalse(model.training)

    def test_eos_and_generation_limit_do_not_run_an_extra_forward(self):
        tokenizer = TinyTokenizer()
        tokenizer.eos_token_id = [6, 7]
        eos_model = ControlledModel([7, 3])
        self.assertEqual(Qwen4Runtime(eos_model, tokenizer).generate("prompt", 4), "")
        self.assertEqual(len(eos_model.calls), 1)
        limited = ControlledModel([3, 4, 5])
        self.assertEqual(Qwen4Runtime(limited, TinyTokenizer()).generate("prompt", 2), "3 4")
        self.assertEqual(len(limited.calls), 2)

    def test_repeated_generate_uses_independent_cache(self):
        model = ControlledModel([3, 4, 5, 6])
        runtime = Qwen4Runtime(model, TinyTokenizer())
        self.assertEqual(runtime.generate("prompt", 2), "3 4")
        first_cache = model.calls[0][2]
        self.assertEqual(runtime.generate("prompt", 2), "5 6")
        self.assertIsNot(first_cache, model.calls[2][2])
        self.assertEqual([pos for _, pos, _ in model.calls], [0, 2, 0, 2])

    def test_demo_tokenizer_round_trip_and_eos(self):
        tokenizer = DemoTokenizer("你好，你好！")
        self.assertEqual(tokenizer.vocab_size, 5)
        self.assertEqual(tokenizer.decode(tokenizer.encode("你好，你好！")), "你好，你好！")
        with self.assertRaises(ValueError):
            tokenizer.encode("陌")
        model = ControlledModel([2, 4, 0, 1], vocab_size=tokenizer.vocab_size)
        self.assertEqual(Qwen4Runtime(model, tokenizer).generate("你"), "好！")
        self.assertEqual(len(model.calls), 3)

    def test_zero_steps_invalid_input_and_meta_model(self):
        model = ControlledModel([3])
        runtime = Qwen4Runtime(model, TinyTokenizer())
        self.assertEqual(runtime.generate("prompt", max_new_tokens=0), "")
        self.assertEqual(model.calls, [])
        with self.assertRaises(ValueError):
            runtime.generate("prompt", max_new_tokens=-1)
        with self.assertRaises(ValueError):
            Qwen4Runtime(ControlledModel([3]), TinyTokenizer(())).generate("prompt")
        with self.assertRaises(ValueError):
            Qwen4Runtime(ControlledModel([3]), TinyTokenizer((1, 8))).generate("prompt")
        with self.assertRaises(ValueError):
            Qwen4Runtime(ControlledModel([3]), TinyTokenizer((-1,))).generate("prompt")
        with self.assertRaises(RuntimeError):
            Qwen4Runtime(Qwen4ForCausalLM(Qwen4Config(), device="meta"), TinyTokenizer()).generate("prompt", 1)

    def test_real_model_matches_two_manual_greedy_steps(self):
        cfg = Qwen4Config(
            vocab_size=32, d_model=32, num_layers=2,
            layer_types=["linear_attention", "full_attention"], ngram_layer_idx=None,
        )
        model = Qwen4ForCausalLM(cfg)
        tokens, expected = [1, 2], []
        with torch.inference_mode():
            for _ in range(2):
                token = int(model(torch.tensor([tokens]))[0, -1].argmax())
                tokens.append(token)
                expected.append(token)
        self.assertEqual(Qwen4Runtime(model, TinyTokenizer()).generate("prompt", 2), " ".join(map(str, expected)))

    def test_prefill_projects_only_the_last_position(self):
        cfg = Qwen4Config(vocab_size=32, d_model=32, num_layers=1, ngram_layer_idx=None)
        model = Qwen4ForCausalLM(cfg)
        projected_shapes = []
        hook = model.lm_head.register_forward_hook(lambda _module, inputs, _output: projected_shapes.append(inputs[0].shape))
        try:
            logits = Qwen4Runtime(model, TinyTokenizer()).prefill(torch.tensor([[1, 2, 3, 4]]), Qwen4Cache())
        finally:
            hook.remove()
        self.assertEqual(logits.shape, (1, cfg.vocab_size))
        self.assertEqual(projected_shapes, [torch.Size((1, 1, cfg.d_model))])

    def test_prepare_inputs_text_only_returns_no_pixels_and_keeps_cache_decode(self):
        tokenizer = DemoTokenizer("你好")
        cfg = Qwen4Config(
            vocab_size=tokenizer.vocab_size, d_model=32, num_layers=1,
            layer_types=["linear_attention"], ngram_layer_idx=None,
        )
        runtime = Qwen4Runtime(Qwen4ForCausalLM(cfg), tokenizer)
        input_ids, pixel_values = runtime.prepare_inputs("你好")
        self.assertEqual(input_ids.tolist(), [tokenizer.encode("你好")])
        self.assertEqual(input_ids.dtype, torch.long)
        self.assertIsNone(pixel_values)
        cache = Qwen4Cache()
        logits = runtime.prefill(input_ids, cache)
        runtime.decode(runtime.sample(logits), cache)
        self.assertEqual(cache.seq_len, input_ids.size(1) + 1)


if __name__ == "__main__":
    unittest.main()

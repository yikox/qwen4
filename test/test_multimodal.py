import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from qwen4 import (
    DemoTokenizer,
    Qwen4Cache,
    Qwen4ImageProcessor,
    Qwen4MoeConfig,
    Qwen4MoeForConditionalGeneration,
    Qwen4Runtime,
    load_checkpoint,
)


class MultimodalRuntimeTest(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        torch.manual_seed(23)
        self.tokenizer = DemoTokenizer("abcdefghijklmnop")
        self.cfg = Qwen4MoeConfig.for_demo(text_vocab_size=self.tokenizer.vocab_size)
        self.model = Qwen4MoeForConditionalGeneration(self.cfg).eval()
        self.runtime = Qwen4Runtime(self.model, self.tokenizer)
        self.ids = torch.tensor([self.tokenizer.encode("ab")])
        self.image = torch.rand(3, 32, 32)
        self.processor = Qwen4ImageProcessor(self.cfg.vision_config)

    def test_image_changes_text_logits_and_text_only_path_matches(self):
        with torch.inference_mode():
            plain = self.model(self.ids)
            text = self.model.language_model(self.ids)
            torch.testing.assert_close(plain, text)
            image_a = self.model(self.ids, pixel_values=self.processor(self.image))
            other = torch.flip(self.image, dims=(-1,))
            image_b = self.model(self.ids, pixel_values=self.processor(other))
        self.assertFalse(torch.allclose(image_a[:, -1], image_b[:, -1]))
        patch_span = self.cfg.vision_config.patch_size * self.cfg.vision_config.spatial_merge_size
        image_tokens = 32 * 32 // (patch_span * patch_span)
        self.assertEqual(image_a.shape[1], self.ids.shape[1] + image_tokens + 2)

    @torch.inference_mode()
    def test_explicit_image_tokens_match_automatic_prefix(self):
        pixels = self.processor(self.image)
        cfg = self.cfg
        # 示例中的 32×32 图片合并为四个视觉位置。
        prefix = [cfg.vision_start_token_id, *([cfg.image_token_id] * 4), cfg.vision_end_token_id]
        prepared = torch.cat((self.ids.new_tensor([prefix]), self.ids), dim=1)
        expected = self.model(self.ids, pixel_values=pixels)
        torch.testing.assert_close(self.model(prepared, pixel_values=pixels), expected)

        with self.assertRaisesRegex(ValueError, "图像占位"):
            self.model(prepared[:, 2:], pixel_values=pixels)
        split = prepared.clone()
        split[:, 2], split[:, -1] = self.ids[0, -1], cfg.image_token_id
        with self.assertRaisesRegex(ValueError, "图像占位"):
            self.model(split, pixel_values=pixels)

    def test_prefill_decode_matches_full_recompute_and_vision_runs_once_per_request(self):
        calls = []
        hook = self.model.visual.register_forward_hook(lambda *_: calls.append(1))
        cache = Qwen4Cache()
        prepared_ids, pixels = self.runtime.prepare_inputs("ab", image=self.image)
        first = self.runtime.prefill(prepared_ids, cache, pixel_values=pixels)
        base_len = self.ids.size(1) + 32 * 32 // (
            self.cfg.vision_config.patch_size * self.cfg.vision_config.spatial_merge_size
        ) ** 2 + 2
        self.assertEqual(cache.seq_len, base_len)
        self.assertEqual(len(calls), 1)
        token1 = self.runtime.sample(first)
        second = self.runtime.decode(token1, cache)
        token2 = self.runtime.sample(second)
        third = self.runtime.decode(token2, cache)
        self.assertEqual(cache.seq_len, base_len + 2)
        self.assertEqual(len(calls), 1)
        hook.remove()

        with torch.inference_mode():
            full1 = self.model(prepared_ids, pixel_values=pixels)
            ids1 = torch.cat((prepared_ids, token1), dim=1)
            full2 = self.model(ids1, pixel_values=pixels)
            ids2 = torch.cat((ids1, token2), dim=1)
            full3 = self.model(ids2, pixel_values=pixels)
        torch.testing.assert_close(first, full1[:, -1])
        torch.testing.assert_close(second, full2[:, -1])
        torch.testing.assert_close(third, full3[:, -1])

        other_cache = Qwen4Cache()
        other_ids, other_pixels = self.runtime.prepare_inputs("ab", image=torch.flip(self.image, dims=(-2,)))
        self.runtime.prefill(other_ids, other_cache, pixel_values=other_pixels)
        self.assertEqual(cache.seq_len, base_len + 2)
        self.assertEqual(other_cache.seq_len, base_len)
        self.assertIsNot(cache, other_cache)

    def test_image_path_receives_finite_nonzero_gradients(self):
        input_ids, pixels = self.runtime.prepare_inputs("ab", image=self.image)
        logits = self.model(input_ids, pixel_values=pixels)
        logits[:, -1].square().mean().backward()
        params = [
            self.model.visual.patch_embed.weight,
            self.model.visual.merger.fc2.weight,
            *(merger.fc2.weight for merger in self.model.visual.deepstack_mergers),
        ]
        for param in params:
            self.assertIsNotNone(param.grad)
            self.assertTrue(torch.isfinite(param.grad).all())
            self.assertGreater(param.grad.abs().sum().item(), 0)

    def test_generate_smoke_and_cache_image_restrictions(self):
        self.assertIsInstance(self.runtime.generate("ab", max_new_tokens=3, image=self.image), str)
        cache = Qwen4Cache()
        input_ids, pixels = self.runtime.prepare_inputs("ab", image=self.image)
        self.runtime.prefill(input_ids, cache, pixel_values=pixels)
        with self.assertRaises(ValueError):
            self.runtime.prefill(input_ids, cache, pixel_values=pixels)
        with self.assertRaises(ValueError):
            self.model(input_ids, pixel_values=pixels, cache=cache)

        text_cfg = Qwen4MoeConfig.for_demo(text_vocab_size=self.tokenizer.vocab_size)
        text_cfg.language_model_only = True
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "config.json"
            path.write_text(json.dumps(text_cfg), encoding="utf-8")
            text_model = load_checkpoint(folder)
        text_runtime = Qwen4Runtime(text_model, self.tokenizer)
        with self.assertRaises(ValueError):
            text_runtime.prepare_inputs("ab", image=self.image)
        with self.assertRaises(ValueError):
            text_runtime.prefill(input_ids, Qwen4Cache(), pixel_values=pixels)
        with self.assertRaisesRegex(ValueError, "pixel_values"):
            self.runtime.prefill(input_ids, Qwen4Cache(), pixel_values=self.image)

    def test_prepare_inputs_processes_once_before_prefill(self):
        with (
            patch.object(self.tokenizer, "encode", wraps=self.tokenizer.encode) as encode,
            patch.object(self.runtime, "image_processor", wraps=self.runtime.image_processor) as process,
            patch.object(self.model.visual, "forward", wraps=self.model.visual.forward) as visual,
        ):
            input_ids, pixels = self.runtime.prepare_inputs("ab", image=self.image)
            torch.testing.assert_close(input_ids, self.ids)
            torch.testing.assert_close(pixels, self.processor(self.image))
            encode.assert_called_once_with("ab")
            process.assert_called_once_with(self.image)
            visual.assert_not_called()

            cache = Qwen4Cache()
            logits = self.runtime.prefill(input_ids, cache, pixel_values=pixels)
            self.runtime.decode(self.runtime.sample(logits), cache)
            encode.assert_called_once()
            process.assert_called_once()
            visual.assert_called_once_with(pixels)

    def test_loader_selects_model_from_config_and_supports_meta(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "config.json"
            path.write_text(json.dumps(self.cfg), encoding="utf-8")
            multimodal = load_checkpoint(folder, device="meta")
            self.assertIsInstance(multimodal, Qwen4MoeForConditionalGeneration)
            self.assertTrue(all(p.is_meta for p in multimodal.parameters()))
            self.assertTrue(all(b.is_meta for b in multimodal.buffers()))

            text_cfg = Qwen4MoeConfig.for_demo(text_vocab_size=self.tokenizer.vocab_size)
            text_cfg.language_model_only = True
            path.write_text(json.dumps(text_cfg), encoding="utf-8")
            text_model = load_checkpoint(folder, device=torch.device("meta"))
            self.assertNotIsInstance(text_model, Qwen4MoeForConditionalGeneration)
            self.assertTrue(all(p.is_meta for p in text_model.parameters()))
            self.assertTrue(all(b.is_meta for b in text_model.buffers()))


if __name__ == "__main__":
    unittest.main()

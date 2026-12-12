import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import torch

from qwen4.config import Qwen4MoeVisionConfig
from qwen4.model.vision import Qwen4VisionModel


def vision_config(**updates):
    values = dict(
        depth=3, hidden_size=16, num_heads=4, intermediate_size=24,
        hidden_act="gelu", in_channels=3, patch_size=2,
        temporal_patch_size=2, spatial_merge_size=2,
        num_position_embeddings=4, out_hidden_size=12,
        deepstack_visual_indexes=[2, 0],
    )
    values.update(updates)
    return Qwen4MoeVisionConfig(values)


class Qwen4VisionModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        torch.manual_seed(23)

    def test_non_square_image_shapes_deepstack_and_gradients(self):
        model = Qwen4VisionModel(vision_config())
        pixels = torch.randn(2, 3, 12, 20, requires_grad=True)
        merged, deepstack = model(pixels)
        self.assertEqual(merged.shape, (2, 15, 12))
        self.assertEqual(len(deepstack), 2)
        self.assertEqual([item.shape for item in deepstack], [merged.shape, merged.shape])
        (merged.sum() + sum(item.sum() for item in deepstack)).backward()
        self.assertIsNotNone(pixels.grad)
        self.assertIsNotNone(model.patch_embed.weight.grad)
        self.assertIsNot(model.deepstack_mergers[0], model.deepstack_mergers[1])

    def test_merge_groups_follow_two_dimensional_adjacency(self):
        grid = torch.arange(16).reshape(1, 4, 4, 1)
        merged = Qwen4VisionModel._merge_grid(grid, 2)
        expected = torch.tensor([[[0, 1, 4, 5], [2, 3, 6, 7],
                                  [8, 9, 12, 13], [10, 11, 14, 15]]])
        torch.testing.assert_close(merged, expected)

    def test_invalid_image_shape_channels_and_config(self):
        model = Qwen4VisionModel(vision_config())
        with self.assertRaises(ValueError):
            model(torch.randn(1, 3, 10, 12))
        with self.assertRaises(ValueError):
            model(torch.randn(1, 1, 12, 12))
        with self.assertRaises(ValueError):
            Qwen4VisionModel(vision_config(hidden_size=15))
        with self.assertRaises(ValueError):
            Qwen4VisionModel(vision_config(deepstack_visual_indexes=[3]))

    def test_supported_activations_and_meta_construction(self):
        for activation in ("gelu", "gelu_pytorch_tanh", "silu", "quick_gelu"):
            model = Qwen4VisionModel(vision_config(depth=1, hidden_act=activation, deepstack_visual_indexes=[]))
            merged, deepstack = model(torch.randn(1, 3, 8, 8))
            self.assertEqual(merged.shape, (1, 4, 12))
            self.assertEqual(deepstack, ())
        with torch.device("meta"):
            model = Qwen4VisionModel(vision_config())
        self.assertEqual(model.patch_embed.weight.device.type, "meta")


if __name__ == "__main__":
    unittest.main()

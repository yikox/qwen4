import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from qwen4.config import Qwen4MoeVisionConfig
from qwen4.image_processor import Qwen4ImageProcessor


class Qwen4ImageProcessorTest(unittest.TestCase):
    def setUp(self):
        self.processor = Qwen4ImageProcessor(Qwen4MoeVisionConfig(
            patch_size=4,
            spatial_merge_size=2,
            num_position_embeddings=64,
            in_channels=3,
        ))

    def assert_image_shape_valid(self, image):
        unit = self.processor.patch_size * self.processor.spatial_merge_size
        self.assertEqual(image.dtype, torch.float32)
        self.assertEqual(image.ndim, 4)
        self.assertEqual(image.shape[:2], (1, 3))
        self.assertEqual(image.shape[-2] % unit, 0)
        self.assertEqual(image.shape[-1] % unit, 0)
        patches = (image.shape[-2] // self.processor.patch_size) * (
            image.shape[-1] // self.processor.patch_size
        )
        self.assertLessEqual(patches, self.processor.num_position_embeddings)
        self.assertGreaterEqual(image.min().item(), -1)
        self.assertLessEqual(image.max().item(), 1)

    def test_uint8_and_float_tensor_inputs(self):
        uint8_image = torch.full((3, 11, 19), 255, dtype=torch.uint8)
        result = self.processor(uint8_image)
        self.assert_image_shape_valid(result)
        self.assertTrue(torch.equal(result, torch.ones_like(result)))

        float_image = torch.zeros(3, 11, 19)
        result = self.processor(float_image)
        self.assert_image_shape_valid(result)
        self.assertTrue(torch.equal(result, -torch.ones_like(result)))

    def test_non_square_preserves_aspect_ratio_approximately(self):
        result = self.processor(torch.rand(3, 17, 29))
        self.assert_image_shape_valid(result)
        self.assertAlmostEqual(result.shape[-2] / result.shape[-1], 17 / 29, delta=0.15)

    def test_extreme_aspect_ratio_respects_position_limit(self):
        result = self.processor(torch.rand(3, 1, 10000))
        self.assert_image_shape_valid(result)

    def test_invalid_tensor_inputs_have_clear_errors(self):
        with self.assertRaisesRegex(ValueError, r"\[C,H,W\]"):
            self.processor(torch.zeros(3, 4))
        with self.assertRaisesRegex(ValueError, "通道数"):
            self.processor(torch.zeros(1, 8, 8))
        with self.assertRaisesRegex(ValueError, r"\[0,1\]"):
            self.processor(torch.full((3, 8, 8), 1.5))
        with self.assertRaisesRegex(ValueError, "有限值"):
            self.processor(torch.full((3, 8, 8), float("nan")))
        with self.assertRaisesRegex(ValueError, "只支持"):
            self.processor(torch.ones((3, 8, 8), dtype=torch.int16))
        with self.assertRaisesRegex(TypeError, "本地路径"):
            self.processor(object())

    @unittest.skipUnless(importlib.util.find_spec("PIL"), "需要 Pillow 才能测试图像文件")
    def test_local_grayscale_file_and_pil_object(self):
        from PIL import Image

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "gray.png"
            Image.new("L", (19, 11), color=128).save(path)
            file_result = self.processor(path)
            with Image.open(path) as image:
                pil_result = self.processor(image)
        self.assert_image_shape_valid(file_result)
        self.assertTrue(torch.equal(file_result, pil_result))

    @unittest.skipUnless(importlib.util.find_spec("PIL"), "需要 Pillow 才能测试 EXIF 朝向")
    def test_local_file_applies_exif_orientation(self):
        from PIL import Image

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "oriented.jpg"
            image = Image.new("RGB", (24, 8), color=(20, 40, 60))
            exif = image.getexif()
            exif[274] = 6
            image.save(path, exif=exif)
            result = self.processor(path)
        self.assert_image_shape_valid(result)
        self.assertGreater(result.shape[-2], result.shape[-1])


if __name__ == "__main__":
    unittest.main()

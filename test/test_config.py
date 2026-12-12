import json
import tempfile
import unittest
from pathlib import Path

from config import Qwen4MoeConfig, Qwen4MoeTextConfig, Qwen4MoeVisionConfig


class Qwen4MoeConfigTest(unittest.TestCase):
    def test_loads_nested_configs_and_preserves_values(self):
        raw = {
            "model_type": "qwen4_moe",
            "extra": None,
            "text_config": {
                "hidden_size": 64,
                "rope_parameters": {"rope_theta": 10000, "extra": None},
                "mtp": {"hybrid": True},
                "unknown": "kept",
            },
            "vision_config": {"depth": 2, "custom": None},
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            path.write_text(json.dumps(raw), encoding="utf-8")
            config = Qwen4MoeConfig.from_json_file(str(path))

        self.assertIsInstance(config, Qwen4MoeConfig)
        self.assertEqual(config, raw)
        self.assertEqual(config.model_type, config["model_type"])
        self.assertIsNone(config.extra)
        self.assertIsInstance(config.text_config, Qwen4MoeTextConfig)
        self.assertIsInstance(config.vision_config, Qwen4MoeVisionConfig)
        self.assertEqual(config.text_config.hidden_size, config["text_config"]["hidden_size"])
        self.assertEqual(config.text_config.unknown, "kept")
        self.assertIsNone(config.vision_config.custom)
        self.assertEqual(config.text_config.rope_parameters.rope_theta, 10000)
        self.assertIsNone(config.text_config.rope_parameters["extra"])
        self.assertTrue(config.text_config.mtp.hybrid)

    def test_text_config_can_be_constructed_independently(self):
        text = Qwen4MoeTextConfig(hidden_size=32, mtp={"num_hidden_layers": 1})
        self.assertEqual(text.hidden_size, text["hidden_size"])
        self.assertEqual(text.mtp.num_hidden_layers, text["mtp"]["num_hidden_layers"])
        with self.assertRaises(AttributeError):
            _ = text.missing

    def test_attribute_and_key_writes_share_the_same_config(self):
        config = Qwen4MoeConfig(text_config={"hidden_size": 32})
        config.text_config.hidden_size = 64
        self.assertEqual(config["text_config"]["hidden_size"], 64)
        config["text_config"] = {"hidden_size": 128}
        self.assertIsInstance(config.text_config, Qwen4MoeTextConfig)
        self.assertEqual(config.text_config.hidden_size, 128)

    def test_non_object_json_root_raises_value_error(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "config.json"
            path.write_text("[]", encoding="utf-8")
            with self.assertRaises(ValueError):
                Qwen4MoeConfig.from_json_file(path)


if __name__ == "__main__":
    unittest.main()

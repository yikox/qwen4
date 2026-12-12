import json
import sys
import tempfile
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from qwen4.weights import checkpoint_files, load_weights, read_weight_map


class TinyModel(torch.nn.Module):
    def __init__(self, device=None):
        super().__init__()
        self.proj = torch.nn.Linear(3, 2, device=device)
        self.register_buffer("scale", torch.tensor([2.0], device=device))
        self.register_buffer("counter", torch.tensor([7], dtype=torch.int64, device=device))


class WeightsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            from safetensors.torch import save_file
        except ImportError:
            raise unittest.SkipTest("测试 Safetensors 加载需要 safetensors")
        cls.save_file = staticmethod(save_file)

    def test_single_file_round_trip_and_meta_materialization(self):
        source = TinyModel()
        with tempfile.TemporaryDirectory() as folder:
            self.save_file(source.state_dict(), str(Path(folder) / "model.safetensors"))
            self.assertEqual(set(checkpoint_files(folder)), set(source.state_dict()))
            model = TinyModel(device="meta")
            self.assertIs(load_weights(model, folder), model)
            for key, value in source.state_dict().items():
                torch.testing.assert_close(model.state_dict()[key], value)

    def test_sharded_index_and_read_without_shards(self):
        source = TinyModel()
        state = source.state_dict()
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            self.save_file({k: v for k, v in state.items() if k.startswith("proj.")}, str(folder / "part-1.safetensors"))
            self.save_file({k: v for k, v in state.items() if not k.startswith("proj.")}, str(folder / "part-2.safetensors"))
            weight_map = {k: ("part-1.safetensors" if k.startswith("proj.") else "part-2.safetensors") for k in state}
            index = {"metadata": {"total_size": 1}, "weight_map": weight_map}
            (folder / "model.safetensors.index.json").write_text(json.dumps(index), encoding="utf-8")
            self.assertEqual(read_weight_map(folder / "model.safetensors.index.json"), weight_map)
            target = TinyModel()
            load_weights(target, folder)
            for key, value in state.items():
                torch.testing.assert_close(target.state_dict()[key], value)

    def test_index_validation_and_missing_shard(self):
        with tempfile.TemporaryDirectory() as folder:
            folder = Path(folder)
            index = folder / "model.safetensors.index.json"
            index.write_text(json.dumps({"weight_map": {"a": "../part.safetensors"}}))
            with self.assertRaisesRegex(ValueError, "叶子"):
                read_weight_map(index)
            index.write_text(json.dumps({"weight_map": {"a": "part.safetensors"}}))
            with self.assertRaisesRegex(FileNotFoundError, "分片缺失"):
                checkpoint_files(folder)

    def test_strict_missing_extra_and_shape_checks(self):
        with tempfile.TemporaryDirectory() as folder:
            self.save_file({"proj.weight": torch.ones(2, 3)}, str(Path(folder) / "model.safetensors"))
            with self.assertRaisesRegex(ValueError, "缺少模型张量"):
                load_weights(TinyModel(), folder)
        with tempfile.TemporaryDirectory() as folder:
            self.save_file({**TinyModel().state_dict(), "unexpected": torch.ones(1)}, str(Path(folder) / "model.safetensors"))
            with self.assertRaisesRegex(ValueError, "未声明"):
                load_weights(TinyModel(), folder)
        with tempfile.TemporaryDirectory() as folder:
            state = TinyModel().state_dict()
            state["proj.weight"] = torch.ones(1)
            self.save_file(state, str(Path(folder) / "model.safetensors"))
            with self.assertRaisesRegex(ValueError, "形状不匹配"):
                load_weights(TinyModel(), folder)

    def test_dtype_converts_floating_tensors_only(self):
        source = TinyModel()
        with tempfile.TemporaryDirectory() as folder:
            self.save_file(source.state_dict(), str(Path(folder) / "model.safetensors"))
            target = TinyModel()
            load_weights(target, folder, dtype=torch.float16)
            self.assertEqual(target.proj.weight.dtype, torch.float16)
            self.assertEqual(target.scale.dtype, torch.float16)
            self.assertEqual(target.counter.dtype, torch.int64)


if __name__ == "__main__":
    unittest.main()

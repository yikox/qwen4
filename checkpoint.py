from pathlib import Path

import torch

from .config import Qwen4Config, Qwen4MoeConfig
from .model.causal_lm import Qwen4ForCausalLM
from .model.conditional_generation import Qwen4MoeForConditionalGeneration


def load_checkpoint(
    model_dir: str | Path, device: str | torch.device | None = None
) -> Qwen4ForCausalLM | Qwen4MoeForConditionalGeneration:
    """根据配置构造文本或图文模型，不加载预训练权重。只查看结构时传入 device="meta"。"""
    config = Qwen4MoeConfig.from_json_file(Path(model_dir) / "config.json")
    if config.get("vision_config") and not config.get("language_model_only", False):
        return Qwen4MoeForConditionalGeneration(config, device=device)
    return Qwen4ForCausalLM(Qwen4Config.from_mapping(config), device=device)

"""从配置构造教学模型，或严格加载本地 Safetensors 权重。"""

from pathlib import Path

import torch

from .config import Qwen4Config, Qwen4MoeConfig
from .model.causal_lm import Qwen4ForCausalLM
from .model.conditional_generation import Qwen4MoeForConditionalGeneration
from .weights import check_headers, checkpoint_files, load_weights


def load_checkpoint(
    model_dir: str | Path,
    device: str | torch.device | None = None,
    *,
    dtype: torch.dtype | None = None,
    require_weights: bool = False,
) -> torch.nn.Module:
    """有权重时严格加载。仅有配置时保留教学示例，require_weights=True 禁止随机初始化。"""
    directory = Path(model_dir)
    config = Qwen4MoeConfig.from_json_file(directory / "config.json")
    target = torch.device(device) if device is not None else torch.empty(0).device
    if dtype is not None and (not isinstance(dtype, torch.dtype) or not dtype.is_floating_point):
        raise ValueError("dtype 必须是浮点 torch.dtype")
    has_weights = any((directory / name).is_file() for name in (
        "model.safetensors.index.json", "model.safetensors"
    ))
    if not has_weights and (require_weights or any(directory.glob("*.safetensors"))):
        raise FileNotFoundError("缺少 model.safetensors 或 model.safetensors.index.json")
    init_device = "meta" if has_weights else target
    try:
        if config.get("vision_config") and not config.get("language_model_only", False):
            model = Qwen4MoeForConditionalGeneration(config, device=init_device)
        else:
            model = Qwen4ForCausalLM(Qwen4Config.from_mapping(config), device=init_device)
    except (AttributeError, KeyError, TypeError, ValueError) as exc:
        raise ValueError(f"配置无法映射到自研模型，{exc}") from exc
    if not has_weights:
        return model.to(dtype=dtype) if dtype is not None else model
    if target.type == "meta":
        files = checkpoint_files(directory)
        check_headers(files, {key: tuple(value.shape) for key, value in model.state_dict().items()})
        return model.eval()
    return load_weights(model, directory, device=target, dtype=dtype).eval()

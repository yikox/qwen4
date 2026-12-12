"""官方 Qwen4-MoE 通过 Transformers 加载，与教学模型的参数格式分开处理。"""

from pathlib import Path

import torch

from .weights import check_headers, checkpoint_files, read_weight_map


def _classes():
    try:
        from transformers import Qwen4MoeConfig, Qwen4MoeForConditionalGeneration
        from transformers.modeling_layers import MtpModel
    except ImportError as exc:
        raise ImportError("加载官方 Qwen4-MoE 需要 transformers>=5.27.1 及其 PyTorch 依赖") from exc
    return Qwen4MoeConfig, Qwen4MoeForConditionalGeneration, MtpModel


def _mtp_shapes(model, mtp_class) -> dict[str, tuple[int, ...]]:
    """还原官方单层 MTP 的磁盘名称。词嵌入和输出头与主干共享。"""
    layers = model.config.text_config.num_mtp_layers
    if not layers:
        return {}
    if layers != 1:
        raise ValueError("官方权重适配目前支持 Qwen4 的单层 MTP")
    mtp = mtp_class(model, layers).layers[0]
    names = {
        "enorm": "pre_fc_norm_embedding",
        "hnorm": "pre_fc_norm_hidden",
        "e_proj": "fc_embedding",
        "h_proj": "fc_hidden",
        "hyper_connection_mixer": "hyper_connection_mixer",
        "mtp_block": "layers.0",
    }
    result = {}
    for name, value in mtp.state_dict().items():
        prefix, suffix = name.split(".", 1)
        result[f"mtp.{names[prefix]}.{suffix}"] = tuple(value.shape)
    return result


def _disk_shapes(model, mtp_class, keys) -> dict[str, tuple[int, ...]]:
    """用 meta 结构核对官方索引，包括合并前的 PLE 表与独立 MTP 头。"""
    shapes = _mtp_shapes(model, mtp_class)
    for key, tensor in model.state_dict().items():
        if not key.endswith(".ngram_embedding.weight") or key in keys:
            shapes[key] = tuple(tensor.shape)
            continue
        parts = model.config.text_config.split_ngram_parts
        rows, width = tensor.shape
        if parts <= 0 or rows % parts:
            raise ValueError("PLE 嵌入表行数无法按 split_ngram_parts 等分")
        for part in range(parts):
            shapes[f"{key.removesuffix('.weight')}.shard_{part}.weight"] = (rows // parts, width)
    missing = shapes.keys() - keys
    extra = keys - shapes.keys()
    if missing or extra:
        raise ValueError(f"官方权重与配置不匹配，缺少 {sorted(missing)[:5]}，多余 {sorted(extra)[:5]}")
    return shapes


def load_official(directory: Path, device: torch.device, dtype: torch.dtype | None):
    """只读本地 BF16/浮点权重，不执行模型目录内的 Python 脚本。"""
    index = directory / "model.safetensors.index.json"
    if device.type == "meta" and index.is_file():
        keys = read_weight_map(index).keys()
        files = None
    else:
        files = checkpoint_files(directory)
        keys = files.keys()

    config_class, model_class, mtp_class = _classes()
    config = config_class.from_pretrained(directory, local_files_only=True)
    if getattr(config, "quantization_config", None):
        raise ValueError("暂不支持量化权重，请使用 Qwen4-MoE 浮点权重")
    with torch.device("meta"):
        skeleton = model_class(config)
        shapes = _disk_shapes(skeleton, mtp_class, keys)
    if files is not None:
        check_headers(files, shapes)
    if device.type == "meta":
        return skeleton.eval()
    del skeleton

    # Transformers 合并 PLE 的分片，在 use_mtp=True 时从同一目录按需加载草拟头。
    model, info = model_class.from_pretrained(
        directory, config=config, local_files_only=True, use_safetensors=True,
        dtype=dtype or "auto", output_loading_info=True,
        device_map={"": device} if device.type != "cpu" else None,
    )
    for field in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs"):
        if info.get(field):
            raise ValueError(f"官方模型加载不完整，{field}={info[field]}")
    if any(t.is_meta for t in model.parameters()):
        raise ValueError("官方模型加载后仍有未赋值的 meta 参数")
    return model.eval()


def _image_inputs(model, ids, pixels):
    """将单帧 RGB 图按相邻合并块排列成官方视觉编码器所需的扁平 patch。"""
    config = model.config
    vision = config.vision_config
    p, m, t = vision.patch_size, vision.spatial_merge_size, vision.temporal_patch_size
    h, w = pixels.size(-2) // p, pixels.size(-1) // p
    patches = pixels.reshape(1, vision.in_channels, h // m, m, p, w // m, m, p)
    patches = patches.expand(t, -1, -1, -1, -1, -1, -1, -1)
    patches = patches.permute(2, 5, 3, 6, 1, 0, 4, 7).reshape(h * w, -1)
    count = h * w // (m * m)
    prefix = [config.vision_start_token_id, *([config.image_token_id] * count), config.vision_end_token_id]
    if (ids == config.image_token_id).any():
        raise ValueError("官方单图模式会自动添加图像标记，提示词请勿重复指定占位符")
    ids = torch.cat((ids.new_tensor([prefix]), ids), dim=1)
    return ids, dict(
        pixel_values=patches, image_grid_thw=ids.new_tensor([[1, h, w]]),
        mm_token_type_ids=(ids == config.image_token_id).long(),
    )


class _DraftCounter:
    """单层 MTP 每轮验证一个候选。按实际提交的首个 token 判断是否接受，包括 EOS。"""

    def __init__(self, stats):
        self.stats = stats
        self.candidate = None

    def before_forward(self, module, args, kwargs):
        ids = kwargs.get("input_ids")
        if self.stats.model_calls and ids is not None and ids.size(1) == 2:
            self.candidate = ids[0, -1]
            self.stats.drafted_tokens += 1
        self.stats.model_calls += 1

    def put(self, tokens):
        if self.candidate is not None:
            self.stats.accepted_tokens += int(tokens.flatten()[0].item() == self.candidate.item())
            self.candidate = None

    def end(self):
        pass


def generate_official(model, ids, pixels, stop_ids, limit, use_mtp, stats):
    """由同一版本的 Transformers 管理官方模型的递推缓存、MTP 和拒绝回滚。"""
    if use_mtp and not model.config.text_config.num_mtp_layers:
        raise ValueError("该模型未配置 MTP 层")
    inputs = {}
    if pixels is not None:
        ids, inputs = _image_inputs(model, ids, pixels)
    counter = _DraftCounter(stats) if use_mtp and stats is not None else None
    hook = model.register_forward_pre_hook(counter.before_forward, with_kwargs=True) if counter else None
    try:
        output = model.generate(
            input_ids=ids, attention_mask=torch.ones_like(ids), **inputs,
            max_new_tokens=limit, do_sample=False, use_mtp=use_mtp, use_cache=True,
            eos_token_id=sorted(stop_ids) or None, return_dict_in_generate=False, streamer=counter,
        )
    finally:
        if hook is not None:
            hook.remove()
    generated = output[0, ids.size(1):].tolist()
    if stats is not None and not use_mtp:
        stats.model_calls = len(generated)
    if generated and generated[-1] in stop_ids:
        generated.pop()
    if stats is not None:
        stats.generated_tokens = len(generated)
    return generated

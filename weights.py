"""严格读取本地 Safetensors 权重。"""

import json
from pathlib import Path, PureWindowsPath
from typing import Any

import torch


def read_weight_map(index_path: str | Path) -> dict[str, str]:
    """读取张量映射，不要求分片已经下载。"""
    index_path = Path(index_path)

    def pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        result = {}
        for key, value in pairs:
            if key in result:
                raise ValueError(f"索引包含重复键: {key}")
            result[key] = value
        return result

    try:
        data = json.loads(index_path.read_text(encoding="utf-8"), object_pairs_hook=pairs)
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ValueError(f"无法解析 Safetensors 索引 {index_path}: {exc}") from exc
    if not isinstance(data, dict) or not isinstance(data.get("weight_map"), dict):
        raise ValueError(f"Safetensors 索引缺少对象 weight_map: {index_path}")
    result = data["weight_map"]
    if not result:
        raise ValueError(f"Safetensors 索引 weight_map 不能为空: {index_path}")
    for key, filename in result.items():
        if (
            not isinstance(key, str)
            or not key.strip()
            or key != key.strip()
            or any(not component for component in key.split("."))
        ):
            raise ValueError("Safetensors 索引包含空或非法 tensor 名")
        if (
            not isinstance(filename, str)
            or not filename
            or Path(filename).name != filename
            or PureWindowsPath(filename).drive
            or "/" in filename
            or "\\" in filename
        ):
            raise ValueError(f"索引中的分片必须是本地叶子文件名: {filename!r}")
        if not filename.endswith(".safetensors"):
            raise ValueError(f"索引条目不是 Safetensors 文件: {filename}")
    return result


def checkpoint_files(model_dir: str | Path) -> dict[str, Path]:
    """返回张量到本地 checkpoint 文件的映射。"""
    directory = Path(model_dir)
    index = directory / "model.safetensors.index.json"
    if index.is_file():
        weight_map = read_weight_map(index)
        files = {directory / name for name in weight_map.values()}
        missing = sorted(path.name for path in files if not path.is_file())
        if missing:
            raise FileNotFoundError(f"索引声明的 Safetensors 分片缺失: {', '.join(missing)}")
        return {key: directory / filename for key, filename in weight_map.items()}
    single = directory / "model.safetensors"
    if not single.is_file():
        raise FileNotFoundError(f"未找到模型权重: {index} 或 {single}")
    try:
        from safetensors import safe_open
    except ImportError as exc:
        raise ImportError("读取 Safetensors 文件需要安装 safetensors") from exc
    with safe_open(single, framework="pt", device="cpu") as handle:
        keys = handle.keys()
    if not keys:
        raise ValueError(f"Safetensors 文件不包含任何张量: {single}")
    return {key: single for key in keys}


def check_headers(files: dict[str, Path], shapes: dict[str, tuple[int, ...]]) -> None:
    """验证分片内容与索引、模型结构一致。这里只读取文件头。"""
    from safetensors import safe_open

    missing = shapes.keys() - files.keys()
    extra = files.keys() - shapes.keys()
    if missing or extra:
        raise ValueError(
            f"权重与自研模型的参数名不匹配，缺少模型张量 {sorted(missing)[:5]}，未声明的张量 {sorted(extra)[:5]}"
        )
    grouped = {}
    for key, path in files.items():
        grouped.setdefault(path, set()).add(key)
    for path, keys in grouped.items():
        with safe_open(path, framework="pt", device="cpu") as handle:
            if keys != set(handle.keys()):
                raise ValueError(f"分片 {path.name} 的张量与索引不符")
            for key in keys:
                view = handle.get_slice(key)
                if tuple(view.get_shape()) != shapes[key]:
                    raise ValueError(f"张量 {key} 形状不匹配，期望 {shapes[key]}，实际 {view.get_shape()}")


def load_weights(
    model: torch.nn.Module,
    model_dir: str | Path,
    *,
    device: str | torch.device | None = None,
    dtype: torch.dtype | None = None,
) -> torch.nn.Module:
    """逐个分片读取，直接将目标张量注册到模型，避免复制完整权重。"""
    try:
        from safetensors import safe_open
    except ImportError as exc:
        raise ImportError("加载 Safetensors 权重需要安装 safetensors") from exc

    if dtype is not None and (not isinstance(dtype, torch.dtype) or not dtype.is_floating_point):
        raise ValueError("dtype 必须是浮点 torch.dtype")
    target = torch.empty(0).device if device is None else torch.device(device)
    files = checkpoint_files(model_dir)
    expected = model.state_dict()
    check_headers(files, {key: tuple(value.shape) for key, value in expected.items()})

    state = {}
    for path in sorted(set(files.values())):
        with safe_open(path, framework="pt", device="cpu") as handle:
            for key in handle.keys():
                value = handle.get_tensor(key)
                if value.is_floating_point() != expected[key].is_floating_point():
                    raise ValueError(f"张量 {key} 浮点与整数类型不匹配")
                dest_dtype = dtype if value.is_floating_point() else None
                state[key] = value.to(device=target, dtype=dest_dtype)
    model.load_state_dict(state, strict=True, assign=True)
    if any(t.is_meta for t in model.state_dict().values()):
        raise ValueError("加载权重后仍有未赋值的 meta 张量")
    return model

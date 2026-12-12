"""单张图像的纯 PyTorch 预处理。"""

from pathlib import Path
from typing import TYPE_CHECKING, Union

import torch
from torch import Tensor
from torch.nn import functional as F

from .config import Qwen4MoeVisionConfig

if TYPE_CHECKING:
    from PIL.Image import Image

ImageInput = Union[str, Path, Tensor, "Image"]


class Qwen4ImageProcessor:
    """将本地图像或 CHW 张量缩放为视觉模型可用的 float32 RGB 张量。"""

    def __init__(self, cfg: Qwen4MoeVisionConfig) -> None:
        self.patch_size = cfg.patch_size
        self.spatial_merge_size = cfg.spatial_merge_size
        self.num_position_embeddings = cfg.num_position_embeddings
        self.in_channels = cfg.get("in_channels", 3)
        if self.patch_size <= 0 or self.spatial_merge_size <= 0:
            raise ValueError("patch_size 和 spatial_merge_size 必须为正数")
        if self.num_position_embeddings <= 0 or self.in_channels <= 0:
            raise ValueError("num_position_embeddings 和 in_channels 必须为正数")

    def _load_pil(self, image: object) -> Tensor:
        # Pillow 只在输入路径或 PIL 对象时导入，Tensor 路径不依赖 Pillow。
        invalid_type = "输入必须是本地路径、PIL.Image 或 [C,H,W] Tensor"
        try:
            from PIL import Image, ImageOps
        except ImportError as exc:
            if not isinstance(image, (str, Path)):
                raise TypeError(invalid_type) from exc
            raise ImportError("读取图像文件需要安装 Pillow") from exc

        try:
            if isinstance(image, (str, Path)):
                with Image.open(image) as source:
                    rgb = ImageOps.exif_transpose(source).convert("RGB")
            elif isinstance(image, Image.Image):
                rgb = ImageOps.exif_transpose(image).convert("RGB")
            else:
                raise TypeError(invalid_type)
        except (OSError, ValueError) as exc:
            raise ValueError(f"无法读取图像 {image}") from exc

        if self.in_channels != 3:
            raise ValueError("PIL 图像会转换为 RGB，配置的 in_channels 必须为 3")
        width, height = rgb.size
        pixels = torch.frombuffer(bytearray(rgb.tobytes()), dtype=torch.uint8)
        return pixels.reshape(height, width, 3).permute(2, 0, 1)

    def _target_size(self, height: int, width: int) -> tuple[int, int]:
        unit = self.patch_size * self.spatial_merge_size
        max_unit_cells = self.num_position_embeddings // (self.spatial_merge_size**2)
        if max_unit_cells < 1:
            raise ValueError("num_position_embeddings 不足以容纳一个合并图块")

        # 先按位置嵌入预算缩放，再对齐到合并图块的整数倍。
        max_area = max_unit_cells * unit * unit
        scale = min(1.0, (max_area / (height * width)) ** 0.5)
        height_units = min(max_unit_cells, max(1, int(height * scale / unit + 0.5)))
        width_units = min(max_unit_cells, max(1, int(width * scale / unit + 0.5)))
        ratio = height / width
        while height_units * width_units > max_unit_cells:
            if height_units > 1 and (width_units == 1 or height_units / width_units > ratio):
                height_units -= 1
            else:
                width_units -= 1
        return height_units * unit, width_units * unit

    def __call__(self, image: ImageInput) -> Tensor:
        if isinstance(image, Tensor):
            if image.ndim != 3:
                raise ValueError("图像 Tensor 必须为 [C,H,W]")
            if image.size(0) != self.in_channels:
                raise ValueError(f"Tensor 通道数必须与配置 in_channels={self.in_channels} 一致")
            if image.dtype == torch.uint8:
                tensor = image.to(dtype=torch.float32).div_(255)
            elif image.is_floating_point():
                if not torch.isfinite(image).all():
                    raise ValueError("浮点图像 Tensor 必须全部为有限值")
                if image.numel() and (image.min() < 0 or image.max() > 1):
                    raise ValueError("浮点图像 Tensor 的值必须位于 [0,1]")
                tensor = image.to(dtype=torch.float32)
            else:
                raise ValueError("图像 Tensor 只支持 uint8 或 [0,1] 浮点类型")
        else:
            tensor = self._load_pil(image).to(dtype=torch.float32).div_(255)

        height, width = tensor.shape[-2:]
        if height <= 0 or width <= 0:
            raise ValueError("图像的高和宽必须大于 0")
        target_size = self._target_size(height, width)
        tensor = tensor.unsqueeze(0)
        if target_size != (height, width):
            tensor = F.interpolate(tensor, size=target_size, mode="bilinear", align_corners=False)
        return tensor * 2 - 1

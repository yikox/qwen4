"""静态图片的图块编码、双向注意力与多层视觉特征合并。"""

import math
from contextlib import nullcontext

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..config import Qwen4MoeVisionConfig


def _activation(name: str, x: Tensor) -> Tensor:
    if name == "gelu":
        return F.gelu(x)
    if name == "gelu_pytorch_tanh":
        return F.gelu(x, approximate="tanh")
    if name == "silu":
        return F.silu(x)
    if name == "quick_gelu":
        return x * torch.sigmoid(1.702 * x)
    raise ValueError(f"不支持的视觉激活函数 {name}")


class _VisionBlock(nn.Module):
    def __init__(self, width: int, heads: int, intermediate: int, activation: str) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(width)
        self.attn = nn.MultiheadAttention(width, heads, batch_first=True)
        self.norm2 = nn.LayerNorm(width)
        self.fc1 = nn.Linear(width, intermediate)
        self.fc2 = nn.Linear(intermediate, width)
        self.activation = activation

    def forward(self, x: Tensor) -> Tensor:
        y = self.norm1(x)
        x = x + self.attn(y, y, y, need_weights=False)[0]
        y = self.fc2(_activation(self.activation, self.fc1(self.norm2(x))))
        return x + y


class _PatchMerger(nn.Module):
    def __init__(self, width: int, merge_size: int, intermediate: int, output: int, activation: str) -> None:
        super().__init__()
        self.fc1 = nn.Linear(width * merge_size * merge_size, intermediate)
        self.fc2 = nn.Linear(intermediate, output)
        self.activation = activation

    def forward(self, x: Tensor) -> Tensor:
        return self.fc2(_activation(self.activation, self.fc1(x)))


class Qwen4VisionModel(nn.Module):
    """对静态图像做 patch 编码、双向视觉 Transformer 和二维空间合并。"""

    def __init__(self, cfg: Qwen4MoeVisionConfig, device: str | torch.device | None = None) -> None:
        super().__init__()
        self.patch_size = cfg.patch_size
        self.temporal_patch_size = getattr(cfg, "temporal_patch_size", 1)
        self.spatial_merge_size = cfg.spatial_merge_size
        self.in_channels = getattr(cfg, "in_channels", 3)
        self.hidden_size = cfg.hidden_size
        activation = cfg.get("hidden_act", "gelu")
        if activation not in {"gelu", "gelu_pytorch_tanh", "silu", "quick_gelu"}:
            raise ValueError(f"不支持的视觉激活函数 {activation}")
        if min(cfg.depth, cfg.hidden_size, cfg.num_heads, cfg.intermediate_size,
               self.in_channels, self.patch_size, self.temporal_patch_size,
               self.spatial_merge_size, cfg.num_position_embeddings, cfg.out_hidden_size) <= 0:
            raise ValueError("视觉模型维度和 patch 参数必须为正数")
        if cfg.hidden_size % cfg.num_heads:
            raise ValueError("hidden_size 必须能被 num_heads 整除")
        indexes = cfg.get("deepstack_visual_indexes") or []
        if len(indexes) != len(set(indexes)) or any(not isinstance(i, int) or i < 0 or i >= cfg.depth for i in indexes):
            raise ValueError("deepstack_visual_indexes 必须是有效且不重复的层号")
        self.deepstack_visual_indexes = tuple(sorted(indexes))
        # 配置只提供位置总数，取最接近正方形的二维网格，再按实际宽高插值。
        base_h = math.isqrt(cfg.num_position_embeddings)
        while cfg.num_position_embeddings % base_h:
            base_h -= 1
        base_w = cfg.num_position_embeddings // base_h
        self.base_grid = (base_h, base_w)

        patch_shape = (self.temporal_patch_size, self.patch_size, self.patch_size)
        with torch.device(device) if device is not None else nullcontext():
            self.patch_embed = nn.Conv3d(
                self.in_channels, cfg.hidden_size, kernel_size=patch_shape, stride=patch_shape,
            )
            self.position_embedding = nn.Parameter(
                torch.randn(1, cfg.num_position_embeddings, cfg.hidden_size) * cfg.get("initializer_range", 0.02)
            )
            self.blocks = nn.ModuleList(
                _VisionBlock(cfg.hidden_size, cfg.num_heads, cfg.intermediate_size, activation)
                for _ in range(cfg.depth)
            )
            # 最后一层和每个选中的中间层都有自己的投影参数。
            merger_args = (cfg.hidden_size, self.spatial_merge_size, cfg.intermediate_size,
                           cfg.out_hidden_size, activation)
            self.merger = _PatchMerger(*merger_args)
            self.deepstack_mergers = nn.ModuleList(
                _PatchMerger(*merger_args) for _ in self.deepstack_visual_indexes
            )

    def _position_for(self, grid_h: int, grid_w: int) -> Tensor:
        pos = self.position_embedding.reshape(1, *self.base_grid, self.hidden_size)
        pos = F.interpolate(
            pos.permute(0, 3, 1, 2), size=(grid_h, grid_w), mode="bicubic", align_corners=False
        )
        return pos.permute(0, 2, 3, 1).reshape(1, grid_h * grid_w, self.hidden_size)

    @staticmethod
    def _merge_grid(grid: Tensor, merge_size: int) -> Tensor:
        batch, grid_h, grid_w, width = grid.shape
        if grid_h % merge_size or grid_w % merge_size:
            raise ValueError("patch 网格尺寸必须能被 spatial_merge_size 整除")
        # 明确保留二维邻接关系，再把每个 m×m 邻域拼成单个向量。
        return (
            grid.reshape(batch, grid_h // merge_size, merge_size,
                         grid_w // merge_size, merge_size, width)
            .permute(0, 1, 3, 2, 4, 5)
            .reshape(batch, (grid_h // merge_size) * (grid_w // merge_size), merge_size * merge_size * width)
        )

    def forward(self, pixel_values: Tensor) -> tuple[Tensor, tuple[Tensor, ...]]:
        """输入 [B,C,H,W]，返回合并后的主特征 [B,N,D] 及同形状的各级 DeepStack 特征。"""
        if pixel_values.ndim != 4:
            raise ValueError("pixel_values 必须为 [B,C,H,W]")
        batch, channels, height, width = pixel_values.shape
        merge_span = self.patch_size * self.spatial_merge_size
        if channels != self.in_channels:
            raise ValueError("输入通道数与 in_channels 不匹配")
        if height <= 0 or width <= 0 or height % merge_span or width % merge_span:
            raise ValueError("图像高宽必须为 patch_size * spatial_merge_size 的正整数倍")
        if not pixel_values.is_floating_point():
            raise ValueError("pixel_values 必须是浮点张量")

        # 静态图复用同一帧，时间维只生成一个图块。
        frames = pixel_values.unsqueeze(2).expand(-1, -1, self.temporal_patch_size, -1, -1)
        patches = self.patch_embed(frames).squeeze(2)
        grid_h, grid_w = patches.shape[-2:]
        x = patches.flatten(2).transpose(1, 2) + self._position_for(grid_h, grid_w)

        def merge_features(features: Tensor, merger: nn.Module) -> Tensor:
            grid = features.reshape(batch, grid_h, grid_w, self.hidden_size)
            return merger(self._merge_grid(grid, self.spatial_merge_size))

        deepstack = []
        for idx, block in enumerate(self.blocks):
            x = block(x)
            if idx in self.deepstack_visual_indexes:
                merger = self.deepstack_mergers[len(deepstack)]
                deepstack.append(merge_features(x, merger))
        return merge_features(x, self.merger), tuple(deepstack)

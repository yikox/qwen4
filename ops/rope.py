import torch
from torch import Tensor


def apply_partial_rope(x: Tensor, rope_dim: int, theta: float = 10000.0, start_pos: int = 0) -> Tensor:
    """从绝对位置 start_pos 开始，对 [B,H,T,D] 的前 rope_dim 维做 RoPE。"""
    if rope_dim < 0 or rope_dim > x.shape[-1] or rope_dim % 2:
        raise ValueError("rope_dim 必须是 [0, D] 范围内的偶数")
    if rope_dim == 0:
        return x

    # 角度以 float32 计算，再转回输入精度，避免低精度下频率精度不足。
    device = x.device
    positions = torch.arange(start_pos, start_pos + x.shape[-2], device=device, dtype=torch.float32)
    frequencies = theta ** (
        -torch.arange(0, rope_dim, 2, device=device, dtype=torch.float32) / rope_dim
    )
    angles = positions[:, None] * frequencies[None, :]
    cos = angles.cos().to(dtype=x.dtype)[None, None, :, :]
    sin = angles.sin().to(dtype=x.dtype)[None, None, :, :]

    rotating = x[..., :rope_dim]
    even, odd = rotating[..., 0::2], rotating[..., 1::2]
    rotated = torch.stack((even * cos - odd * sin, even * sin + odd * cos), dim=-1)
    rotated = rotated.flatten(-2)
    if rope_dim == x.shape[-1]:
        return rotated
    return torch.cat((rotated, x[..., rope_dim:]), dim=-1)

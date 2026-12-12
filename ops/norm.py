import torch
from torch import Tensor, nn


class ZeroCenteredRMSNorm(nn.Module):
    """RMS 归一化，weight 表示相对单位缩放的偏移。"""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(dim))

    def forward(self, x: Tensor) -> Tensor:
        x_fp32 = x.float()
        rms = torch.rsqrt(x_fp32.square().mean(dim=-1, keepdim=True) + self.eps)
        return (x_fp32 * rms * (1 + self.weight.float())).to(dtype=x.dtype)

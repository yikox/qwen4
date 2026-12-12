import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..config import Qwen4Config
from ..ops.norm import ZeroCenteredRMSNorm


class GatedResidualWrapper(nn.Module):
    """压缩多路残差，经子层处理后写回各路。"""

    def __init__(self, cfg: Qwen4Config, sublayer: nn.Module) -> None:
        super().__init__()
        width = cfg.num_streams * cfg.d_model
        self.gate_down = nn.Linear(width, cfg.gr_rank, bias=False)
        self.gate_up = nn.Linear(cfg.gr_rank, width, bias=False)
        self.norm = ZeroCenteredRMSNorm(cfg.d_model, cfg.rms_norm_eps)
        self.H_res = nn.Parameter(torch.eye(cfg.num_streams))
        self.gamma_logit = nn.Parameter(torch.zeros(cfg.num_streams))
        self.sublayer = sublayer

    def forward(self, x: Tensor, **sublayer_kwargs) -> Tensor:
        # 先把各路拼接成 [B,T,S*D] 生成门值，再逐特征融合为 [B,T,D]。
        bottleneck = F.silu(self.gate_down(x.flatten(-2)))
        gates = self.gate_up(bottleneck).sigmoid().reshape_as(x)
        mixed = (x * gates).sum(dim=2)
        update = self.sublayer(self.norm(mixed), **sublayer_kwargs)

        # H_res 混合原始流，每一路使用独立的 [0,2] 缩放系数写回子层输出。
        old_streams = torch.einsum("ij,btjd->btid", self.H_res, x)
        write_scale = 2 * torch.sigmoid(self.gamma_logit)
        return old_streams + write_scale[None, None, :, None] * update[:, :, None, :]

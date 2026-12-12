"""单层多 token 预测模块。"""

import torch
from torch import Tensor, nn

from ..config import Qwen4Config
from ..ops.norm import ZeroCenteredRMSNorm


class MTPModule(nn.Module):
    """融合上一层隐藏态与下一 token 嵌入，预测后续隐藏态。"""

    def __init__(self, cfg: Qwen4Config) -> None:
        super().__init__()
        width = cfg.d_model
        self.norm_h = ZeroCenteredRMSNorm(width, cfg.rms_norm_eps)
        self.norm_e = ZeroCenteredRMSNorm(width, cfg.rms_norm_eps)
        self.proj = nn.Linear(2 * width, width, bias=False)
        self.block = nn.TransformerEncoderLayer(
            d_model=width,
            nhead=cfg.qsa_num_q_heads,
            dim_feedforward=cfg.moe_ffn_dim * 2,
            batch_first=True,
            norm_first=True,
            dropout=0.0,
        )

    def forward(self, prev_h: Tensor, next_token_emb: Tensor) -> Tensor:
        fused = self.proj(torch.cat((self.norm_h(prev_h), self.norm_e(next_token_emb)), dim=-1))
        return self.block(fused)

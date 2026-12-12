from torch import Tensor, nn

from ..blocks.gated_deltanet import GatedDeltaNet
from ..blocks.gated_residual import GatedResidualWrapper
from ..blocks.moe import Qwen4MoE
from ..blocks.qsa import QwenSparseAttention
from ..cache import Qwen4Cache
from ..config import Qwen4Config


class Qwen4DecoderLayer(nn.Module):
    """每层先经过一种注意力，再经过 MoE。两个子层分别读写多路残差。"""

    def __init__(self, cfg: Qwen4Config, layer_idx: int) -> None:
        super().__init__()
        # 教程每组的第四层使用 QSA。配置指定了逐层类型时，以配置为准。
        if cfg.layer_types is None:
            use_qsa = (layer_idx + 1) % 4 == 0
        else:
            use_qsa = cfg.layer_types[layer_idx] == "full_attention"
        self.layer_idx = layer_idx
        self.use_qsa = use_qsa
        attn = QwenSparseAttention(cfg) if use_qsa else GatedDeltaNet(cfg)
        self.attn_block = GatedResidualWrapper(cfg, attn)
        self.moe_block = GatedResidualWrapper(cfg, Qwen4MoE(cfg))

    def forward(self, streams: Tensor, cache: Qwen4Cache | None = None) -> Tensor:
        # 每层只读写自己的历史，MoE 独立处理每个位置。
        layer_cache = None
        if cache is not None:
            layer_cache = cache.qsa[self.layer_idx] if self.use_qsa else cache.gdn[self.layer_idx]
        streams = self.attn_block(streams, cache=layer_cache)
        return self.moe_block(streams)

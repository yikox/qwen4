import torch
from torch import Tensor, nn

from ..config import Qwen4Config
from ..ops.swiglu import SwiGLUFFN


class Qwen4MoE(nn.Module):
    """纯 PyTorch top-k MoE，包含路由专家与常驻共享专家。"""

    def __init__(self, cfg: Qwen4Config) -> None:
        super().__init__()
        self.top_k = cfg.top_k_experts
        self.router = nn.Linear(cfg.d_model, cfg.num_experts, bias=False)
        self.experts = nn.ModuleList(
            SwiGLUFFN(cfg.d_model, cfg.moe_ffn_dim) for _ in range(cfg.num_experts)
        )
        self.shared_expert = SwiGLUFFN(cfg.d_model, cfg.moe_ffn_dim)

    def forward(self, x: Tensor) -> Tensor:
        batch, length, width = x.shape
        flat = x.reshape(-1, width)
        probs = torch.softmax(self.router(flat).float(), dim=-1)
        weights, indices = probs.topk(self.top_k, dim=-1)
        weights = weights / weights.sum(dim=-1, keepdim=True)
        # token_pos 指定要调用该专家的词元，slot 对应其在 Top-K 中的权重位置。
        routed = torch.zeros_like(flat)
        for expert_id, expert in enumerate(self.experts):
            token_pos, slot = (indices == expert_id).nonzero(as_tuple=True)
            if token_pos.numel() == 0:
                continue
            expert_out = expert(flat.index_select(0, token_pos))
            expert_weight = weights[token_pos, slot].to(dtype=expert_out.dtype).unsqueeze(-1)
            routed.index_add_(0, token_pos, (expert_out * expert_weight).to(routed.dtype))
        return (routed + self.shared_expert(flat)).reshape(batch, length, width)

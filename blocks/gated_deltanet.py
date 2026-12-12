import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..cache import GDNCache
from ..config import Qwen4Config
from ..ops.norm import ZeroCenteredRMSNorm


class GatedDeltaNet(nn.Module):
    """教学用逐 token Gated DeltaNet，可选保留分段推理状态。"""

    def __init__(self, cfg: Qwen4Config) -> None:
        super().__init__()
        self.num_qk_heads = cfg.gdn_num_qk_heads
        self.num_v_heads = cfg.gdn_num_v_heads
        self.head_dim = cfg.gdn_head_dim
        self.v_per_qk = self.num_v_heads // self.num_qk_heads
        self.qk_dim = self.num_qk_heads * self.head_dim
        self.v_dim = self.num_v_heads * self.head_dim
        self.w_q = nn.Linear(cfg.d_model, self.qk_dim, bias=False)
        self.w_k = nn.Linear(cfg.d_model, self.qk_dim, bias=False)
        self.w_v = nn.Linear(cfg.d_model, self.v_dim, bias=False)
        self.conv_q = self._conv(self.qk_dim, cfg.gdn_conv_kernel)
        self.conv_k = self._conv(self.qk_dim, cfg.gdn_conv_kernel)
        self.conv_v = self._conv(self.v_dim, cfg.gdn_conv_kernel)
        self.w_alpha = nn.Linear(cfg.d_model, self.num_v_heads, bias=True)
        self.w_beta = nn.Linear(cfg.d_model, self.num_v_heads, bias=True)
        self.out_norm = ZeroCenteredRMSNorm(self.head_dim, cfg.rms_norm_eps)
        self.w_g = nn.Linear(cfg.d_model, self.v_dim, bias=False)
        self.w_o = nn.Linear(self.v_dim, cfg.d_model, bias=False)

    @staticmethod
    def _conv(channels: int, kernel: int) -> nn.Conv1d:
        return nn.Conv1d(channels, channels, kernel, groups=channels, bias=True)

    @staticmethod
    def _causal_conv(
        x: Tensor, conv: nn.Conv1d, history: Tensor | None
    ) -> tuple[Tensor, Tensor]:
        if history is None:
            joined = F.pad(x, (0, 0, conv.kernel_size[0] - 1, 0))
        else:
            joined = torch.cat((history, x), dim=1)
        output = F.silu(conv(joined.transpose(1, 2)).transpose(1, 2))
        # 跳过本次输入长度后恰好剩 kernel_size - 1 个位置，卷积核为 1 时为空。
        return output, joined[:, x.size(1):]

    def forward(self, x: Tensor, cache: GDNCache | None = None) -> Tensor:
        batch, tokens, _ = x.shape
        q, hist_q = self._causal_conv(self.w_q(x), self.conv_q, cache.conv_q if cache else None)
        k, hist_k = self._causal_conv(self.w_k(x), self.conv_k, cache.conv_k if cache else None)
        v, hist_v = self._causal_conv(self.w_v(x), self.conv_v, cache.conv_v if cache else None)
        if cache is not None:
            # 只留下很短的卷积输入窗口，避免切片持有完整提示词的存储。
            cache.conv_q = hist_q.detach().clone()
            cache.conv_k = hist_k.detach().clone()
            cache.conv_v = hist_v.detach().clone()
        q = q.view(batch, tokens, self.num_qk_heads, self.head_dim)
        k = k.view(batch, tokens, self.num_qk_heads, self.head_dim)
        v = v.view(batch, tokens, self.num_v_heads, self.head_dim)
        q = F.normalize(q, dim=-1).repeat_interleave(self.v_per_qk, dim=2)
        k = F.normalize(k, dim=-1).repeat_interleave(self.v_per_qk, dim=2)
        alpha = torch.sigmoid(self.w_alpha(x))
        beta = torch.sigmoid(self.w_beta(x))
        # 每个值头维护独立记忆。先遗忘，按键读取预测，再用预测误差修正，最后按查询读出。
        state = (
            x.new_zeros(batch, self.num_v_heads, self.head_dim, self.head_dim)
            if cache is None or cache.state is None else cache.state
        )
        outputs = []
        for t in range(tokens):
            kt, qt = k[:, t], q[:, t]
            state = alpha[:, t, :, None, None] * state
            pred = torch.einsum("bhd,bhde->bhe", kt, state)
            state = state + beta[:, t, :, None, None] * torch.einsum("bhd,bhe->bhde", kt, v[:, t] - pred)
            outputs.append(torch.einsum("bhd,bhde->bhe", qt, state))
        y = torch.stack(outputs, dim=1)
        y = self.out_norm(y)
        y = y * torch.sigmoid(self.w_g(x)).view(batch, tokens, self.num_v_heads, self.head_dim)
        if cache is not None:
            cache.state = state.detach()
        return self.w_o(y.reshape(batch, tokens, self.v_dim))

"""SwiGLU 前馈网络。"""

from torch import Tensor, nn
from torch.nn import functional as F


class SwiGLUFFN(nn.Module):
    """无偏置的 SwiGLU 前馈层。"""

    def __init__(self, d_model: int, d_ff: int) -> None:
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)

    def forward(self, x: Tensor) -> Tensor:
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))

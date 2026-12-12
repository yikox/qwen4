"""一次推理请求的历史状态。各层按需分配，设备和精度跟随输入张量。"""

from collections import defaultdict
from dataclasses import dataclass, field

import torch
from torch import Tensor


@dataclass
class GDNCache:
    """GDN 每个值头的递推矩阵，以及三路因果卷积的输入历史。"""

    state: Tensor | None = None
    conv_q: Tensor | None = None
    conv_k: Tensor | None = None
    conv_v: Tensor | None = None


class _SequenceBuffer:
    """沿倒数第二维追加，容量不足时扩容，避免每步复制全部历史。"""

    def __init__(self) -> None:
        self.storage: Tensor | None = None
        self.length = 0

    @torch.no_grad()
    def append(self, chunk: Tensor) -> Tensor:
        end = self.length + chunk.size(-2)
        if self.storage is None or end > self.storage.size(-2):
            capacity = max(end, 2 * self.length)
            expanded = chunk.new_empty((*chunk.shape[:-2], capacity, chunk.size(-1)))
            if self.length:
                expanded[..., :self.length, :].copy_(self.storage[..., :self.length, :])
            self.storage = expanded
        self.storage[..., self.length:end, :].copy_(chunk)
        self.length = end
        return self.storage[..., :end, :]


class KVCache:
    """单层 QSA 的旋转后 K、原始 V 和微块索引。K/V 只按 KV 头存储。"""

    def __init__(self) -> None:
        self._keys = _SequenceBuffer()
        self._values = _SequenceBuffer()
        self._blocks = _SequenceBuffer()
        self.keys: Tensor | None = None
        self.values: Tensor | None = None
        self.block_keys: Tensor | None = None
        self.tail_keys: Tensor | None = None

    @property
    def length(self) -> int:
        return self._keys.length

    def append(
        self, k: Tensor, v: Tensor, index_keys: Tensor, block_size: int
    ) -> tuple[Tensor, Tensor]:
        """同步追加一段 K、V 和对应的索引键，返回可参与注意力的全部 K、V。"""
        self._append_index(index_keys, block_size)
        self.keys = self._keys.append(k)
        self.values = self._values.append(v)
        return self.keys, self.values

    def _append_index(self, projected: Tensor, block_size: int) -> None:
        """已有完整块无需重新投影。仅将上次的尾块与新键拼接后分块。"""
        if self.tail_keys is not None and self.tail_keys.size(1):
            projected = torch.cat((self.tail_keys, projected), dim=1)
        batch, length, dim = projected.shape
        blocks, tail = divmod(length, block_size)
        end = length - tail
        self.tail_keys = projected[:, end:].detach().clone()
        if blocks or self.block_keys is None:
            new_keys = projected[:, :end].reshape(batch, blocks, block_size, dim).mean(dim=2)
            self.block_keys = self._blocks.append(new_keys)


@dataclass
class Qwen4Cache:
    """单次请求独占，每层按层号保存状态。seq_len 只计入已送进模型的 token。"""

    seq_len: int = 0
    batch_size: int | None = None
    gdn: dict[int, GDNCache] = field(default_factory=lambda: defaultdict(GDNCache))
    qsa: dict[int, KVCache] = field(default_factory=lambda: defaultdict(KVCache))
    ngram_history: Tensor | None = None

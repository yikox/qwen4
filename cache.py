"""单次生成或多轮会话的历史状态。各层按需分配，设备和精度跟随输入张量。"""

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

    def truncate(self, length: int) -> Tensor | None:
        if not 0 <= length <= self.length:
            raise ValueError("只能将缓存回滚到已有的前缀")
        self.length = length
        return None if self.storage is None else self.storage[..., :length, :]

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

    def checkpoint(self) -> tuple[int, int, Tensor | None]:
        return self.length, self._blocks.length, self.tail_keys

    def rollback(self, point: tuple[int, int, Tensor | None]) -> None:
        length, blocks, tail = point
        self.keys = self._keys.truncate(length)
        self.values = self._values.truncate(length)
        self.block_keys = self._blocks.truncate(blocks)
        self.tail_keys = tail


_CachePoint = tuple[int, int | None, Tensor | None, dict[int, tuple], dict[int, tuple]]


@dataclass
class Qwen4Cache:
    """每个请求或会话独占，每层按层号保存状态。seq_len 只计入已送进模型的 token。"""

    seq_len: int = 0
    batch_size: int | None = None
    gdn: dict[int, GDNCache] = field(default_factory=lambda: defaultdict(GDNCache))
    qsa: dict[int, KVCache] = field(default_factory=lambda: defaultdict(KVCache))
    ngram_history: Tensor | None = None

    def checkpoint(self) -> _CachePoint:
        """保存轻量推测解码检查点；GDN/N-gram 保存旧状态引用，QSA 仅保存长度与尾块。"""
        gdn = {i: (c.state, c.conv_q, c.conv_k, c.conv_v) for i, c in self.gdn.items()}
        qsa = {i: c.checkpoint() for i, c in self.qsa.items()}
        return self.seq_len, self.batch_size, self.ngram_history, gdn, qsa

    def rollback(self, point: _CachePoint) -> None:
        seq_len, batch_size, ngram, gdn, qsa = point
        for i in list(self.gdn):
            if i in gdn:
                self.gdn[i].state, self.gdn[i].conv_q, self.gdn[i].conv_k, self.gdn[i].conv_v = gdn[i]
            else:
                del self.gdn[i]
        for i in list(self.qsa):
            if i in qsa:
                self.qsa[i].rollback(qsa[i])
            else:
                del self.qsa[i]
        self.seq_len, self.batch_size, self.ngram_history = seq_len, batch_size, ngram

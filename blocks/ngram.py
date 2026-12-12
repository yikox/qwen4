"""基于哈希表的二元与三元 token 嵌入。"""

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from ..cache import Qwen4Cache
from ..config import Qwen4Config


class Layer2NgramEmbedding(nn.Module):
    """将前两个 token 的上下文哈希查表，并投影为模型宽度。"""

    def __init__(self, cfg: Qwen4Config) -> None:
        super().__init__()
        self.num_hashes = cfg.ngram_num_hashes
        self.table_size = cfg.ngram_table_size
        self.table = nn.Embedding(self.table_size, cfg.ngram_embed_dim)
        self.proj = nn.Linear(2 * self.num_hashes * cfg.ngram_embed_dim, cfg.d_model, bias=False)
        seeds = torch.arange(1, self.num_hashes + 1, dtype=torch.long)
        self.register_buffer("seeds_2g", seeds * 1000003)
        self.register_buffer("seeds_3g", seeds * 2000003)

    def forward(self, input_ids: Tensor, cache: Qwen4Cache | None = None) -> Tensor:
        # 先统一左补零，再取等长切片。单 token 输入也能得到长度为 1 的上下文。
        ids = input_ids.long()
        history = None if cache is None else cache.ngram_history
        history_len = 0 if history is None else history.size(1)
        context = ids if history_len == 0 else torch.cat((history, ids), dim=1)
        padded = F.pad(context, (2 - history_len, 0))
        bigram = padded[:, 1:-1] * 131 + padded[:, 2:]
        trigram = padded[:, :-2] * (131 ** 2) + bigram
        if cache is not None:
            cache.ngram_history = context[:, -2:].detach().clone()
        h2 = bigram.unsqueeze(-1) * self.seeds_2g % self.table_size
        h3 = trigram.unsqueeze(-1) * self.seeds_3g % self.table_size
        indices = torch.cat((h2, h3), dim=-1)
        return self.proj(self.table(indices).flatten(-2))

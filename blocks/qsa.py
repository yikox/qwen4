import torch
from torch import Tensor, nn

from ..cache import KVCache
from ..config import Qwen4Config
from ..ops.rope import apply_partial_rope


class QwenSparseAttention(nn.Module):
    """带块索引的因果稀疏 GQA，输入和输出均为 [B,T,D]。"""

    def __init__(self, cfg: Qwen4Config) -> None:
        super().__init__()
        self.d_model = cfg.d_model
        self.num_q_heads = cfg.qsa_num_q_heads
        self.num_kv_heads = cfg.qsa_num_kv_heads
        self.head_dim = cfg.qsa_head_dim
        self.rope_dim = cfg.qsa_rope_dim
        self.idx_heads = cfg.qsa_idx_heads
        self.idx_dim = cfg.qsa_idx_dim
        self.block_size = cfg.qsa_block_size
        self.top_k_blocks = cfg.qsa_top_k_blocks
        self.rope_theta = cfg.rope_theta
        q_width = self.num_q_heads * self.head_dim
        kv_width = self.num_kv_heads * self.head_dim
        self.w_q = nn.Linear(self.d_model, q_width, bias=False)
        self.w_k = nn.Linear(self.d_model, kv_width, bias=False)
        self.w_v = nn.Linear(self.d_model, kv_width, bias=False)
        self.w_o = nn.Linear(q_width, self.d_model, bias=False)

        self.idx_wq = nn.Linear(self.d_model, self.idx_heads * self.idx_dim, bias=False)
        self.idx_wk = nn.Linear(self.d_model, self.idx_dim, bias=False)
        self.idx_head_weights = nn.Parameter(torch.full((self.idx_heads,), 1.0 / self.idx_heads))

    @torch.no_grad()
    def _build_sparse_mask(self, x: Tensor, cache: KVCache | None = None) -> Tensor:
        """仅为本轮查询生成 [B,1,新增长度,总长度] 的可见性掩码。"""
        batch, length, _ = x.shape
        total = cache.length if cache is not None else length
        key_pos = torch.arange(total, device=x.device)
        pos = key_pos[-length:]
        causal = pos[:, None] >= key_pos[None, :]
        blocks = total // self.block_size
        if blocks <= self.top_k_blocks:
            return causal[None, None].expand(batch, 1, -1, -1)

        # B 是批量，N 是块数。各索引头的查询与同一组块键算点积，再按头加权。
        if cache is None:
            keys = self.idx_wk(x[:, : blocks * self.block_size])
            keys = keys.reshape(batch, blocks, self.block_size, self.idx_dim).mean(dim=2)
        else:
            keys = cache.block_keys
        queries = self.idx_wq(x).reshape(batch, length, self.idx_heads, self.idx_dim)
        scores = torch.einsum("bthd,bnd,h->btn", queries, keys, self.idx_head_weights)

        # 重复的聊天模板可能产生近乎同分的块。分段前向的浮点舍入不能决定选哪个块。
        # 在第 K 名的分数附近按块位置从早到晚补足名额，且只考虑已完成的因果前缀。
        block_ends = (torch.arange(blocks, device=x.device) + 1) * self.block_size - 1
        complete = block_ends[None, :] <= pos[:, None]
        scores = scores.masked_fill(~complete, -torch.inf)
        cutoff = scores.topk(self.top_k_blocks, dim=-1).values[..., -1:]
        tied = torch.isclose(scores, cutoff, rtol=1e-5, atol=1e-6) & complete
        selected = (scores > cutoff) & ~tied
        remaining = self.top_k_blocks - selected.sum(dim=-1, keepdim=True)
        selected |= tied & (tied.cumsum(dim=-1, dtype=torch.int32) <= remaining)
        visible = torch.zeros((batch, length, total), dtype=torch.bool, device=x.device)
        visible[:, :, : blocks * self.block_size] = selected.repeat_interleave(self.block_size, dim=-1)

        # 逐行补上尚未凑满一块的因果前缀。在完整块的末尾仍保留查询自身。
        tail_start = ((pos + 1) // self.block_size) * self.block_size
        visible |= causal & (key_pos[None, :] >= torch.minimum(tail_start, pos)[:, None])
        return visible[:, None]

    def forward(self, x: Tensor, cache: KVCache | None = None) -> Tensor:
        batch, length, _ = x.shape
        q = self.w_q(x).reshape(batch, length, self.num_q_heads, self.head_dim).transpose(1, 2)
        k = self.w_k(x).reshape(batch, length, self.num_kv_heads, self.head_dim).transpose(1, 2)
        v = self.w_v(x).reshape(batch, length, self.num_kv_heads, self.head_dim).transpose(1, 2)
        past = cache.length if cache is not None else 0
        q = apply_partial_rope(q, self.rope_dim, self.rope_theta, start_pos=past)
        k = apply_partial_rope(k, self.rope_dim, self.rope_theta, start_pos=past)
        if cache is not None:
            # 短前缀也要积累索引键，以便跨过稀疏阈值时直接选块。
            k, v = cache.append(k, v, self.idx_wk(x), self.block_size)
        allowed = self._build_sparse_mask(x, cache)

        # 每组查询头共享一个 KV 头。合并组内的查询，避免为各头复制整段历史。
        groups = self.num_q_heads // self.num_kv_heads
        q = q.reshape(batch, self.num_kv_heads, groups * length, self.head_dim)
        scores = torch.matmul(q, k.transpose(-2, -1)) * (self.head_dim ** -0.5)
        scores = scores.view(batch, self.num_q_heads, length, k.size(-2))
        scores = scores.masked_fill(~allowed, torch.finfo(scores.dtype).min)
        weights = torch.softmax(scores, dim=-1).view(batch, self.num_kv_heads, groups * length, -1)
        context = torch.matmul(weights, v).view(batch, self.num_q_heads, length, self.head_dim)
        context = context.transpose(1, 2).reshape(batch, length, -1)
        return self.w_o(context)

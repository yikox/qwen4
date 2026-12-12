from contextlib import nullcontext

import torch
from torch import Tensor, nn

from ..blocks.ngram import Layer2NgramEmbedding
from ..cache import Qwen4Cache
from ..config import Qwen4Config
from ..ops.norm import ZeroCenteredRMSNorm
from .decoder import Qwen4DecoderLayer
from .mtp import MTPModule


class Qwen4ForCausalLM(nn.Module):
    """教学版因果语言模型。输入 [B,T]，返回所有位置的词表分数 [B,T,V]。"""

    def __init__(self, cfg: Qwen4Config, device: str | torch.device | None = None) -> None:
        super().__init__()
        # 保存模型配置，供初始化和前向计算使用。
        self.cfg = cfg

        # 未指定设备时沿用 PyTorch 当前默认设备。显式指定的设备只在创建本模型时生效。
        with torch.device(device) if device is not None else nullcontext():
            # B 是批量大小，T 是序列长度，D 是隐藏维度，S 是残差流数，V 是词表大小。
            # 词嵌入层从 vocab_size 个词条中查出每个 token ID 对应的 d_model 维向量。
            # [B, T] → [B, T, D]
            self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.d_model)

            # N-gram 嵌入层通过二元、三元词组哈希查表，补充局部上下文信息。
            # ngram_layer_idx 从 0 开始计数，默认在第 2 层前注入，设为 None 时关闭。
            # [B, T] → [B, T, D]
            self.ngram_emb = Layer2NgramEmbedding(cfg) if cfg.ngram_layer_idx is not None else None

            # 依次构建 num_layers 个解码层。层号 i 从 0 开始，用来按配置选择 GDN 或 QSA。
            # 每层还包含门控残差和 MoE，输入和输出均为 [B, T, S, D]。
            self.layers = nn.ModuleList(Qwen4DecoderLayer(cfg, i) for i in range(cfg.num_layers))

            # 对多路残差合并后的隐藏状态做 RMS 归一化，保持形状 [B, T, D]。
            # rms_norm_eps 加在均方值上，避免分母为零。
            self.final_norm = ZeroCenteredRMSNorm(cfg.d_model, cfg.rms_norm_eps)

            # 语言模型输出头将每个位置的隐藏状态投影为词表分数，bias=False 表示不使用偏置。
            # [B, T, D] → [B, T, V]
            self.lm_head = nn.Linear(cfg.d_model, cfg.vocab_size, bias=False)

            # 多 token 预测模块融合最后位置的隐藏状态和主干预测的下一个 token 的嵌入。
            # 两个输入的形状均为 [B, 1, D]。输出同形状的隐藏状态，复用 lm_head 为再下一个 token 打分。
            self.mtp = MTPModule(cfg)

    def _forward_layers(
        self,
        input_ids: Tensor,
        cache: Qwen4Cache | None,
        inputs_embeds: Tensor | None,
        layer_additions: tuple[Tensor, ...],
    ) -> Tensor:
        # [B,T,D] → [B,T,S,D]，各路从相同的词嵌入出发，随后由门控残差更新。
        # 图文输入已替换图像位置的嵌入，仍保留相同长度的 ID 供 N-gram 使用。
        hidden = self.embed_tokens(input_ids) if inputs_embeds is None else inputs_embeds
        streams = hidden.unsqueeze(2).expand(-1, -1, self.cfg.num_streams, -1)
        for idx, layer in enumerate(self.layers):
            # DeepStack 的各级特征依次加到前几层，文本位置的增量为零。
            if idx < len(layer_additions):
                streams = streams + layer_additions[idx].unsqueeze(2)
            if self.ngram_emb is not None and idx == self.cfg.ngram_layer_idx:
                streams = streams + self.ngram_emb(input_ids, cache=cache).unsqueeze(2)
            streams = layer(streams, cache=cache)
        return streams

    def forward(
        self,
        input_ids: Tensor,
        run_mtp: bool = False,
        *,
        cache: Qwen4Cache | None = None,
        last_logits_only: bool = False,
        inputs_embeds: Tensor | None = None,
        layer_additions: tuple[Tensor, ...] = (),
        mtp_excluded_ids: tuple[int, ...] = (),
    ) -> Tensor | tuple[Tensor, Tensor]:
        """传入缓存时自动进入推理模式，只输入新增位置。last_logits_only 仅为末位置计算分数。"""
        if input_ids.ndim != 2 or input_ids.size(1) == 0:
            raise ValueError("input_ids 应为 [批量, 序列长度]，序列长度至少为 1")
        if self.embed_tokens.weight.is_meta:
            raise RuntimeError("meta 设备仅用于检查结构。请在有足够内存的实际设备上构造模型后再运行。")
        if cache is not None and cache.batch_size is not None and input_ids.size(0) != cache.batch_size:
            raise ValueError("同一份推理缓存的批量大小必须保持不变")
        expected = (*input_ids.shape, self.cfg.d_model)
        if inputs_embeds is not None and inputs_embeds.shape != expected:
            raise ValueError("inputs_embeds 需要与 input_ids 对齐，形状为 [B,T,D]")
        if len(layer_additions) > len(self.layers) or any(x.shape != expected for x in layer_additions):
            raise ValueError("逐层附加特征应为 [B,T,D]，数量不能超过解码层数")

        # 直接调用模型和 Runtime 可以共用缓存。推理张量的原地写入必须在推理模式内完成。
        with torch.inference_mode() if cache is not None else nullcontext():
            streams = self._forward_layers(input_ids, cache, inputs_embeds, layer_additions)
            # Prefill 保存所有位置的历史，但只有末位置参与下一次选词。
            if last_logits_only:
                streams = streams[:, -1:]
            hidden = self.final_norm(streams.mean(dim=2))
            logits = self.lm_head(hidden)
            if cache is not None:
                cache.batch_size = input_ids.size(0)
                cache.seq_len += input_ids.size(1)
            if not run_mtp:
                return logits

            # MTP 复用词嵌入和输出头，结合最后一个隐状态和主干预测，草拟再下一个 token。
            next_scores = logits[:, -1:]
            if mtp_excluded_ids:
                # 图像占位符不参与生成，草稿应以实际选中的文本 token 为条件。
                next_scores = next_scores.clone()
                next_scores[..., list(mtp_excluded_ids)] = -torch.inf
            next_token = next_scores.argmax(dim=-1)
            draft = self.mtp(hidden[:, -1:], self.embed_tokens(next_token))
            return logits, self.lm_head(draft)

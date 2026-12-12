"""单图加文本的条件生成，视觉特征与文本嵌入共享同一条因果序列。"""

from contextlib import nullcontext

import torch
from torch import Tensor, nn

from ..cache import Qwen4Cache
from ..config import Qwen4Config, Qwen4MoeConfig, Qwen4MoeVisionConfig
from .causal_lm import Qwen4ForCausalLM
from .vision import Qwen4VisionModel


class Qwen4MoeForConditionalGeneration(nn.Module):
    """每个样本支持一张图片。无图输入和增量解码直接复用语言模型。"""

    def __init__(self, cfg: Qwen4MoeConfig, device: str | torch.device | None = None) -> None:
        super().__init__()
        if cfg.get("language_model_only") or not cfg.get("vision_config"):
            raise ValueError("图文模型需要启用 vision_config")
        self.cfg = cfg
        text = Qwen4Config.from_mapping(cfg)
        vision = Qwen4MoeVisionConfig(cfg.vision_config)
        vision.setdefault("out_hidden_size", text.d_model)
        if vision.out_hidden_size != text.d_model:
            raise ValueError("视觉 out_hidden_size 必须与文本隐藏维度相同")
        if len(vision.get("deepstack_visual_indexes") or []) > text.num_layers:
            raise ValueError("DeepStack 特征数量不能超过文本解码层数")

        # 图像占位 ID 必须在词表内。起止标记可成对省略。
        start, end = cfg.get("vision_start_token_id"), cfg.get("vision_end_token_id")
        if (start is None) != (end is None):
            raise ValueError("视觉起止标记必须同时指定")
        self.image_token_id = cfg.get("image_token_id")
        self.visual_token_ids = (self.image_token_id,) if start is None else (start, self.image_token_id, end)
        if any(type(i) is not int or not 0 <= i < text.vocab_size for i in self.visual_token_ids):
            raise ValueError("image_token_id 和视觉起止标记必须是词表内的整数 ID")
        if len(set(self.visual_token_ids)) != len(self.visual_token_ids):
            raise ValueError("图像占位和视觉起止标记不能使用同一个 ID")

        self.visual = Qwen4VisionModel(vision, device=device)
        self.language_model = Qwen4ForCausalLM(text, device=device)

    @property
    def embed_tokens(self) -> nn.Embedding:
        """让 Runtime 从实际词嵌入读取词表大小和当前设备。"""
        return self.language_model.embed_tokens

    def _image_positions(self, input_ids: Tensor, count: int) -> tuple[Tensor, Tensor]:
        """默认在提示词前插入图像，也允许分词器预先放好一段连续的占位 ID。"""
        mask = input_ids == self.image_token_id
        if mask.any():
            starts = mask[:, 0].long() + (mask[:, 1:] & ~mask[:, :-1]).sum(dim=1)
            if (starts != 1).any() or (mask.sum(dim=1) != count).any():
                raise ValueError(f"每个样本应有连续的 {count} 个图像占位 token")
            return input_ids, mask

        prefix = [self.image_token_id] * count
        if len(self.visual_token_ids) == 3:
            start, _, end = self.visual_token_ids
            prefix = [start, *prefix, end]
        image_ids = input_ids.new_tensor(prefix).expand(input_ids.size(0), -1)
        input_ids = torch.cat((image_ids, input_ids), dim=1)
        return input_ids, input_ids == self.image_token_id

    def forward(
        self,
        input_ids: Tensor,
        pixel_values: Tensor | None = None,
        *,
        cache: Qwen4Cache | None = None,
        last_logits_only: bool = False,
        run_mtp: bool = False,
    ) -> Tensor | tuple[Tensor, Tensor]:
        """pixel_values 为预处理后的 [B,C,H,W]。完整输出和缓存长度均包含图像位置。"""
        if pixel_values is None:
            return self.language_model(
                input_ids, run_mtp, cache=cache, last_logits_only=last_logits_only,
                mtp_excluded_ids=self.visual_token_ids,
            )
        if cache is not None and cache.seq_len:
            raise ValueError("图片只能在首次 prefill 时传入，decode 直接复用缓存")
        if input_ids.ndim != 2 or not input_ids.size(1):
            raise ValueError("图文输入需要非空的 [B,T] 文本 token")
        if pixel_values.ndim != 4 or pixel_values.size(0) != input_ids.size(0):
            raise ValueError("pixel_values 应为 [B,C,H,W]，每条文本对应一张图片")
        if self.embed_tokens.weight.is_meta:
            raise RuntimeError("meta 设备仅用于检查结构，无法执行图文前向")

        with torch.inference_mode() if cache is not None else nullcontext():
            features, deepstack = self.visual(pixel_values)
            input_ids, mask = self._image_positions(input_ids, features.size(1))
            # 主视觉特征替换占位嵌入。中间特征在相同位置注入，文本位置保持为零。
            embeddings = self.embed_tokens(input_ids)
            positions = mask.unsqueeze(-1)
            embeddings = embeddings.masked_scatter(positions, features.to(embeddings))
            additions = tuple(
                torch.zeros_like(embeddings).masked_scatter_(positions, feature.to(embeddings))
                for feature in deepstack
            )
            return self.language_model(
                input_ids, run_mtp, cache=cache, last_logits_only=last_logits_only,
                inputs_embeds=embeddings, layer_additions=additions, mtp_excluded_ids=self.visual_token_ids,
            )

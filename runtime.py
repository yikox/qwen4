"""单条文本或单图加文本的自回归推理。"""

from dataclasses import dataclass

import torch
from torch import Tensor

from .cache import Qwen4Cache
from .config import Qwen4MoeVisionConfig
from .image_processor import ImageInput, Qwen4ImageProcessor
from .model.conditional_generation import Qwen4MoeForConditionalGeneration
from .tokenizer import Tokenizer


@dataclass
class GenerationStats:
    generated_tokens: int = 0
    drafted_tokens: int = 0
    accepted_tokens: int = 0
    model_calls: int = 0

    @property
    def acceptance_rate(self) -> float:
        return self.accepted_tokens / self.drafted_tokens if self.drafted_tokens else 0.0


class Qwen4Runtime:
    """把文本编码、模型前向、贪心选词和解码串成一次生成。"""

    def __init__(self, model: torch.nn.Module, tokenizer: Tokenizer) -> None:
        self.model = model.eval()
        self.tokenizer = tokenizer
        self._official = getattr(getattr(model, "config", None), "model_type", None) == "qwen4_moe"
        self.image_processor = None
        if self._official:
            vision = Qwen4MoeVisionConfig(model.config.vision_config.to_dict())
            self.image_processor = Qwen4ImageProcessor(vision)
        elif isinstance(model, Qwen4MoeForConditionalGeneration):
            self.image_processor = Qwen4ImageProcessor(model.cfg.vision_config)

    @torch.no_grad()
    def prepare_inputs(
        self, prompt: str, image: ImageInput | None = None
    ) -> tuple[Tensor, Tensor | None]:
        """返回文本 ID [1,T] 和可选的图像像素 [1,C,H,W]，不执行模型前向。"""
        # 每次读取模型当前的设备和精度，兼容构造 Runtime 后再移动模型。
        embedding = (self.model.get_input_embeddings() if self._official else self.model.embed_tokens).weight
        if embedding.is_meta:
            raise RuntimeError("meta 模型仅用于检查结构，无法生成文本")

        prompt_ids = self.tokenizer.encode(prompt)
        if not prompt_ids:
            raise ValueError("提示词编码后至少需要一个 token")
        if any(not 0 <= token_id < embedding.size(0) for token_id in prompt_ids):
            raise ValueError("提示词的 token ID 超出模型词表，请检查分词器是否与模型匹配")

        input_ids = torch.tensor([prompt_ids], dtype=torch.long, device=embedding.device)
        if image is None:
            return input_ids, None
        if self.image_processor is None:
            raise ValueError("图片输入需要 Qwen4MoeForConditionalGeneration 图文模型")
        return input_ids, self.image_processor(image).to(embedding)

    @torch.inference_mode()
    def prefill(
        self, input_ids: Tensor, cache: Qwen4Cache, *, pixel_values: Tensor | None = None
    ) -> Tensor:
        """处理已准备好的提示张量，建立缓存并返回首个新 token 的分数 [B,V]。"""
        if self._official:
            raise ValueError("官方模型的缓存由 Transformers 管理，请使用 generate")
        if cache.seq_len:
            raise ValueError("prefill 需要一份空缓存")
        if pixel_values is None:
            return self.model(input_ids, cache=cache, last_logits_only=True)[:, -1, :]
        if not isinstance(self.model, Qwen4MoeForConditionalGeneration):
            raise ValueError("图片输入需要 Qwen4MoeForConditionalGeneration 图文模型")
        if input_ids.ndim != 2 or input_ids.size(0) != 1:
            raise ValueError("Runtime 一次只接受一张图片和一条提示词")
        if not isinstance(pixel_values, Tensor) or pixel_values.ndim != 4 or pixel_values.size(0) != 1:
            raise ValueError("pixel_values 必须是单张图像的 [1,C,H,W] Tensor")
        embedding = self.model.embed_tokens.weight
        if pixel_values.device != embedding.device or pixel_values.dtype != embedding.dtype:
            raise ValueError("pixel_values 必须与模型的设备和精度一致")
        return self.model(
            input_ids, pixel_values=pixel_values, cache=cache, last_logits_only=True
        )[:, -1, :]

    @torch.inference_mode()
    def decode(self, token: Tensor, cache: Qwen4Cache) -> Tensor:
        """只处理上次选出的一个 token [B,1]，更新缓存并返回下一步分数 [B,V]。"""
        if self._official:
            raise ValueError("官方模型的缓存由 Transformers 管理，请使用 generate")
        if not cache.seq_len:
            raise ValueError("decode 前需要先调用 prefill")
        if token.ndim != 2 or token.size(1) != 1:
            raise ValueError("decode 每次只接受 [批量, 1] 的 token")
        return self.model(token, cache=cache)[:, 0, :]

    @staticmethod
    def sample(logits: Tensor) -> Tensor:
        """对 [B,V] 做贪心选择，保留长度维，返回 [B,1]。"""
        return logits.argmax(dim=-1, keepdim=True)

    @staticmethod
    def _stop_ids(tokenizer: Tokenizer) -> set[int]:
        eos = getattr(tokenizer, "eos_token_id", None)
        return {eos} if isinstance(eos, int) else set(eos or ())

    def _mask_visual(self, scores: Tensor) -> Tensor:
        if self.image_processor is not None:
            scores[:, list(self.model.visual_token_ids)] = -torch.inf
        return scores

    def _mtp_last(
        self, input_ids: Tensor, cache: Qwen4Cache, pixel_values: Tensor | None = None
    ) -> tuple[Tensor, Tensor]:
        kwargs = {"cache": cache, "last_logits_only": True, "run_mtp": True}
        if pixel_values is not None:
            kwargs["pixel_values"] = pixel_values
        logits, draft = self.model(input_ids, **kwargs)
        return logits[:, -1, :], draft[:, -1, :]

    @torch.inference_mode()
    def generate(
        self, prompt: str, max_new_tokens: int = 128, *, image: ImageInput | None = None,
        use_mtp: bool = False, stats: GenerationStats | None = None,
    ) -> str:
        """返回新增文本。启用 MTP 后仍由主干贪心结果决定每个 token。"""
        generated = self.generate_ids(prompt, max_new_tokens, image=image, use_mtp=use_mtp, stats=stats)
        return self.tokenizer.decode(generated) if generated else ""

    @torch.inference_mode()
    def generate_ids(
        self, prompt: str, max_new_tokens: int = 128, *, image: ImageInput | None = None,
        use_mtp: bool = False, stats: GenerationStats | None = None,
    ) -> list[int]:
        """只返回新 token 的 ID，便于精确对比贪心与推测解码。"""
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens 不能为负数")
        if stats is not None:
            stats.generated_tokens = stats.drafted_tokens = stats.accepted_tokens = stats.model_calls = 0
        if max_new_tokens == 0:
            return []

        ids, pixels = self.prepare_inputs(prompt, image)
        stop_ids = self._stop_ids(self.tokenizer)
        if self._official:
            from .official import generate_official
            generated = generate_official(self.model, ids, pixels, stop_ids, max_new_tokens, use_mtp, stats)
        else:
            counts = stats if stats is not None else GenerationStats()
            generated = self._generate_ids(ids, pixels, stop_ids, max_new_tokens, use_mtp, counts)
            counts.generated_tokens = len(generated)
        return generated

    def _generate_ids(
        self, ids: Tensor, pixels: Tensor | None, stop_ids: set[int], limit: int,
        use_mtp: bool, stats: GenerationStats,
    ) -> list[int]:
        cache = Qwen4Cache()
        generated = []
        if use_mtp and limit > 2:
            logits, draft_logits = self._mtp_last(ids, cache, pixels)
        else:
            logits = self.prefill(ids, cache, pixel_values=pixels)
        stats.model_calls += 1
        while len(generated) < limit:
            token = self.sample(self._mask_visual(logits))
            token_id = token.item()
            if token_id in stop_ids:
                break
            generated.append(token_id)
            remaining = limit - len(generated)
            if not remaining:
                break
            if not use_mtp or remaining == 1:
                logits = self.decode(token, cache)
                stats.model_calls += 1
                continue

            # 一次计算两个位置，首位置验证草稿，末位置给出接受后的下一步。
            point = cache.checkpoint()
            draft = self.sample(self._mask_visual(draft_logits))
            pair = torch.cat((token, draft), dim=1)
            scores, next_draft = self.model(pair, run_mtp=True, cache=cache)
            stats.model_calls += 1
            stats.drafted_tokens += 1
            verified = self.sample(self._mask_visual(scores[:, 0]))
            accepted = torch.equal(verified, draft)
            if accepted:
                stats.accepted_tokens += 1
            else:
                cache.rollback(point)
            verified_id = verified.item()
            if verified_id in stop_ids:
                break
            generated.append(verified_id)
            if accepted:
                logits, draft_logits = scores[:, 1], next_draft[:, -1]
            else:
                # 即使草稿错误，主干也已经给出了正确的第二个 token。
                # 一起提交两个已确定的位置，避免下一轮再次预测同一个 token。
                correct_pair = torch.cat((token, verified), dim=1)
                logits, draft_logits = self._mtp_last(correct_pair, cache)
                stats.model_calls += 1
        return generated

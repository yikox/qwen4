"""单条文本或单图加文本的自回归推理。"""

import torch
from torch import Tensor

from .cache import Qwen4Cache
from .image_processor import ImageInput, Qwen4ImageProcessor
from .model.causal_lm import Qwen4ForCausalLM
from .model.conditional_generation import Qwen4MoeForConditionalGeneration
from .tokenizer import Tokenizer


class Qwen4Runtime:
    """把文本编码、模型前向、贪心选词和解码串成一次生成。"""

    def __init__(self, model: Qwen4ForCausalLM | Qwen4MoeForConditionalGeneration, tokenizer: Tokenizer) -> None:
        self.model = model.eval()
        self.tokenizer = tokenizer
        self.image_processor = None
        if isinstance(model, Qwen4MoeForConditionalGeneration):
            self.image_processor = Qwen4ImageProcessor(model.cfg.vision_config)

    @torch.no_grad()
    def prepare_inputs(
        self, prompt: str, image: ImageInput | None = None
    ) -> tuple[Tensor, Tensor | None]:
        """返回文本 ID [1,T] 和可选的图像像素 [1,C,H,W]，不执行模型前向。"""
        # 每次读取模型当前的设备和精度，兼容构造 Runtime 后再移动模型。
        embedding = self.model.embed_tokens.weight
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
        if not cache.seq_len:
            raise ValueError("decode 前需要先调用 prefill")
        if token.ndim != 2 or token.size(1) != 1:
            raise ValueError("decode 每次只接受 [批量, 1] 的 token")
        return self.model(token, cache=cache)[:, 0, :]

    @staticmethod
    def sample(logits: Tensor) -> Tensor:
        """对 [B,V] 做贪心选择，保留长度维，返回 [B,1]。"""
        return logits.argmax(dim=-1, keepdim=True)

    @torch.inference_mode()
    def generate(self, prompt: str, max_new_tokens: int = 128, *, image: ImageInput | None = None) -> str:
        """图片可为文件路径、PIL 图片或 [C,H,W] 张量。仅返回新增文本。"""
        if max_new_tokens < 0:
            raise ValueError("max_new_tokens 不能为负数")
        if max_new_tokens == 0:
            return ""

        input_ids, pixel_values = self.prepare_inputs(prompt, image)
        eos = getattr(self.tokenizer, "eos_token_id", None)
        stop_ids = {eos} if isinstance(eos, int) else set(eos or ())
        generated: list[int] = []

        cache = Qwen4Cache()
        logits = self.prefill(input_ids, cache, pixel_values=pixel_values)
        for step in range(max_new_tokens):
            if self.image_processor is not None:
                # 图像占位和边界标记只供输入使用，避免演示分词器收到词表外的 ID。
                logits[:, self.model.visual_token_ids] = -torch.inf
            next_token = self.sample(logits)
            token_id = next_token.item()
            if token_id in stop_ids:
                break
            generated.append(token_id)
            if step + 1 < max_new_tokens:
                logits = self.decode(next_token, cache)

        # 整段解码，避免把一个字符对应的多个 token 拆开处理。
        return self.tokenizer.decode(generated) if generated else ""

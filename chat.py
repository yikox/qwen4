"""纯文本多轮会话。每个会话独占一份推理缓存，模型和分词器可以共享。"""

from dataclasses import dataclass

from .cache import Qwen4Cache
from .runtime import GenerationStats, Qwen4Runtime


@dataclass
class _Turn:
    user: str
    assistant: str
    ids: list[int]


def _message(role: str, content: str) -> str:
    """ChatML 格式的完整消息。角色边界由模板统一添加。"""
    if "<|im_start|>" in content or "<|im_end|>" in content:
        raise ValueError("消息正文包含 ChatML 角色分隔符")
    return f"<|im_start|>{role}\n{content}<|im_end|>\n"


class ChatSession:
    """按整轮管理历史，只将缓存尚未处理的 token 送入模型。"""

    def __init__(
        self, runtime: Qwen4Runtime, *, system: str | None = None, max_context_tokens: int = 2048,
    ) -> None:
        if max_context_tokens <= 0:
            raise ValueError("max_context_tokens 必须为正数")
        self.runtime = runtime
        self.max_context_tokens = max_context_tokens
        self._system = system
        encode = runtime.tokenizer.encode
        self._system_ids = encode(_message("system", system)) if system else []
        self._end = encode("<|im_end|>")
        self._suffix = self._end + encode("\n")
        self.reset()

    def reset(self) -> None:
        """清空所有问答和各层推理状态，保留系统提示。"""
        self._turns: list[_Turn] = []
        self._cache = Qwen4Cache()
        self.last_reply_ids: tuple[int, ...] = ()
        self.reused_tokens = 0

    @property
    def messages(self) -> list[dict[str, str]]:
        """返回当前上下文中的消息副本，不包含已移出的轮次。"""
        messages = []
        if self._system:
            messages.append({"role": "system", "content": self._system})
        for turn in self._turns:
            messages.append({"role": "user", "content": turn.user})
            messages.append({"role": "assistant", "content": turn.assistant})
        return messages

    def _history(self, required: int) -> list[_Turn]:
        """为系统提示、当前问题及完整答复预算留出空间，保留最近连续的整轮问答。"""
        available = self.max_context_tokens - len(self._system_ids) - required
        if available < 0:
            raise ValueError("系统提示、问题和预留回复超出上下文长度，请缩短输入或减少生成长度")
        start = len(self._turns)
        while start and len(self._turns[start - 1].ids) <= available:
            start -= 1
            available -= len(self._turns[start].ids)
        return self._turns[start:]

    def chat(self, text: str, max_new_tokens: int = 128, *, use_mtp: bool = False) -> str:
        """生成并记录一轮问答。失败时保留上一轮的消息及缓存。"""
        if not text.strip():
            raise ValueError("用户消息不能为空")
        if max_new_tokens <= 0:
            raise ValueError("max_new_tokens 必须为正数")
        tokenizer = self.runtime.tokenizer
        question = tokenizer.encode(_message("user", text) + "<|im_start|>assistant\n")
        history = self._history(len(question) + max_new_tokens + len(self._suffix))

        # 移除旧轮次后，RoPE 位置和递推状态都发生变化，必须从保留的历史重建。
        cache = self._cache if len(history) == len(self._turns) else Qwen4Cache()
        prompt = self._system_ids.copy()
        for turn in history:
            prompt.extend(turn.ids)
        prompt.extend(question)
        reused = cache.seq_len
        ids = self.runtime._input_tensor(prompt[reused:])
        point = cache.checkpoint()
        try:
            reply = self.runtime._generate_ids(
                ids, None, max_new_tokens, use_mtp, GenerationStats(),
                cache=cache, stop_sequence=self._end,
            )
            answer = tokenizer.decode(reply) if reply else ""
        except (Exception, KeyboardInterrupt):
            cache.rollback(point)
            raise

        # 截断的 UTF-8 或 BPE 片段经过解码再编码可能改变 ID，续聊直接使用原始序列。
        history.append(_Turn(text, answer, question + reply + self._suffix))
        self._turns = history
        self._cache = cache
        self.last_reply_ids = tuple(reply)
        self.reused_tokens = reused
        return answer

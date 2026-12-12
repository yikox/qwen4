"""Runtime 的分词接口和无需外部词表的字符级演示。"""

from typing import Protocol


class Tokenizer(Protocol):
    """分词器需与模型使用相同的词表。没有结束符时可将 eos_token_id 设为 None。"""

    eos_token_id: int | list[int] | None

    def encode(self, text: str) -> list[int]: ...

    def decode(self, token_ids: list[int]) -> str: ...


class DemoTokenizer:
    """从示例文本中按首次出现的顺序建立字符表，仅供随机初始化的小模型演示。"""

    eos_token_id = 0

    def __init__(self, characters: str) -> None:
        # 0 留给结束符。每个不同的字符从 1 开始分配一个固定 ID。
        self._tokens = ["", *dict.fromkeys(characters)]
        self._ids = {char: idx for idx, char in enumerate(self._tokens)}
        self.vocab_size = len(self._tokens)

    def encode(self, text: str) -> list[int]:
        try:
            return [self._ids[char] for char in text]
        except KeyError as exc:
            raise ValueError(f"字符 {exc.args[0]!r} 不在演示词表中") from exc

    def decode(self, token_ids: list[int]) -> str:
        return "".join(self._tokens[idx] for idx in token_ids)

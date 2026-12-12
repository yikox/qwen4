"""教学字符词表、UTF-8 字节词表和本地 Qwen4 分词器。"""

import base64
import json
from pathlib import Path
from typing import Protocol


class Tokenizer(Protocol):
    """分词器需与模型使用相同的词表。没有结束符时可将 eos_token_id 设为 None。"""

    eos_token_id: int | list[int] | None

    def encode(self, text: str) -> list[int]: ...

    def decode(self, token_ids: list[int]) -> str: ...


class ByteTokenizer:
    """交互演示使用固定的 UTF-8 字节表，后续输入新字符也无需改变模型词表。"""

    eos_token_id = 0
    vocab_size = 257

    def encode(self, text: str) -> list[int]:
        return [byte + 1 for byte in text.encode("utf-8")]

    def decode(self, token_ids: list[int]) -> str:
        data = bytes(token - 1 for token in token_ids if token != self.eos_token_id)
        return data.decode("utf-8", errors="replace")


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


# 分别匹配英文缩写、文字、单个数字、标点和空白，保持官方 BPE 的分段边界。
_QWEN4_PATTERN = (
    r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}"
    r"| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
)


class Qwen4Tokenizer:
    """本地 Qwen4 BPE 分词器；后端依赖在加载时才导入。"""

    def __init__(self, backend, vocab_size: int, eos_token_id: int | list[int] | None, *, backend_kind: str):
        self._backend = backend
        self.vocab_size = vocab_size
        self.eos_token_id = eos_token_id
        self._backend_kind = backend_kind

    def encode(self, text: str) -> list[int]:
        if not isinstance(text, str):
            raise TypeError("text 必须是字符串")
        if self._backend_kind == "tiktoken":
            return list(self._backend.encode(text, allowed_special="all"))
        return list(self._backend.encode(text, add_special_tokens=False).ids)

    def decode(self, token_ids: list[int]) -> str:
        if any(type(i) is not int or not 0 <= i < self.vocab_size for i in token_ids):
            raise ValueError("新增 token ID 超出分词器词表，请检查权重与分词器是否匹配")
        try:
            if self._backend_kind == "tiktoken":
                return self._backend.decode(list(token_ids))
            invalid = [token_id for token_id in token_ids if self._backend.id_to_token(token_id) is None]
            if invalid:
                raise ValueError(f"词表中不存在 token ID: {invalid}")
            return self._backend.decode(list(token_ids), skip_special_tokens=False)
        except (ValueError, IndexError, OverflowError, KeyError) as exc:
            raise ValueError(f"无效的 token ID: {exc}") from exc


def _read_json(path: Path) -> dict:
    try:
        with path.open(encoding="utf-8") as stream:
            value = json.load(stream)
    except (OSError, json.JSONDecodeError) as exc:
        raise ValueError(f"无法读取 {path.name}: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{path.name} 必须是 JSON 对象")
    return value


def _eos_id(model_dir: Path, tokenizer_config: dict, text_config: dict, token_to_id) -> int | list[int] | None:
    generation_path = model_dir / "generation_config.json"
    value = _read_json(generation_path).get("eos_token_id") if generation_path.exists() else None
    if value is None:
        value = tokenizer_config.get("eos_token_id")
    if value is None:
        token = tokenizer_config.get("eos_token")
        if isinstance(token, dict):
            token = token.get("content")
        if isinstance(token, str):
            value = token_to_id(token)
    if value is None:
        value = text_config.get("eos_token_id")
    if isinstance(value, list):
        if not all(type(item) is int and item >= 0 for item in value):
            raise ValueError("eos_token_id 必须是非负整数或整数列表")
        return value
    if type(value) is int and value >= 0:
        return value
    if value is not None:
        raise ValueError("eos_token_id 必须是非负整数或整数列表")
    return None


def _load_ranks(path: Path) -> dict[bytes, int]:
    ranks: dict[bytes, int] = {}
    try:
        with path.open("rb") as stream:
            for line_number, raw_line in enumerate(stream, 1):
                encoded, separator, rank_text = raw_line.rstrip(b"\r\n").partition(b" ")
                if not separator:
                    raise ValueError(f"第 {line_number} 行格式错误")
                piece = base64.b64decode(encoded, validate=True)
                rank = int(rank_text)
                if not piece or piece in ranks or rank < 0:
                    raise ValueError(f"第 {line_number} 行的词元或编号无效")
                ranks[piece] = rank
    except (OSError, ValueError) as exc:
        raise ValueError(f"无效的 tiktoken.model: {exc}") from exc
    if not ranks or len(set(ranks.values())) != len(ranks):
        raise ValueError("tiktoken.model 为空或包含重复编号")
    return ranks


def load_tokenizer(model_dir: str | Path) -> Qwen4Tokenizer:
    """从本地模型目录加载官方 tiktoken.model 或兼容 tokenizer.json。"""
    model_dir = Path(model_dir)
    if not model_dir.is_dir():
        raise FileNotFoundError(f"模型目录不存在: {model_dir}")
    config_path = model_dir / "tokenizer_config.json"
    compat_dir = model_dir / "tokenizer-compat"
    compat_config_path = compat_dir / "tokenizer_config.json"
    config = _read_json(config_path) if config_path.exists() else (
        _read_json(compat_config_path) if compat_config_path.exists() else {}
    )
    model_config_path = model_dir / "config.json"
    model_config = _read_json(model_config_path) if model_config_path.exists() else {}
    text_config = model_config.get("text_config", model_config)

    model_path = model_dir / "tiktoken.model"
    if model_path.is_file():
        try:
            from tiktoken import Encoding
        except ImportError as exc:
            raise ImportError("加载 tiktoken.model 需要安装 tiktoken") from exc
        try:
            ranks = _load_ranks(model_path)
            special = {}
            for key, entry in config.get("added_tokens_decoder", {}).items():
                if isinstance(entry, dict):
                    special[str(entry["content"])] = int(key)
            configured_vocab = text_config.get("vocab_size", 0)
            occupied_ids = set(special.values())
            if len(occupied_ids) != len(special) or occupied_ids.intersection(ranks.values()):
                raise ValueError("特殊 token 编号重复或与 BPE 词表冲突")
            for token_id in range(max(ranks.values()) + 1, configured_vocab):
                if token_id not in occupied_ids:
                    special[f"<|reserved_token_{token_id}|>"] = token_id
            encoding = Encoding(
                name="qwen4-local",
                pat_str=config.get("pretokenize_regex") or _QWEN4_PATTERN,
                mergeable_ranks=ranks,
                special_tokens=special,
            )
        except (ValueError, KeyError, TypeError) as exc:
            raise ValueError(f"无效的 Qwen4 tiktoken.model: {exc}") from exc
        eos = _eos_id(model_dir, config, text_config, special.get)
        return Qwen4Tokenizer(encoding, encoding.n_vocab, eos, backend_kind="tiktoken")

    candidates = [model_dir / "tokenizer-compat" / "tokenizer.json", model_dir / "tokenizer.json"]
    json_path = next((path for path in candidates if path.is_file()), None)
    if json_path is None:
        raise FileNotFoundError(f"未找到 tiktoken.model 或兼容 tokenizer.json: {model_dir}")
    try:
        from tokenizers import Tokenizer
    except ImportError as exc:
        raise ImportError("加载 tokenizer.json 需要安装 tokenizers") from exc
    try:
        backend = Tokenizer.from_file(str(json_path))
        vocab_size = backend.get_vocab_size(with_added_tokens=True)
    except (ValueError, OSError) as exc:
        raise ValueError(f"无效的 tokenizer.json: {exc}") from exc
    eos = _eos_id(model_dir, config, text_config, backend.token_to_id)
    return Qwen4Tokenizer(backend, vocab_size, eos, backend_kind="tokenizers")

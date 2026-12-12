"""Qwen4 教学模型参数，以及保留原始字段的 Qwen4-MoE 配置。"""

import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, ClassVar


@dataclass
class Qwen4Config:
    """默认使用教程的四层小模型。可直接构造，也可从 config.json 读取。"""

    vocab_size: int = 1024
    d_model: int = 128
    num_layers: int = 4
    layer_types: list[str] | None = None
    rms_norm_eps: float = 1e-6

    # GDN 每组查询和键可以对应多个值头。
    gdn_num_qk_heads: int = 4
    gdn_num_v_heads: int = 8
    gdn_head_dim: int = 16
    gdn_conv_kernel: int = 4

    # QSA 主注意力、局部旋转和微块索引器。
    qsa_num_q_heads: int = 4
    qsa_num_kv_heads: int = 2
    qsa_head_dim: int = 32
    qsa_rope_dim: int = 8
    rope_theta: float = 10000.0
    qsa_idx_heads: int = 4
    qsa_idx_dim: int = 16
    qsa_block_size: int = 4
    qsa_top_k_blocks: int = 8

    num_streams: int = 4
    gr_rank: int = 32
    num_experts: int = 16
    top_k_experts: int = 4
    moe_ffn_dim: int = 64

    # 层号从 0 开始，None 表示关闭 N-gram 注入。
    ngram_layer_idx: int | None = 1
    ngram_table_size: int = 4096
    ngram_embed_dim: int = 16
    ngram_num_hashes: int = 8

    def __post_init__(self) -> None:
        for name, value in vars(self).items():
            if name in {"layer_types", "ngram_layer_idx", "qsa_rope_dim"}:
                continue
            if value <= 0:
                raise ValueError(f"{name} 必须为正数")
        if self.layer_types is not None:
            if len(self.layer_types) != self.num_layers:
                raise ValueError("layer_types 的长度必须等于 num_layers")
            if set(self.layer_types) - {"linear_attention", "full_attention"}:
                raise ValueError("layer_types 中包含未知的注意力类型")
        if self.gdn_num_v_heads % self.gdn_num_qk_heads:
            raise ValueError("GDN 值头数必须是查询头数的整数倍")
        if self.qsa_num_q_heads % self.qsa_num_kv_heads:
            raise ValueError("QSA 查询头数必须是键值头数的整数倍")
        if self.d_model % self.qsa_num_q_heads:
            raise ValueError("MTP 要求 d_model 能被 qsa_num_q_heads 整除")
        if not 0 <= self.qsa_rope_dim <= self.qsa_head_dim or self.qsa_rope_dim % 2:
            raise ValueError("qsa_rope_dim 必须是头维度内的非负偶数")
        if self.top_k_experts > self.num_experts:
            raise ValueError("top_k_experts 不能超过 num_experts")
        if self.ngram_layer_idx is not None and not 0 <= self.ngram_layer_idx < self.num_layers:
            raise ValueError("ngram_layer_idx 必须指向有效的解码层，或设为 None")

    @classmethod
    def from_json_file(cls, path: str | Path) -> "Qwen4Config":
        """支持教程字段，也支持官方完整配置或单独的文本配置。"""
        return cls.from_mapping(read_config(path))

    @classmethod
    def from_mapping(cls, raw: dict[str, Any]) -> "Qwen4Config":
        text = raw.get("text_config", raw)
        if not isinstance(text, dict):
            raise ValueError("text_config 必须是 JSON 对象")
        return cls.from_text_config(Qwen4MoeTextConfig(text))

    @classmethod
    def from_text_config(cls, text: "Qwen4MoeTextConfig") -> "Qwen4Config":
        """纯文本和图文模型共用同一套教学字段与原始字段映射。"""
        if "hidden_size" not in text:
            metadata = {"model_type", "architectures", "transformers_version"}
            return cls(**{key: value for key, value in text.items() if key not in metadata})
        rope = text.rope_parameters
        block_size = text.indexer_compress_ratio
        if block_size <= 0 or text.indexer_budget % block_size:
            raise ValueError("索引预算必须能被微块大小整除")
        if text.linear_key_head_dim != text.linear_value_head_dim:
            raise ValueError("教学版 GDN 要求键头和值头维度相同")
        if text.ngram_size != 3 or len(text.ple_layer_ids) > 1:
            raise ValueError("教学版支持在一层注入二元、三元 N-gram")
        hash_heads = 2 * text.heads_per_ngram
        if hash_heads <= 0 or text.ple_embed_dim % hash_heads:
            raise ValueError("ple_embed_dim 必须能被 N-gram 哈希头总数整除")
        return cls(
            vocab_size=text.vocab_size,
            d_model=text.hidden_size,
            num_layers=text.num_hidden_layers,
            layer_types=text.layer_types,
            rms_norm_eps=text.rms_norm_eps,
            gdn_num_qk_heads=text.linear_num_key_heads,
            gdn_num_v_heads=text.linear_num_value_heads,
            gdn_head_dim=text.linear_key_head_dim,
            gdn_conv_kernel=text.linear_conv_kernel_dim,
            qsa_num_q_heads=text.num_attention_heads,
            qsa_num_kv_heads=text.num_key_value_heads,
            qsa_head_dim=text.head_dim,
            qsa_rope_dim=int(text.head_dim * rope.get("partial_rotary_factor", 1.0)),
            rope_theta=rope.rope_theta,
            qsa_idx_heads=text.indexer_n_heads,
            qsa_idx_dim=text.indexer_head_dim,
            qsa_block_size=block_size,
            qsa_top_k_blocks=text.indexer_budget // block_size,
            num_streams=text.hc_count,
            gr_rank=text.hc_lowrank,
            num_experts=text.num_experts,
            top_k_experts=text.num_experts_per_tok,
            moe_ffn_dim=text.moe_intermediate_size,
            ngram_layer_idx=text.ple_layer_ids[0] - 1 if text.ple_layer_ids else None,
            ngram_table_size=text.ngram_vocab_size_base,
            ngram_embed_dim=text.ple_embed_dim // hash_heads,
            ngram_num_hashes=text.heads_per_ngram,
        )


class ConfigDict(dict[str, Any]):
    """支持属性和字典两种访问方式的配置映射。"""

    _subconfigs: ClassVar[dict[str, type["ConfigDict"]]] = {}

    def __init__(self, /, *args: Any, **kwargs: Any) -> None:
        super().__init__()
        self.update(*args, **kwargs)

    def __getattr__(self, name: str) -> Any:
        try:
            return self[name]
        except KeyError as exc:
            raise AttributeError(name) from exc

    def __setattr__(self, name: str, value: Any) -> None:
        self[name] = value

    def __setitem__(self, key: str, value: Any) -> None:
        if isinstance(value, dict):
            config_type = self._subconfigs.get(key, ConfigDict)
            if not isinstance(value, config_type):
                value = config_type(value)
        super().__setitem__(key, value)

    def update(self, /, *args: Any, **kwargs: Any) -> None:
        for key, value in dict(*args, **kwargs).items():
            self[key] = value


def read_config(path: str | Path) -> dict[str, Any]:
    """读取 UTF-8 JSON 配置，并要求根节点为对象。"""
    with Path(path).open("r", encoding="utf-8") as file:
        config = json.load(file)
    if not isinstance(config, dict):
        raise ValueError("配置 JSON 根节点必须是对象")
    return config


class Qwen4MoeTextConfig(ConfigDict):
    """文本配置。字段注解用于提示，实际值由 JSON 提供。"""

    # 标识与词表
    bos_token_id: int
    dtype: str
    eos_token_id: int | list[int]
    model_type: str
    pad_token_id: int | None
    vocab_size: int
    tie_word_embeddings: bool
    use_cache: bool

    # 主干、注意力与激活
    hidden_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    hidden_act: str
    attention_bias: bool
    attention_dropout: float
    initializer_range: float
    rms_norm_eps: float
    max_position_embeddings: int
    layer_types: list[str]
    full_attention_interval: int
    partial_rotary_factor: float
    rope_parameters: ConfigDict

    # 线性注意力
    linear_conv_kernel_dim: int
    linear_key_head_dim: int
    linear_num_key_heads: int
    linear_num_value_heads: int
    linear_value_head_dim: int
    mamba_ssm_dtype: str
    output_gate_type: str

    # MoE 与路由
    moe_intermediate_size: int
    num_experts: int
    num_experts_per_tok: int
    shared_expert_intermediate_size: int
    output_router_logits: bool
    router_aux_loss_coef: float

    # 索引器
    indexer_budget: int
    indexer_compress_ratio: int
    indexer_head_dim: int
    indexer_kv_heads: int
    indexer_n_heads: int

    # PLE、ngram 与残差连接
    hc_count: int
    hc_lowrank: int
    heads_per_ngram: int
    make_ngram_vocab_size_divisible_by: int
    ngram_size: int
    ngram_vocab_size_base: int
    ple_conv_kernel_size: int
    ple_embed_dim: int
    ple_layer_ids: list[int]
    split_ngram_parts: int

    # 多 Token 预测
    mtp: ConfigDict
    mtp_num_hidden_layers: int
    mtp_use_dedicated_embeddings: bool


class Qwen4MoeVisionConfig(ConfigDict):
    """视觉编码器配置。"""

    # 编码器与特征尺寸
    depth: int
    hidden_act: str
    hidden_size: int
    in_channels: int
    initializer_range: float
    intermediate_size: int
    model_type: str
    num_heads: int
    num_position_embeddings: int
    out_hidden_size: int

    # 图块、空间合并与多层视觉特征
    deepstack_visual_indexes: list[int]
    patch_size: int
    spatial_merge_size: int
    temporal_patch_size: int


class Qwen4MoeConfig(ConfigDict):
    """包含文本与视觉子配置的 Qwen4-MoE 配置。"""

    # 标识与多模态控制
    architectures: list[str]
    image_token_id: int
    language_model_only: bool
    model_type: str
    tie_word_embeddings: bool
    transformers_version: str
    video_token_id: int
    vision_end_token_id: int
    vision_start_token_id: int

    # 子配置
    text_config: Qwen4MoeTextConfig
    vision_config: Qwen4MoeVisionConfig
    _subconfigs = {"text_config": Qwen4MoeTextConfig, "vision_config": Qwen4MoeVisionConfig}

    @classmethod
    def from_json_file(cls, path: str | Path) -> "Qwen4MoeConfig":
        """从模型目录中的 config.json 读取完整配置。"""
        return cls(read_config(path))

    @classmethod
    def for_demo(cls, text_vocab_size: int = 1024) -> "Qwen4MoeConfig":
        """构造可在 CPU 上运行的图文示例，视觉标记使用原词表之后的三个 ID。"""
        if text_vocab_size <= 0:
            raise ValueError("文本词表至少需要一个 token")
        text = Qwen4Config(vocab_size=text_vocab_size + 3)
        return cls(
            text_config=asdict(text),
            vision_config=dict(
                in_channels=3, patch_size=8, temporal_patch_size=2, spatial_merge_size=2,
                num_position_embeddings=256, depth=3, num_heads=4, hidden_size=64,
                intermediate_size=128, hidden_act="gelu", out_hidden_size=text.d_model,
                deepstack_visual_indexes=[0, 1],
            ),
            vision_start_token_id=text_vocab_size,
            image_token_id=text_vocab_size + 1,
            vision_end_token_id=text_vocab_size + 2,
        )

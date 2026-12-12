# 用 PyTorch 跑通 Qwen4 文本和单图推理

默认示例用随机初始化的四层小模型完成一次文本前向和一次 MTP 草拟。也可以传入一张图片和一句提示词，观察视觉特征如何参与文本生成。示例无需下载权重，随机模型的回答没有可靠语义。

## 运行示例

在包含 `qwen4/` 的上级目录执行以下命令。环境中已有 PyTorch 时可跳过第一行。

```bash
python3 -m pip install torch
python3 -m qwen4
```

输入是两条各含 40 个 token 的序列。省略设备时跟随 PyTorch 当前默认设备。用 CPU 运行时会看到以下结果。

```text
模型设备 cpu
主干输出 [2, 40, 1024]
MTP 草拟输出 [2, 1, 1024]
总参数量 2,701,956
```

在支持 Apple GPU 的 Mac 上可运行 `python3 -m qwen4 --device mps`。在 CUDA 环境中用 `--device cuda:0` 指定第一张显卡。`--device meta` 只显示设备和参数量。

## 用 Runtime 生成文本

在上级目录运行以下命令。演示按字符构建小词表，模型权重随机初始化，输出只用来验证生成流程。

```bash
python3 -m qwen4 --prompt "你好" --max-new-tokens 8
```

```python
from qwen4 import DemoTokenizer, Qwen4Config, Qwen4ForCausalLM, Qwen4Runtime

tokenizer = DemoTokenizer("你好，世界！今天的天气怎么样？")
model = Qwen4ForCausalLM(Qwen4Config(vocab_size=tokenizer.vocab_size))
runtime = Qwen4Runtime(model, tokenizer)
print(runtime.generate("你好", max_new_tokens=8))
```

[Runtime](runtime.py) 的 `generate` 每次处理一条提示词，并为这次请求新建一份 [Qwen4Cache](cache.py)。它只返回新增文本，遇到结束符或达到长度上限就停止。

1. `prepare_inputs` 统一完成提示词分词和可选的图片预处理，返回模型所在设备上的 `input_ids` 和 `pixel_values`。纯文本请求的 `pixel_values` 为 `None`。
2. `prefill` 将准备好的张量一次送入模型，填充各层缓存。输出头只为最后一个位置计算分数 `[B, V]`，用来预测首个新 token。
3. `sample` 贪心选出分数最高的 token，保留 `[B, 1]` 的形状。
4. 如果还需要继续生成，`decode` 只把刚选出的一个 token 送入模型，更新缓存并给出下一步的分数。重复第 3、4 步，最后由 `tokenizer.decode` 将新增的 ID 转为文本。

沿用上面的模型和分词器，可以分步查看缓存长度。

```python
from qwen4 import Qwen4Cache

cache = Qwen4Cache()
ids, _ = runtime.prepare_inputs("你好")
logits = runtime.prefill(ids, cache)
print(cache.seq_len)  # 2，已处理提示词
token = runtime.sample(logits)
if token.item() != tokenizer.eos_token_id:
    logits = runtime.decode(token, cache)
    print(cache.seq_len)  # 3，刚选出的 token 已进入缓存
```

QSA 逐层保存旋转后的 K、原始 V、完整微块的索引键和未满一块的尾部。新位置的 RoPE 从已有 KV 长度开始。GDN 保存递推矩阵及三路因果卷积所需的输入历史。N-gram 最多保留两个 token ID。

直接调用 `model(input_ids, cache=cache)` 会自动进入推理模式。可以沿用同一请求的缓存，分段追加多个 token，返回本段所有位置的分数。训练或全量对照时调用 `model(input_ids)`。

要换成外部分词器，给 `Qwen4Runtime(model, tokenizer)` 传入与模型词表匹配的对象即可。它需要提供 [分词接口](tokenizer.py) 中的 `encode(text)`、`decode(token_ids)` 和 `eos_token_id`。结束符可为单个 ID、多个 ID 或 `None`。演示词表与 Qwen4 官方词表不兼容。

## 给模型一张图片和一句提示词

在上级目录运行以下命令，将 `photo.jpg` 换成本地图片。读取文件和 PIL 图片时需要 Pillow，直接传张量只需要 PyTorch。

```bash
python3 -m pip install Pillow
python3 -m qwen4 --image photo.jpg --prompt "图片中有什么？" --max-new-tokens 8
```

以下示例可直接用一张张量图跑通。把 `image` 换成图片路径或 PIL 图片也可以。

```python
import torch
from qwen4 import DemoTokenizer, Qwen4MoeConfig, Qwen4MoeForConditionalGeneration, Qwen4Runtime

prompt = "图片中有什么？"
tokenizer = DemoTokenizer(prompt)
cfg = Qwen4MoeConfig.for_demo(tokenizer.vocab_size)
model = Qwen4MoeForConditionalGeneration(cfg)
runtime = Qwen4Runtime(model, tokenizer)
image = torch.rand(3, 32, 48)
print(runtime.generate(prompt, image=image, max_new_tokens=8))
```

1. [图片预处理](image_processor.py) 接收单张 `[C,H,W]` 图像，支持 `uint8` 或取值在 `[0,1]` 的浮点张量。它把高宽对齐到图块合并所需的倍数，用 `num_position_embeddings` 限制图块总数，并将像素归一化到 `[-1,1]`。
2. [视觉编码器](model/vision.py) 按 `patch_size` 切图，加入二维位置嵌入，执行双向注意力。演示配置将 `32×48` 图片切成 `4×6` 个图块，每个 `2×2` 邻域合并为一个视觉 token，共 6 个。
3. [图文模型](model/conditional_generation.py) 在文本前加入视觉起止标记和 6 个占位 token，用视觉特征替换占位嵌入。DeepStack 将选定视觉层的特征按层号顺序加到前几个文本解码层的图像位置。
4. 图像预处理在 `prepare_inputs` 中完成。视觉编码器在 `prefill` 的模型前向中运行一次。之后调用 `runtime.decode(token, cache)` 时只传新 token。下一张图片使用新请求和新缓存。

沿用上面的图文示例，可以分步检查预处理结果和缓存长度。

```python
from qwen4 import Qwen4Cache

ids, pixels = runtime.prepare_inputs(prompt, image=image)
cache = Qwen4Cache()
logits = runtime.prefill(ids, cache, pixel_values=pixels)
print(pixels.shape)   # [1, 3, 32, 48]
print(cache.seq_len)  # 文本长度 + 6 个视觉 token + 2 个起止标记
```

直接调用 `model(input_ids, pixel_values=pixels)` 时，`pixels` 应为 [Qwen4ImageProcessor](image_processor.py) 输出的 `[B,C,H,W]` 浮点张量，并与模型设备、精度一致。若分词器已为图片预留一段连续的 `image_token_id`，其长度要等于合并后的视觉 token 数。模型会沿用这段位置。省略图片时直接使用文本主干。

当前版本只处理静态单图。预处理、视觉层与特征注入均为教学实现，尚未与预训练模型做数值对齐。

## 换用自己的配置和设备

`Qwen4ForCausalLM`、`Qwen4MoeForConditionalGeneration` 和 `load_checkpoint` 都接受设备名称或 `torch.device` 对象。指定设备只影响本次构造。输入张量需要与模型在同一设备上。

```python
import torch
from qwen4 import Qwen4Config, Qwen4ForCausalLM, load_checkpoint

device = torch.device("cpu")
model = Qwen4ForCausalLM(Qwen4Config(num_layers=8), device=device)
tokens = torch.randint(0, model.cfg.vocab_size, (2, 40), device=device)
logits, draft = model(tokens, run_mtp=True)
```

目录中已有小模型的 `config.json` 时，用 `model = load_checkpoint("模型目录", device=device)` 替换上面的模型构造语句。教学配置可以只写 `{"num_layers": 8}`，其他参数沿用 [Qwen4Config](config.py) 的默认值。

当 `config.json` 提供非空的 `vision_config` 且 `language_model_only` 未设为真时，`load_checkpoint` 构造图文模型。它使用 `text_config`、`vision_config` 和词表内的 `image_token_id`，支持配置一对 `vision_start_token_id` 和 `vision_end_token_id`。纯文本配置、空视觉配置或 `language_model_only=true` 继续使用文本模型。

**使用 35B 配置时请留意内存。** `load_checkpoint` 仅读取配置，不加载预训练权重，但仍会在所选设备上分配参数。仅查看结构时请显式调用 `load_checkpoint("模型目录", device="meta")`。此时可以检查参数形状，不能直接执行前向。

## 跟读源码和验证

从 [整网](model/causal_lm.py) 跟到 [解码层](model/decoder.py)。默认前三层使用 [GDN](blocks/gated_deltanet.py)，第四层使用 [QSA](blocks/qsa.py)。[N-gram](blocks/ngram.py) 在第二层前注入。[门控残差](blocks/gated_residual.py) 分别包住注意力和 [MoE](blocks/moe.py)。[MTP](model/mtp.py) 复用主干的词嵌入和输出头。

在 `qwen4/` 目录运行 `python3 -m unittest discover -s test -v`。测试覆盖配置映射、因果性、路由、前向和反向传播，并对比缓存推理与全量重算的结果。QSA 通过 Top-K 索引生成布尔掩码，索引器参数不会从主损失获得梯度。教程中的索引器蒸馏和稀疏加速留作后续扩展。

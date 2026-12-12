# 用 PyTorch 实现 Qwen4 文本、多轮对话和单图推理

项目用自己的 PyTorch 模型完成前向、缓存、贪心生成和 MTP 推测解码。默认示例使用随机初始化的四层小模型，适合观察 token 和缓存如何变化。**要得到有意义的回答，需要与本项目结构、词表和聊天模板匹配的已训练权重。**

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

## 多轮对话

在包含 `qwen4/` 的上级目录启动交互。每行输入一条消息，输入 `/reset` 清空问答和缓存并保留系统提示，输入 `/exit` 退出。也可用 Ctrl+D 或 Ctrl+C 退出。

```bash
python3 -m qwen4 --chat
python3 -m qwen4 --chat --system "请用中文回答" --max-context-tokens 2048 --max-new-tokens 32 --mtp
```

不指定模型目录时，演示使用固定的 UTF-8 字节词表，可以连续输入不同语言和新字符。随机字节可能无法解码成可读文字，因此终端显示回复的 token ID 和本轮复用了多少个 token。第一轮和重置后的首轮复用量为 0。使用下节的本地模型目录时，终端显示解码后的文字。

在 Python 中复用同一个 [ChatSession](chat.py) 即可续聊。每个会话有独立的 [Qwen4Cache](cache.py)，多个会话可以共用同一个 Runtime。

```python
from qwen4 import ByteTokenizer, ChatSession, Qwen4Config, Qwen4ForCausalLM, Qwen4Runtime

tokenizer = ByteTokenizer()
model = Qwen4ForCausalLM(Qwen4Config(vocab_size=tokenizer.vocab_size))
session = ChatSession(Qwen4Runtime(model, tokenizer), system="请用中文回答", max_context_tokens=2048)
for question in ["我叫小林。", "我叫什么？"]:
    answer = session.chat(question, max_new_tokens=8, use_mtp=True)
    print(session.last_reply_ids, session.reused_tokens)
print(session.messages)
session.reset()
```

- `chat()` 返回当前回复文本。`messages` 是当前上下文中 `system`、`user`、`assistant` 消息的副本。会话只保存在内存中。
- 使用固定的 ChatML 模板，每条完整消息编码为 `<|im_start|>角色\n正文<|im_end|>\n`，最后追加 `<|im_start|>assistant\n`。系统提示和用户正文不能包含这两个角色分隔符。遇到 EOS、完整的 `<|im_end|>` 或生成上限时停止。
- 续聊保存回复的原始 token ID。下一轮只补齐上轮尚未送入模型的尾部、消息分隔符和新问题，同时沿用 QSA 的 KV 缓存、GDN 递推状态和 N-gram 历史。
- 上下文默认上限为 2048 个 token，包含系统提示、角色标记和预留的回复长度。空间不足时移除最早的完整问答并重建缓存。如果只保留系统提示和本轮仍放不下，会提示缩短输入，原会话保持不变。
- `--chat` 仅支持纯文本，可选 `--mtp`。单图和测速继续使用单次 `--prompt` 模式。

## 加载本地分词器与权重

将下方路径换成本项目格式的本地模型目录。所有文件都从本地读取，模型计算不依赖 Transformers。原版 Qwen4-MoE 检查点的参数名称和结构与本项目不同，目前不能直接加载。

```bash
python3 -m pip install -r qwen4/requirements-pretrained.txt
python3 -m qwen4 --model-dir /path/to/checkpoint --device meta
python3 -m qwen4 --model-dir /path/to/checkpoint --chat --max-new-tokens 128
python3 -m qwen4 --model-dir /path/to/checkpoint --prompt "你好" --max-new-tokens 32
```

- 模型目录需要 `config.json`，以及 `model.safetensors` 或索引和对应的全部分片。张量名称和形状需要匹配自研模型的 `state_dict`。`--device meta` 读取文件头核对结构，不加载权重数据。
- 分词器支持 Qwen4 的 `tiktoken.model` 和 `tokenizer_config.json`，也可以使用 `tokenizer-compat/tokenizer.json` 或根目录的 `tokenizer.json`。结束符优先取 `generation_config.json` 的 `eos_token_id`。`--prompt` 按原始文本编码，只有会话模式套用聊天模板。

```python
from qwen4 import ChatSession, Qwen4Runtime, load_checkpoint, load_tokenizer

directory = "/path/to/checkpoint"
model = load_checkpoint(directory, device="cpu", require_weights=True)
runtime = Qwen4Runtime(model, load_tokenizer(directory))
session = ChatSession(runtime, system="请简短回答")
print(session.chat("我叫小林。"))
print(session.chat("我叫什么？"))
```

## MTP 推测解码与测速

```bash
python3 -m qwen4 --prompt "你好" --mtp --max-new-tokens 16
python3 -m qwen4 --prompt "你好" --benchmark 5 --max-new-tokens 32
```

默认使用贪心解码。开启 `--mtp` 后，MTP 以主干选出的 token 为条件，额外草拟一个候选。主干一次计算两个位置。如果候选与主干贪心选择一致，就保留两个位置。拒绝时恢复 QSA 的有效长度和尾块、GDN 的递推与卷积状态，以及 N-gram 历史，将已确定的主 token 和主干纠正后的 token 一起写入缓存，避免重复草拟。单图在一次请求中只编码一次。

`--benchmark 5` 预热后交替运行五轮，逐个比较两种解码返回的 token ID。输出不一致会中止。报告包含输入预处理和生成的耗时中位数、每秒新增 token 数、主模型前向次数和草稿接受率。计时不包含模型构造和权重加载。相对速度为贪心耗时除以 MTP 耗时，小于 1 表示变慢。随机小模型的结果不能用来推断预训练模型的加速效果。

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

[Runtime](runtime.py) 的 `generate` 和 `generate_ids` 每次独立处理一条提示词，分别返回新增文本和新增 ID。它们每次新建一份缓存，遇到结束符或达到长度上限就停止。多轮对话由 `ChatSession` 负责复用缓存。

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

QSA 逐层保存旋转后的 K、原始 V、完整微块的索引键和未满一块的尾部。新位置的 RoPE 从已有 KV 长度开始。聊天模板可能使多个历史块的分数几乎相同。对于 Top-K 边界处的近似并列项，QSA 优先选择位置较早的块，减少分段推理时浮点舍入带来的差异。GDN 保存递推矩阵及三路因果卷积所需的输入历史。N-gram 最多保留两个 token ID。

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

对教学模型，当 `config.json` 提供非空的 `vision_config` 且 `language_model_only` 未设为真时，`load_checkpoint` 构造图文模型。它使用 `text_config`、`vision_config` 和词表内的 `image_token_id`，支持配置一对 `vision_start_token_id` 和 `vision_end_token_id`。纯文本配置、空视觉配置或 `language_model_only=true` 继续使用文本模型。

**大模型配置需要足够的内存。** 只有配置文件时，`load_checkpoint` 默认按配置随机初始化模型。推理时建议传入 `require_weights=True` 防止误用随机权重。仅查看结构时显式指定 `device="meta"`，此时不能执行前向。

## 跟读源码和验证

从 [整网](model/causal_lm.py) 跟到 [解码层](model/decoder.py)。默认前三层使用 [GDN](blocks/gated_deltanet.py)，第四层使用 [QSA](blocks/qsa.py)。[N-gram](blocks/ngram.py) 在第二层前注入。[门控残差](blocks/gated_residual.py) 分别包住注意力和 [MoE](blocks/moe.py)。[MTP](model/mtp.py) 复用主干的词嵌入和输出头。

在 `qwen4/` 目录运行 `python3 -m unittest discover -s test -v`。测试覆盖配置映射、因果性、路由、前向和反向传播，并逐 token 对比普通多轮生成、MTP 多轮生成和无缓存的全量重算。QSA 通过 Top-K 索引生成布尔掩码，索引器参数不会从主损失获得梯度。教程中的索引器蒸馏和稀疏加速留作后续扩展。

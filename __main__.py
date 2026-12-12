"""在项目的上级目录执行 python -m qwen4，运行小模型示例。"""

import argparse

import torch

from .config import Qwen4Config, Qwen4MoeConfig
from .model.causal_lm import Qwen4ForCausalLM
from .model.conditional_generation import Qwen4MoeForConditionalGeneration
from .runtime import Qwen4Runtime
from .tokenizer import DemoTokenizer


def main() -> None:
    parser = argparse.ArgumentParser(description="运行 Qwen4 纯文本或单图加文本示例")
    parser.add_argument("--device", help="例如 cpu、mps、cuda:0 或 meta，省略时跟随 PyTorch 默认设备")
    parser.add_argument("--prompt", help="用字符级分词器和随机初始化的小模型演示文本生成")
    parser.add_argument("--image", help="配合 --prompt 使用的本地图片路径，需要 Pillow")
    parser.add_argument("--max-new-tokens", type=int, default=16, help="演示时最多生成的 token 数")
    args = parser.parse_args()

    torch.manual_seed(0)
    if args.image is not None and args.prompt is None:
        parser.error("--image 需要同时提供 --prompt")
    if args.prompt is not None:
        if not args.prompt or args.max_new_tokens < 0:
            parser.error("提示词不能为空，生成长度不能为负数")
        tokenizer = DemoTokenizer("你好，世界！今天的天气怎么样？" + args.prompt)
        if args.image is None:
            model = Qwen4ForCausalLM(Qwen4Config(vocab_size=tokenizer.vocab_size), device=args.device)
        else:
            cfg = Qwen4MoeConfig.for_demo(tokenizer.vocab_size)
            model = Qwen4MoeForConditionalGeneration(cfg, device=args.device)
        if model.embed_tokens.weight.is_meta:
            parser.error("meta 设备只能检查结构，无法生成文本")
        runtime = Qwen4Runtime(model, tokenizer)
        try:
            output = runtime.generate(args.prompt, args.max_new_tokens, image=args.image)
        except (ImportError, ValueError) as exc:
            parser.error(str(exc))
        print("字符级演示使用随机权重，输出仅用于验证生成流程。")
        if args.image is not None:
            print(f"图片 {args.image}")
        print(f"提示词 {args.prompt}")
        print(f"新增文本 {output!r}")
        return

    cfg = Qwen4Config()
    model = Qwen4ForCausalLM(cfg, device=args.device).eval()
    device = model.embed_tokens.weight.device
    print(f"模型设备 {device}")
    if device.type != "meta":
        input_ids = torch.randint(0, cfg.vocab_size, (2, 40), device=device)
        with torch.inference_mode():
            logits, mtp_logits = model(input_ids, run_mtp=True)
        print(f"主干输出 {list(logits.shape)}")
        print(f"MTP 草拟输出 {list(mtp_logits.shape)}")
    print(f"总参数量 {sum(p.numel() for p in model.parameters()):,}")


if __name__ == "__main__":
    main()

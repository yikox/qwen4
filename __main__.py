"""在项目的上级目录执行 python -m qwen4，运行小模型或本地预训练模型。"""

import argparse
from pathlib import Path
from statistics import median
from time import perf_counter

import torch

from .checkpoint import load_checkpoint
from .config import Qwen4Config, Qwen4MoeConfig
from .model.causal_lm import Qwen4ForCausalLM
from .model.conditional_generation import Qwen4MoeForConditionalGeneration
from .runtime import GenerationStats, Qwen4Runtime
from .tokenizer import DemoTokenizer, load_tokenizer


def _runtime(args):
    if args.model_dir is not None:
        tokenizer = load_tokenizer(args.model_dir)
        model = load_checkpoint(args.model_dir, device=args.device, require_weights=True)
        return Qwen4Runtime(model, tokenizer)
    tokenizer = DemoTokenizer("你好，世界！今天的天气怎么样？" + args.prompt)
    if args.image is None:
        model = Qwen4ForCausalLM(Qwen4Config(vocab_size=tokenizer.vocab_size), device=args.device)
    else:
        cfg = Qwen4MoeConfig.for_demo(tokenizer.vocab_size)
        model = Qwen4MoeForConditionalGeneration(cfg, device=args.device)
    print("字符级演示使用随机权重，输出仅用于验证生成流程。")
    return Qwen4Runtime(model, tokenizer)


def _timed(runtime, args, use_mtp):
    stats = GenerationStats()
    start = perf_counter()
    ids = runtime.generate_ids(
        args.prompt, args.max_new_tokens, image=args.image, use_mtp=use_mtp, stats=stats,
    )
    # generate_ids 返回 Python 整数列表，这时设备上的选词运算已经完成。
    return ids, stats, perf_counter() - start


def _report(label, stats, seconds):
    print(f"{label}  生成 {stats.generated_tokens} token，主模型前向 {stats.model_calls} 次，"
          f"用时 {seconds:.4f} 秒，{stats.generated_tokens / seconds:.2f} token/s")
    if stats.drafted_tokens:
        print(f"草稿接受 {stats.accepted_tokens}/{stats.drafted_tokens} ({stats.acceptance_rate:.1%})")


def _benchmark(runtime, args):
    reference, _, _ = _timed(runtime, args, False)
    if not reference:
        raise ValueError("未生成有效 token，无法测速，请更换提示词或增加生成长度")
    times = {False: [], True: []}
    counts = {}
    for step in range(args.benchmark + 1):
        for enabled in ((False, True) if step % 2 == 0 else (True, False)):
            ids, stats, seconds = _timed(runtime, args, enabled)
            if ids != reference:
                raise RuntimeError("两种解码的 token ID 不一致，已停止测速")
            if step:  # 第 0 轮仅预热
                times[enabled].append(seconds)
                counts[enabled] = stats
    print(f"逐 token 一致，共 {len(reference)} 个。以下为 {args.benchmark} 轮端到端中位数。")
    for enabled, label in ((False, "贪心"), (True, "MTP")):
        _report(label, counts[enabled], median(times[enabled]))
    print(f"相对速度 {median(times[False]) / median(times[True]):.3f}×")


def _inspect(args):
    if args.model_dir:
        model = load_checkpoint(args.model_dir, device="meta", require_weights=True)
        print(f"模型结构 {type(model).__name__}，未加载权重数据")
    else:
        cfg = Qwen4Config()
        model = Qwen4ForCausalLM(cfg, device=args.device).eval()
    device = next(model.parameters()).device
    print(f"模型设备 {device}")
    if device.type != "meta":
        input_ids = torch.randint(0, cfg.vocab_size, (2, 40), device=device)
        with torch.inference_mode():
            logits, mtp_logits = model(input_ids, run_mtp=True)
        print(f"主干输出 {list(logits.shape)}")
        print(f"MTP 草拟输出 {list(mtp_logits.shape)}")
    print(f"总参数量 {sum(p.numel() for p in model.parameters()):,}")


def main() -> None:
    parser = argparse.ArgumentParser(description="运行 Qwen4 纯文本或单图加文本示例")
    parser.add_argument("--device", help="例如 cpu、mps、cuda:0 或 meta")
    parser.add_argument("--model-dir", type=Path, help="本地配置、分词器及 Safetensors 目录")
    parser.add_argument("--prompt", help="输入原始提示词，未指定模型目录时使用随机小模型")
    parser.add_argument("--image", help="配合 --prompt 使用的本地图片路径，需要 Pillow")
    parser.add_argument("--max-new-tokens", type=int, default=16, help="最多生成的 token 数")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--mtp", action="store_true", help="开启 MTP 推测解码")
    mode.add_argument("--benchmark", type=int, metavar="轮数", help="交替测速并核对两种解码结果")
    args = parser.parse_args()
    torch.manual_seed(0)
    if args.image is not None and args.prompt is None:
        parser.error("--image 需要同时提供 --prompt")
    if args.benchmark is not None and args.benchmark < 1:
        parser.error("测速轮数必须大于零")
    try:
        if args.prompt is None:
            if args.mtp or args.benchmark:
                parser.error("推测解码和测速需要 --prompt")
            if args.model_dir and args.device != "meta":
                parser.error("请用 --prompt 生成文本或用 --device meta 检查权重结构")
            _inspect(args)
            return
        if not args.prompt or args.max_new_tokens < 0:
            parser.error("提示词不能为空，生成长度不能为负数")
        if args.device == "meta":
            parser.error("meta 设备只能检查结构，无法生成文本")
        runtime = _runtime(args)
        if args.benchmark:
            _benchmark(runtime, args)
            return
        ids, stats, seconds = _timed(runtime, args, args.mtp)
        if args.image is not None:
            print(f"图片 {args.image}")
        print(f"提示词 {args.prompt}")
        print(f"新增文本 {runtime.tokenizer.decode(ids) if ids else ''!r}")
        if args.mtp:
            _report("MTP", stats, seconds)
    except (ImportError, OSError, ValueError, RuntimeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()

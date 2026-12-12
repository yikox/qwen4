import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from qwen4 import ChatSession, DemoTokenizer, Qwen4Config, Qwen4ForCausalLM, Qwen4Runtime


def render_messages(messages):
    return "".join(
        f"<|im_start|>{item['role']}\n{item['content']}<|im_end|>\n"
        for item in messages
    ) + "<|im_start|>assistant\n"


class ChatEquivalenceTest(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(711)
        torch.set_num_threads(1)
        self.system = "请用中文回答。"
        self.questions = ["我叫小林。", "我叫什么？", "再说一次。"]
        template = "<|im_start|><|im_end|>system user assistant\n"
        self.tokenizer = DemoTokenizer(template + self.system + "".join(self.questions))
        cfg = Qwen4Config(
            vocab_size=self.tokenizer.vocab_size, d_model=32, num_layers=2,
            layer_types=["linear_attention", "full_attention"], ngram_layer_idx=1,
            qsa_block_size=2, qsa_top_k_blocks=2, num_experts=2, top_k_experts=1,
        )
        self.runtime = Qwen4Runtime(Qwen4ForCausalLM(cfg), self.tokenizer)

    @torch.inference_mode()
    def full_greedy(self, prompt_ids, count):
        """独立对照，每次前向重算全部位置，不传缓存，也不走 Runtime 的生成循环。"""
        output, scores = [], []
        for _ in range(count):
            logits = self.runtime.model(torch.tensor([prompt_ids + output]))
            scores.append(logits[0, -1])
            token = logits[0, -1].argmax().item()
            if token == self.tokenizer.eos_token_id:
                break
            output.append(token)
        return output, scores[0]

    def check_conversation(self, use_mtp):
        session = ChatSession(self.runtime, system=self.system)
        history = [{"role": "system", "content": self.system}]
        calls, prefill_scores = [], []

        def record(_model, args, kwargs):
            calls.append((kwargs["cache"].seq_len, args[0][0].tolist()))

        def record_first_scores(_model, _args, output):
            if len(calls) == 1:
                logits = output[0] if isinstance(output, tuple) else output
                prefill_scores.append(logits[0, -1].clone())

        for i, text in enumerate(self.questions):
            history.append({"role": "user", "content": text})
            prompt = self.tokenizer.encode(render_messages(history))
            expected, first_scores = self.full_greedy(prompt, 4)
            calls.clear()
            with (
                self.runtime.model.register_forward_pre_hook(record, with_kwargs=True),
                self.runtime.model.register_forward_hook(record_first_scores),
            ):
                answer = session.chat(text, max_new_tokens=4, use_mtp=use_mtp)
            reused, suffix = calls[0]
            torch.testing.assert_close(prefill_scores.pop(), first_scores, atol=1e-5, rtol=1e-4)
            self.assertEqual(reused, session.reused_tokens)
            if i:
                self.assertGreater(reused, 0)
            self.assertEqual(suffix, prompt[reused:])
            self.assertEqual(list(session.last_reply_ids), expected)
            self.assertEqual(answer, self.tokenizer.decode(expected))
            history.append({"role": "assistant", "content": answer})
            self.assertEqual(session.messages, history)

        session.reset()
        self.assertEqual(session.reused_tokens, 0)
        self.assertEqual(session.last_reply_ids, ())
        replay = session.chat(self.questions[0], max_new_tokens=4, use_mtp=use_mtp)
        self.assertEqual(replay, history[2]["content"])

    def test_three_turn_incremental_generation_matches_full_history(self):
        self.check_conversation(use_mtp=False)

    def test_three_turn_mtp_generation_matches_full_history(self):
        self.check_conversation(use_mtp=True)


if __name__ == "__main__":
    unittest.main()

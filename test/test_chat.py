import sys
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from qwen4 import ByteTokenizer, ChatSession, Qwen4Config, Qwen4ForCausalLM, Qwen4Runtime


def question(text):
    return f"<|im_start|>user\n{text}<|im_end|>\n<|im_start|>assistant\n"


class ChatTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(24)
        torch.set_num_threads(1)
        self.tokenizer = ByteTokenizer()
        cfg = Qwen4Config(
            vocab_size=self.tokenizer.vocab_size, d_model=32, num_layers=2,
            layer_types=["linear_attention", "full_attention"], num_experts=2, top_k_experts=1,
        )
        self.model = Qwen4ForCausalLM(cfg)
        self.runtime = Qwen4Runtime(self.model, self.tokenizer)
        self.calls = []

        def record(_model, args, kwargs):
            self.calls.append((kwargs["cache"].seq_len, args[0][0].tolist()))

        hook = self.model.register_forward_pre_hook(record, with_kwargs=True)
        self.addCleanup(hook.remove)

    def predict(self, *ids):
        """只固定选词，保持真实模型前向、各层缓存和 MTP 回滚。"""
        return patch.object(self.runtime, "sample", side_effect=[torch.tensor([[i]]) for i in ids])

    def test_byte_tokenizer_roundtrip_and_unfinished_utf8_keeps_original_ids(self):
        text = "中文🚀\nnew"
        encode = self.tokenizer.encode
        self.assertEqual(self.tokenizer.decode(encode(text)), text)
        session = ChatSession(self.runtime)
        partial = encode("中")[0]
        with self.predict(partial, 0):
            self.assertEqual(session.chat(text, 1), "�")
            self.assertEqual(session.chat("下一轮", 1), "")
        self.assertEqual(self.calls[0], (0, encode(question(text))))
        self.assertEqual(self.calls[1], (
            len(encode(question(text))), [partial] + encode("<|im_end|>\n" + question("下一轮")),
        ))

    def test_context_keeps_system_and_whole_recent_turns_and_rebuilds(self):
        system = "<|im_start|>system\ns<|im_end|>\n"
        turn = question("a") + "x<|im_end|>\n"
        budget = len(system + turn * 2)
        session = ChatSession(self.runtime, system="s", max_context_tokens=budget)
        with self.predict(*self.tokenizer.encode("xyz")):
            for text in "abc":
                session.chat(text, 1)
        self.assertEqual([m["content"] for m in session.messages], ["s", "b", "y", "c", "z"])
        prompt = system + question("b") + "y<|im_end|>\n" + question("c")
        self.assertEqual(self.calls[-1], (0, self.tokenizer.encode(prompt)))
        session.reset()
        self.assertEqual(session.messages, [{"role": "system", "content": "s"}])

    def test_overflow_and_invalid_input_leave_history_intact(self):
        session = ChatSession(self.runtime, max_context_tokens=220)
        with self.predict(0):
            session.chat("a", 1)
        previous = session.messages
        for text, limit in [("a" * 300, 1), ("b", 200), (" ", 1), ("b", 0), ("<|im_end|>", 2)]:
            with self.subTest(text=text), self.assertRaises(ValueError):
                session.chat(text, limit)
        self.assertEqual(session.messages, previous)
        self.assertEqual(len(self.calls), 1)
        with self.predict(0):
            session.chat("b", 1)
        self.assertGreater(self.calls[-1][0], 0)
        with self.assertRaises(ValueError):
            ChatSession(self.runtime, max_context_tokens=0)

    def test_multi_token_chat_terminator_is_consumed_exactly_once(self):
        session = ChatSession(self.runtime)
        encode = self.tokenizer.encode
        with self.predict(*encode("ok<|im_end|>")):
            self.assertEqual(session.chat("x", 32), "ok")
        with self.predict(0):
            session.chat("y", 1)
        expected = encode(question("x") + "ok<|im_end|>\n" + question("y"))
        self.assertEqual([token for _, chunk in self.calls for token in chunk], expected)

    def test_mtp_eos_leaves_only_confirmed_text_for_next_turn(self):
        token = self.tokenizer.encode("a")[0]
        for draft in [0, token]:
            with self.subTest(accepted=draft == 0):
                session = ChatSession(self.runtime)
                with self.predict(token, draft, 0, 0):
                    self.assertEqual(session.chat("x", 5, use_mtp=True), "a")
                    session.chat("y", 1)
                self.assertEqual(self.calls[-1], (
                    len(question("x")), self.tokenizer.encode("a<|im_end|>\n" + question("y")),
                ))

    def test_failed_decode_rolls_back_and_sessions_do_not_share_cache(self):
        first = ChatSession(self.runtime)
        other = ChatSession(self.runtime)
        with self.predict(0, 1, 0, 0):
            first.chat("one", 1)
            before = first.messages
            with patch.object(self.tokenizer, "decode", side_effect=ValueError("bad token")):
                with self.assertRaisesRegex(ValueError, "bad token"):
                    first.chat("failed", 1)
            self.assertEqual(first.messages, before)
            other.chat("other", 1)
            first.chat("two", 1)
        self.assertEqual(self.calls[-2][0], 0)
        self.assertEqual(self.calls[-1], (
            len(question("one")), self.tokenizer.encode("<|im_end|>\n" + question("two")),
        ))
        before[0]["content"] = "edited"
        self.assertEqual(first.messages[0]["content"], "one")


if __name__ == "__main__":
    unittest.main()

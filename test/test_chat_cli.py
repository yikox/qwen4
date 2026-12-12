import contextlib
import io
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from qwen4 import __main__ as cli


class ChatCliTests(unittest.TestCase):
    def test_normal_interaction_reuses_session_and_passes_options(self):
        runtime = object()
        session = Mock()
        session.chat.return_value = "hello"
        with (
            patch.object(sys, "argv", ["qwen4", "--chat", "--system", "be helpful", "--max-context-tokens", "20", "--max-new-tokens", "7"]),
            patch.object(cli, "_runtime", return_value=runtime),
            patch.object(cli, "ChatSession", return_value=session) as session_type,
            patch("builtins.input", side_effect=["hi", "/exit"]),
            patch("builtins.print") as output,
        ):
            cli.main()
        session_type.assert_called_once_with(runtime, system="be helpful", max_context_tokens=20)
        session.chat.assert_called_once_with("hi", max_new_tokens=7, use_mtp=False)
        output.assert_any_call("助手> hello")

    def test_default_chat_accepts_two_questions_in_one_session(self):
        output = io.StringIO()
        with (
            patch.object(sys, "argv", ["qwen4", "--chat", "--max-new-tokens", "3"]),
            patch("builtins.input", side_effect=["你好", "新问题", "/reset", "你好", "/exit"]),
            contextlib.redirect_stdout(output),
        ):
            cli.main()
        replies = [line for line in output.getvalue().splitlines() if line.startswith("助手>")]
        self.assertEqual(len(replies), 3)
        self.assertIn("复用 0 个 token", replies[0])
        self.assertRegex(replies[1], r"复用 [1-9][0-9]* 个 token")
        self.assertEqual(replies[0], replies[2])

    def test_empty_lines_reset_preserves_session_then_continues(self):
        session = Mock()
        session.chat.return_value = "ok"
        with patch("builtins.input", side_effect=["   ", "/reset", "question", "/exit"]), patch("builtins.print") as output:
            cli._chat_loop(session, max_new_tokens=4, use_mtp=True)
        session.reset.assert_called_once_with()
        session.chat.assert_called_once_with("question", max_new_tokens=4, use_mtp=True)
        output.assert_any_call("会话已重置。")
        output.assert_any_call("助手> ok")

    def test_correctable_value_error_is_reported_and_next_turn_continues(self):
        session = Mock()
        session.chat.side_effect = [ValueError("too long"), "recovered"]
        with patch("builtins.input", side_effect=["overlong", "short", "/exit"]), patch("builtins.print") as output:
            cli._chat_loop(session, max_new_tokens=3, use_mtp=False)
        output.assert_any_call("输入无法处理：too long")
        output.assert_any_call("助手> recovered")
        self.assertEqual(session.chat.call_count, 2)

    def test_eof_and_keyboard_interrupt_exit_cleanly(self):
        for exception in (EOFError(), KeyboardInterrupt()):
            with self.subTest(exception=type(exception).__name__):
                with patch("builtins.input", side_effect=exception), patch("builtins.print") as output:
                    cli._chat_loop(Mock(), max_new_tokens=2, use_mtp=False)
                output.assert_any_call("")

    def test_keyboard_interrupt_during_generation_exits_cleanly(self):
        session = Mock()
        session.chat.side_effect = KeyboardInterrupt()
        with patch("builtins.input", side_effect=["question"]), patch("builtins.print") as output:
            cli._chat_loop(session, max_new_tokens=2, use_mtp=False)
        output.assert_any_call("")

    def test_control_characters_are_sanitized(self):
        self.assertEqual(cli._safe_terminal_text("ok\n\t\x1b[31m\x00"), "ok\n\t�[31m�")
        self.assertEqual(cli._safe_terminal_text("a\nb\t"), "a\nb\t")

    def test_argument_conflicts_and_chat_lengths_are_rejected(self):
        invalid = [
            ["--chat", "--prompt", "x"],
            ["--chat", "--image", "picture.png"],
            ["--chat", "--benchmark", "1"],
            ["--chat", "--device", "meta"],
            ["--system", "rule"],
            ["--max-context-tokens", "10"],
            ["--chat", "--max-context-tokens", "0"],
            ["--chat", "--max-new-tokens", "0"],
        ]
        for arguments in invalid:
            with self.subTest(arguments=arguments), patch.object(sys, "argv", ["qwen4", *arguments]), contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as raised:
                    cli.main()
                self.assertEqual(raised.exception.code, 2)


if __name__ == "__main__":
    unittest.main()

"""공통 엔진 ask_json 시험. 서버 없이 가짜 LLM으로 돌린다."""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Any

from llm_lab.core.agent import RunLog, ask_json
from llm_lab.core.llm import LLMReply, LLMTimings
from llm_lab.core.table import parse_date


class ScriptedLLM:
    """Return scripted JSON texts and remember the seed and temperature of each call."""

    def __init__(self, texts: list[str]) -> None:
        self.texts = texts
        self.calls: list[dict[str, Any]] = []

    def chat(self, messages: list[dict[str, str]], **options: Any) -> LLMReply:
        """Return the next scripted reply."""
        self.calls.append(options)
        text = self.texts.pop(0)
        import json

        return LLMReply(text=text, data=json.loads(text), timings=LLMTimings(wall_seconds=0.1))


class AskJsonTests(unittest.TestCase):
    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.log = RunLog("test", "none", "fake", out_dir=Path(self.temp_dir.name))

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    def test_retries_vary_seed_and_temperature(self) -> None:
        """Each retry should use a new seed and a slightly higher temperature."""
        llm = ScriptedLLM(['{"n": 1}', '{"n": 2}', '{"n": 3}'])
        result = ask_json(
            llm, messages=[], schema={}, log=self.log, step="s", validate=lambda data: [] if data["n"] == 3 else ["n은 3이어야 합니다."]
        )
        self.assertTrue(result.ok)
        self.assertEqual([call["seed"] for call in llm.calls], [8, 9, 10])
        self.assertEqual([round(call["temperature"], 1) for call in llm.calls], [0.2, 0.4, 0.6])

    def test_identical_reply_stops_early_when_enabled(self) -> None:
        """With stop_on_repeat, a second identical wrong reply should stop the loop after two calls."""
        llm = ScriptedLLM(['{"n": 1}', '{"n": 1}', '{"n": 1}'])
        result = ask_json(
            llm, messages=[], schema={}, log=self.log, step="s", validate=lambda data: ["틀림"], stop_on_repeat=True
        )
        self.assertFalse(result.ok)
        self.assertEqual(result.attempts, 2)
        self.assertEqual(len(llm.texts), 1)

    def test_identical_reply_uses_all_attempts_by_default(self) -> None:
        """Without stop_on_repeat, every attempt should be used before giving up."""
        llm = ScriptedLLM(['{"n": 1}', '{"n": 1}', '{"n": 1}'])
        result = ask_json(llm, messages=[], schema={}, log=self.log, step="s", validate=lambda data: ["틀림"])
        self.assertEqual(result.attempts, 3)


class ParseDateTests(unittest.TestCase):
    def test_formats_and_non_dates(self) -> None:
        """Common date texts and 8-digit integers should parse; other values should not."""
        self.assertEqual(parse_date("2026.07.06 07:11").isoformat(), "2026-07-06")
        self.assertEqual(parse_date(20260715).isoformat(), "2026-07-15")
        self.assertIsNone(parse_date("채팅"))
        self.assertIsNone(parse_date(5000001))


if __name__ == "__main__":
    unittest.main()

import os
import sys
import types
import unittest
from unittest.mock import patch

if "openai" not in sys.modules:
    try:
        import openai  # noqa: F401
    except ImportError:
        fake_openai = types.ModuleType("openai")

        class _StubOpenAI:
            def __init__(self, **kwargs):
                self.kwargs = kwargs

        fake_openai.OpenAI = _StubOpenAI
        sys.modules["openai"] = fake_openai

from src.ai import summarizer as summarizer_mod
from src.ai.summarizer import InvalidSummaryError, Summarizer
from src.runtime import config


GOOD_SUMMARY = (
    "### 复习优先级判断\n\n"
    "| 级别 | 内容 |\n"
    "|---|---|\n"
    "| 必须掌握 | 核心推导与定理。 |\n\n"
    "### 正文展开\n\n"
    + ("这是完整的课程笔记正文，包含详细讲解与公式推导。\n" * 60)
)


class ProviderOrderTests(unittest.TestCase):
    def test_gemini_comes_before_deepseek_and_drops_lite_models(self):
        env = {
            "GEMINI_API_KEY": "test-gemini-key",
            "DEEPSEEK_API_KEY": "test-deepseek-key",
            "DASHSCOPE_API_KEY": "",
        }
        with patch.dict(os.environ, env, clear=False):
            resolved = config.resolve_model_providers()

        names = [p["name"] for p in resolved]
        self.assertEqual(names[:2], ["gemini", "deepseek"])
        gemini_models = resolved[0]["models"]
        self.assertEqual(
            gemini_models,
            [
                "gemini-4-hydrogen",
                "gemini-3.8-flash",
                "gemini-3.6-flash",
                "gemini-3-flash-preview",
            ],
        )
        for model in gemini_models:
            self.assertNotIn("lite", model)
            self.assertNotEqual(model, "gemini-2.5-flash")


class SummarizerRetryTests(unittest.TestCase):
    def test_clients_disable_sdk_implicit_retries(self):
        created = []

        def fake_openai(**kwargs):
            created.append(kwargs)
            return object()

        env = {"GEMINI_API_KEY": "g-key", "DEEPSEEK_API_KEY": "d-key", "DASHSCOPE_API_KEY": ""}
        with patch.dict(os.environ, env, clear=False), \
             patch.object(summarizer_mod, "OpenAI", side_effect=fake_openai):
            Summarizer()

        self.assertEqual(len(created), 2)
        for call_kwargs in created:
            self.assertEqual(call_kwargs.get("max_retries"), 0)

    def test_gemini_503_or_429_moves_immediately_to_next_model(self):
        s = Summarizer.__new__(Summarizer)
        s.providers = [{
            "name": "gemini",
            "models": ["gemini-4-hydrogen", "gemini-3.8-flash", "gemini-3.6-flash"],
        }]
        s._clients = {"gemini": object()}
        seen = []

        def fake_call(client, model, title, content):
            seen.append(model)
            if model == "gemini-4-hydrogen":
                raise RuntimeError("Error code: 503 - high demand")
            if model == "gemini-3.8-flash":
                raise RuntimeError("Error code: 429 - resource_exhausted")
            return GOOD_SUMMARY

        s._call_llm = fake_call
        with patch.object(summarizer_mod.time, "sleep") as mock_sleep:
            text, model_used = s.summarize("测试课", "转写内容")

        self.assertEqual(text, GOOD_SUMMARY)
        self.assertEqual(model_used, "gemini/gemini-3.6-flash")
        self.assertEqual(
            seen,
            ["gemini-4-hydrogen", "gemini-3.8-flash", "gemini-3.6-flash"],
        )
        mock_sleep.assert_not_called()

    def test_gemini_still_retries_invalid_summary_output(self):
        s = Summarizer.__new__(Summarizer)
        s.providers = [{
            "name": "gemini",
            "models": ["gemini-4-hydrogen", "gemini-3.8-flash"],
        }]
        s._clients = {"gemini": object()}
        calls = []

        def fake_call(client, model, title, content):
            calls.append(model)
            if len(calls) == 1:
                return "   "
            return GOOD_SUMMARY

        s._call_llm = fake_call
        text, model_used = s.summarize("测试课", "转写内容")

        self.assertEqual(text, GOOD_SUMMARY)
        self.assertEqual(model_used, "gemini/gemini-4-hydrogen")
        self.assertEqual(calls, ["gemini-4-hydrogen", "gemini-4-hydrogen"])

    def test_single_model_provider_keeps_transient_retry(self):
        s = Summarizer.__new__(Summarizer)
        s.providers = [{"name": "deepseek", "models": ["deepseek-v4-pro"]}]
        s._clients = {"deepseek": object()}
        calls = []

        def fake_call(client, model, title, content):
            calls.append(model)
            if len(calls) == 1:
                raise RuntimeError("503 temporarily unavailable")
            return GOOD_SUMMARY

        s._call_llm = fake_call
        with patch.object(summarizer_mod.time, "sleep") as mock_sleep:
            text, model_used = s.summarize("测试课", "转写内容")

        self.assertEqual(text, GOOD_SUMMARY)
        self.assertEqual(model_used, "deepseek/deepseek-v4-pro")
        self.assertEqual(len(calls), 2)
        mock_sleep.assert_called_once_with(20)


if __name__ == "__main__":
    unittest.main()

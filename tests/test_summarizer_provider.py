import os
import sys
import tempfile
import types
import unittest
from pathlib import Path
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

from scripts import merge_db
from src.ai import summarizer as summarizer_mod
from src.ai.summarizer import InvalidSummaryError, Summarizer
from src.data.database import Database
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
                "gemini-3.7-flash",
                "gemini-3.6-flash",
            ],
        )
        for model in gemini_models:
            self.assertNotIn("lite", model)
            self.assertNotEqual(model, "gemini-2.5-flash")
            self.assertNotEqual(model, "gemini-3-flash-preview")


class SummarizerRetryTests(unittest.TestCase):
    def test_402_skips_only_that_provider_until_next_run(self):
        providers = [{"name": name, "models": models, "api_key": "test", "base_url": "test"}
                     for name, models in (("gemini", ["a", "b"]), ("deepseek", ["c", "d"]))]
        payment = RuntimeError("Insufficient balance")
        payment.status_code = 402
        attempts = []

        def unavailable(client, model, title, content):
            attempts.append(model)
            if model in ("a", "b"):
                raise RuntimeError("503 overloaded")
            raise payment

        with patch.object(config, "resolve_model_providers", return_value=providers), \
                patch.object(summarizer_mod, "OpenAI"), \
                patch.object(summarizer_mod.time, "sleep"), \
                patch.object(config, "SUMMARIZE_MAX_PASSES", 2):
            s = Summarizer()
            s._call_llm = unavailable
            for _ in range(2):
                with self.assertRaisesRegex(summarizer_mod.SummaryProvidersExhausted, "402"):
                    s.summarize("course", "material")
            self.assertEqual(attempts, ["a", "b", "a", "b", "c", "a", "b", "a", "b"])
            recovered = Summarizer()
            with patch.object(recovered, "_call_llm", side_effect=[
                RuntimeError("503"), RuntimeError("503"), RuntimeError("503"),
                RuntimeError("503"), GOOD_SUMMARY
            ]):
                self.assertEqual(recovered.summarize("course", "material")[1], "deepseek/c")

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

    def test_gemini_second_pass_retries_only_503_models_not_429(self):
        s = Summarizer.__new__(Summarizer)
        s.providers = [{
            "name": "gemini",
            "models": ["gemini-4-hydrogen", "gemini-3.8-flash", "gemini-3.6-flash"],
        }]
        s._clients = {"gemini": object()}
        seen = []

        def fake_call(client, model, title, content):
            seen.append(model)
            if len(seen) <= 3:
                if model == "gemini-3.8-flash":
                    raise RuntimeError("Error code: 429 - resource_exhausted")
                raise RuntimeError("Error code: 503 - high demand")
            if model == "gemini-3.6-flash":
                return GOOD_SUMMARY
            raise RuntimeError("Error code: 503 - high demand")

        s._call_llm = fake_call
        with patch.object(summarizer_mod.time, "sleep") as mock_sleep:
            text, model_used = s.summarize("测试课", "转写内容")

        self.assertEqual(text, GOOD_SUMMARY)
        self.assertEqual(model_used, "gemini/gemini-3.6-flash")
        self.assertEqual(
            seen,
            [
                "gemini-4-hydrogen",
                "gemini-3.8-flash",
                "gemini-3.6-flash",
                "gemini-4-hydrogen",
                "gemini-3.6-flash",
            ],
        )
        mock_sleep.assert_called_once_with(30)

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

    def test_gemini_cooldown_mode_retries_429_across_passes(self):
        s = Summarizer.__new__(Summarizer)
        s.providers = [{
            "name": "gemini",
            "models": ["gemini-4-hydrogen", "gemini-3.6-flash"],
        }]
        s._clients = {"gemini": object()}
        seen = []

        def fake_call(client, model, title, content):
            seen.append(model)
            # Pass 1 & Pass 2 hit 429/503; Pass 3 succeeds on gemini-3.6-flash.
            if len(seen) <= 4:
                if model == "gemini-4-hydrogen":
                    raise RuntimeError("Error code: 503 - high demand")
                raise RuntimeError("Error code: 429 - resource_exhausted")
            if model == "gemini-3.6-flash":
                return GOOD_SUMMARY
            raise RuntimeError("Error code: 429 - resource_exhausted")

        s._call_llm = fake_call
        with patch.object(config, "SUMMARIZE_COOLDOWN_SEC", 65), \
             patch.object(config, "SUMMARIZE_MAX_PASSES", 4), \
             patch.object(summarizer_mod.time, "sleep") as mock_sleep:
            text, model_used = s.summarize("测试课", "转写内容")

        self.assertEqual(text, GOOD_SUMMARY)
        self.assertEqual(model_used, "gemini/gemini-3.6-flash")
        self.assertEqual(
            seen,
            [
                "gemini-4-hydrogen",
                "gemini-3.6-flash",
                "gemini-4-hydrogen",
                "gemini-3.6-flash",
                "gemini-4-hydrogen",
                "gemini-3.6-flash",
            ],
        )
        self.assertEqual(mock_sleep.call_count, 2)
        mock_sleep.assert_called_with(65)

    def test_gemini_cooldown_paces_between_consecutive_summaries(self):
        s = Summarizer.__new__(Summarizer)
        s.providers = [{
            "name": "gemini",
            "models": ["gemini-4-hydrogen", "gemini-3.6-flash"],
        }]
        s._clients = {"gemini": object()}
        s._call_llm = lambda client, model, title, content: GOOD_SUMMARY

        # 1st call finishes at t=100; 2nd call starts at t=110 (only 10s later)
        # -> should wait 55s before calling LLM again.
        monotonic_values = iter([100.0, 110.0, 170.0])
        with patch.object(config, "SUMMARIZE_COOLDOWN_SEC", 65), \
             patch.object(summarizer_mod.time, "monotonic", side_effect=monotonic_values), \
             patch.object(summarizer_mod.time, "sleep") as mock_sleep:
            s.summarize("测试课1", "转写内容1")
            s.summarize("测试课2", "转写内容2")

        mock_sleep.assert_called_once_with(55.0)


class LiteSummaryQueryTests(unittest.TestCase):
    def test_get_lite_summary_lectures_filters_to_lite_processed_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = Database(str(Path(tmp) / "test.db"))
            db.upsert_course("40122", "人工智能", "魏忠钰")
            db.upsert_course("40392", "算法与数据结构（H）", "黄增峰")
            db.upsert_course("38985", "NLP", "周宝健")

            # Low-tier summarized non-board lectures (should be returned newest first)
            for sid, cid, date, model in [
                ("716325", "40122", "2026-11-26", "gemini/gemini-2.5-flash-lite"),
                ("717666", "40392", "2026-11-27", "gemini/gemini-2.5-flash-lite"),
                ("719712", "40122", "2026-12-01", "gemini/gemini-3-flash-preview"),
                ("700001", "40122", "2026-11-19", "gemini/gemini-3.6-flash"),
                ("756043", "38985", "2026-10-10", "gemini/gemini-3-flash-preview"),
            ]:
                db.insert_lecture(sid, cid, f"{date}第6-8节", date)
                db.update_transcript(sid, "课堂转写文本")
                db.update_summary(sid, GOOD_SUMMARY, model)
                db.mark_processed(sid)

            rows = db.get_lite_summary_lectures(["40122", "40392"], limit=8)
            self.assertEqual([r["sub_id"] for r in rows], ["719712", "717666", "716325"])
            self.assertEqual(rows[0]["course_title"], "人工智能")

            # After upgrading summary_model, it disappears from the query.
            db.update_summary("719712", GOOD_SUMMARY, "gemini/gemini-4-hydrogen")
            rows_after = db.get_lite_summary_lectures(["40122", "40392"], limit=8)
            self.assertEqual([r["sub_id"] for r in rows_after], ["717666", "716325"])
            db.conn.close()


class MergePptPagesTests(unittest.TestCase):
    def test_merge_progresses_pending_ppt_pages_to_done_without_clobbering_done(self):
        with tempfile.TemporaryDirectory() as tmp:
            remote_path = str(Path(tmp) / "remote.db")
            local_path = str(Path(tmp) / "local.db")

            remote_db = Database(remote_path)
            remote_db.upsert_course("38985", "NLP", "周宝健")
            remote_db.insert_lecture("720314", "38985", "2026-12-02第6-8节", "2026-12-02")
            remote_db.insert_ppt_pages_pending(
                "720314",
                [
                    {"page_num": 1, "created_sec": 10, "pptimgurl": "u1"},
                    {"page_num": 2, "created_sec": 20, "pptimgurl": "u2"},
                ],
            )
            base_path = str(Path(tmp) / "base.db")
            baseline = Database(base_path)
            remote_db.conn.backup(baseline.conn)
            baseline.conn.close()
            remote_db.update_ppt_page("720314", 2, "remote-done", "done")
            remote_db.conn.close()

            local_db = Database(local_path)
            local_db.upsert_course("38985", "NLP", "周宝健")
            local_db.insert_lecture("720314", "38985", "2026-12-02第6-8节", "2026-12-02")
            local_db.insert_ppt_pages_pending(
                "720314",
                [
                    {"page_num": 1, "created_sec": 10, "pptimgurl": "u1"},
                    {"page_num": 2, "created_sec": 20, "pptimgurl": "u2"},
                ],
            )
            local_db.update_ppt_page("720314", 1, "local-ocr", "done")
            local_db.update_ppt_page("720314", 2, "should-not-overwrite", "invalid")
            local_db.conn.close()

            merge_db.merge(local_path, remote_path, base_path=base_path)

            merged = Database(remote_path)
            done = {p["page_num"]: p["text"] for p in merged.get_done_ppt_pages("720314")}
            self.assertEqual(done, {1: "local-ocr", 2: "remote-done"})
            self.assertEqual(merged.count_pending_ppt_pages("720314"), 0)
            merged.conn.close()


if __name__ == "__main__":
    unittest.main()

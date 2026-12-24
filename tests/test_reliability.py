"""Exercise the actual queue, SQLite and worker transitions with synthetic inputs."""
import os
from concurrent.futures import Future
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest import TestCase
from unittest.mock import Mock, patch

import main
from src.ai.summarizer import InvalidSummaryError, Summarizer, SummaryProvidersExhausted
from src.ai.transcriber import Transcriber, IncompleteAudioError, NoAudioStreamError
from src.api.icourse import PlaybackError, check_playback_response
from src.data.database import Database
from src.pipeline import ppt_pipeline as ppt
from src.pipeline.lecture_selection import lecture_needs_processing
from src.runtime.scheduler import AudioDownloader


class Reliability(TestCase):
    def setUp(self):
        self.enterContext(patch.dict(os.environ, {"GITHUB_STEP_SUMMARY": "", "ICOURSE_SCAN": "full"}))
        self.enterContext(patch.multiple(main.config, COURSE_IDS=["1"], BOARD_COURSE_IDS=["1"],
                                         ALLOW_NO_VIDEO_FALLBACK=False))
        self.db = Database(":memory:")
        self.addCleanup(self.db.conn.close)
        self.db.upsert_course("1", "demo", "teacher")
        self.db.insert_lecture("100", "1", "test", "2026-01-01")
        self.lec = {"sub_id": "100", "sub_title": "test", "has_playback": True}
        self.client, self.report, self.scheduler = Mock(), Mock(), Mock()
        self.runner = main.LectureRunner(self.client, self.db, self.scheduler, Mock(), Mock(), self.report)
        self.runner._ppt = Mock()
        self.runner._summarizer.summarize.return_value = ("New summary", "test")
        self.tmp = self.enterContext(TemporaryDirectory())

    def row(self):
        return self.db.get_lecture("100")

    def test_same_title_independent_recordings_and_release(self):
        waiting = dict(self.lec, sub_id="101", has_playback=False)
        second = dict(self.lec, sub_id="102")
        for rows in ([waiting, self.lec, second], [second, self.lec, waiting]):
            self.client.get_course_detail.return_value = dict(title="course", teacher="teacher",
                lectures=rows + [dict(self.lec, has_playback=False)])
            queued = main._enumerate_lectures(self.client, self.db, self.report)
            self.assertEqual(sorted(x[2]["sub_id"] for x in queued), ["100", "102"])
        self.client.get_video_url.assert_not_called()

    def test_crawl_continues_and_scan_failure_is_visible(self):
        self.client.discover_terms.return_value = [dict(name=n, code=n, count=1) for n in "ab"]
        self.client.list_semester_courses.side_effect = [TimeoutError(), []]
        self.assertFalse(main._crawl_semester_catalog(self.client, self.db, self.report))
        self.assertEqual(self.client.list_semester_courses.call_count, 2)
        self.client.get_course_detail.side_effect = TimeoutError()
        audit = {}
        self.assertFalse(main._enumerate_lectures(self.client, self.db, self.report, audit))
        self.assertTrue(main._report_coverage(self.db, audit, 0, 0))
        self.assertFalse(self.db.read_meta("last_full_scan"))
        self.assertFalse(main._report_coverage(self.db, {"1": []}, 0, 0))
        self.assertTrue(self.db.read_meta("last_full_scan"))

    def test_no_video_probes_once_without_images_and_recovers(self):
        self.client.get_video_url.return_value = None
        audio = self.scheduler.audio_downloader = AudioDownloader(self.tmp, 1)
        self.addCleanup(audio.shutdown)
        audio.schedule(self.client, "1", "100")
        self.assertIsNone(self.runner.run("1", "demo", self.lec))
        self.assertEqual(self.row()["source_state"], "no_url")
        self.client.get_video_url.assert_called_once()
        self.runner._ppt.submit.assert_not_called()
        self.assertFalse(lecture_needs_processing(self.lec, self.row(), set()))
        self.assertTrue(lecture_needs_processing(dict(self.lec, force_retry=True), self.row(), set()))

    def test_repeated_whole_course_block_warns_once(self):
        self.db.insert_lecture("101", "1", "test", "2026-01-02")
        for sid in ("100", "101"):
            self.db.defer(sid, "no_url")
        audit = {"1": ["100", "101"]}
        self.assertTrue(main._report_coverage(self.db, audit, 2, 0))
        self.assertFalse(main._report_coverage(self.db, audit, 0, 0))

    def test_model_alert_survives_checkpoint_and_retries_without_new_asr(self):
        path = str(Path(self.tmp) / "retry.db")
        summary = Path(self.tmp) / "report"
        self.enterContext(patch.dict(os.environ, {"GITHUB_STEP_SUMMARY": str(summary)}))
        self.enterContext(patch.multiple(main.config, DB_PATH=path, BOARD_COURSE_IDS=[],
                                         SMTP_EMAIL="", SKIP_CATALOG_CRAWL=True))
        self.client.get_course_detail.return_value = dict(
            title="demo", teacher="teacher", lectures=[self.lec])
        self.scheduler.image_cache.wait.return_value = ([], {})
        speech, models = Mock(), Mock()
        speech.transcribe_tail.return_value = ("lecture", [])
        models.summarize.side_effect = [
            SummaryProvidersExhausted("503, 402"), SummaryProvidersExhausted("503"),
            ("recovered summary", "model"),
        ]
        with patch.multiple(main, login_with_retry=Mock(), Reporter=Mock(return_value=self.report),
                            ICourseClient=Mock(return_value=self.client),
                            Scheduler=Mock(return_value=self.scheduler),
                            Transcriber=Mock(return_value=speech), Summarizer=Mock(return_value=models)), \
                patch.object(main.BoardStage, "from_env", return_value=None), \
                patch("time.time", return_value=100000) as clock:
            with self.assertRaises(SystemExit):
                main.run()
            main.run()  # Not due; the previous failure must not turn this run red.
            self.assertEqual(models.summarize.call_count, 1)
            clock.return_value += 3600
            main.run()  # Due, but the same incident is already reported.
            self.assertEqual(models.summarize.call_count, 2)
            clock.return_value += 7200
            main.run()
        speech.transcribe_tail.assert_called_once()
        self.assertEqual(summary.read_text().count("Summary alert"), 1)
        self.assertEqual(summary.read_text().count("pending model retry"), 3)
        db = Database(path)
        self.addCleanup(db.conn.close)
        self.assertEqual(db.get_lecture("100")["summary"], "recovered summary")
        self.assertEqual(db.get_lecture("100")["source_state"], "complete")
        self.assertIsNone(db.get_lecture("100")["retry_at"])
        db.defer("100", "summarize", stage="model")
        self.assertTrue(main._report_coverage(db, {"1": ["100"]}, 1, 0))

    def test_model_alerts_are_per_lecture_and_do_not_mute_other_failures(self):
        self.db.insert_lecture("101", "1", "test", "2026-01-02")
        audit = {"1": ["100", "101"]}
        self.db.defer("101", "not_open")
        self.db.defer("100", "summarize", stage="model")
        with patch("time.time", return_value=100000) as clock:
            self.assertTrue(main._report_coverage(self.db, audit, 1, 0))
            self.assertFalse(main._report_coverage(self.db, audit, 0, 0))
            with patch.dict(os.environ, {"ICOURSE_SCAN": ""}):
                self.assertTrue(main._report_coverage(self.db, audit, 0, 0))
            clock.return_value += 86400
            self.assertTrue(main._report_coverage(self.db, audit, 0, 0))
            self.assertFalse(main._report_coverage(self.db, audit, 0, 0))
            self.db.defer("101", "summarize", stage="model")
            self.assertTrue(main._report_coverage(self.db, audit, 1, 0))
            self.assertFalse(main._report_coverage(self.db, audit, 0, 0))
            self.db.update_error("100", "summarize", "database error")
            self.assertTrue(main._report_coverage(self.db, audit, 1, 0))
            self.assertTrue(main._report_coverage(self.db, {}, 0, 0))

    def test_waiting_for_video_does_not_exhaust_model_retry_budget(self):
        with patch("time.time", return_value=100000) as clock:
            for _ in range(6):
                self.db.defer("100", "not_open")
                delay = self.row()["retry_at"] - clock.return_value
                clock.return_value += delay
            self.assertEqual(delay, 86400)
            for hours in (1, 2, 4, 4):
                self.db.defer("100", "summarize", stage="model")
                self.assertEqual(self.row()["retry_at"], clock.return_value + hours * 3600)
                clock.return_value += hours * 3600

    def test_restricted_and_not_open_are_not_empty(self):
        for code, reason in ((403, "restricted"), (7001, "not_open"), (500, "api_error")):
            with self.assertRaisesRegex(PlaybackError, reason):
                check_playback_response({"code": code})
        check_playback_response({"code": "0"})

    def test_empty_legacy_and_partial_notes_reenter(self):
        self.db.mark_processed("100")
        self.assertTrue(lecture_needs_processing(self.lec, self.row(), {"100"}))
        self.runner._transcriber.transcribe_tail.side_effect = NoAudioStreamError()
        self.assertIsNone(self.runner.run("1", "demo", self.lec))
        self.runner._ppt.submit.return_value.drain.assert_called_once()
        self.assertEqual(self.row()["source_state"], "empty_material")
        self.assertFalse(self.row()["summary"])
        self.db.update_summary("100", "Existing PPT only", "test")
        self.db.mark_source("100", "ppt_only")
        self.db.defer("100", "audio_timeout")
        self.assertEqual(self.row()["summary"], "Existing PPT only")
        self.assertTrue(lecture_needs_processing(self.lec, dict(self.row(), retry_at=0), {"100"}))

    def test_incomplete_never_cached_or_summarized(self):
        self.runner._transcriber.transcribe_tail.side_effect = IncompleteAudioError("partial", 40, 100)
        self.assertIsNone(self.runner.run("1", "demo", self.lec))
        self.assertFalse(self.row()["transcript"])
        self.assertFalse(self.row()["processed_at"])
        self.runner._summarizer.summarize.assert_not_called()

    def test_audio_duration_exit_and_missing_stream(self):
        transcriber = Transcriber.__new__(Transcriber)
        proc = Mock()
        path = Path(self.tmp) / "recording"
        proc.poll.return_value = 1
        with self.assertRaises(NoAudioStreamError):
            transcriber.transcribe_tail(path, proc, [b"Output file does not contain any stream"])
        path.touch()
        transcriber._consume_pcm_stream = Mock(return_value=("speech", [{"text": "speech"}]))
        for rc, expected, actual in ((0, 100, 40), (-9, None, 80)):
            proc.poll.return_value = rc
            transcriber._media_duration = expected
            transcriber._last_duration = actual
            with self.assertRaises(IncompleteAudioError):
                transcriber.transcribe_tail(path, proc, [])

    def test_truncated_model(self):
        response = self.client.chat.completions.create.return_value
        response.choices = [Mock(finish_reason="length")]
        with self.assertRaises(InvalidSummaryError):
            Summarizer.__new__(Summarizer)._call_llm(self.client, "model", "title", "text")

    def test_timeline_board_protection_and_final_email(self):
        segments = [{"start_ms": 20, "end_ms": 100, "text": "sample"}]
        self.db.update_transcript("100", "sample", segments)
        self.assertEqual(self.runner._get_transcript(self.row(), "1", "100"), ("sample", segments))
        self.db.update_summary("100", "Last version", "gemini-lite")
        self.db.mark_processed("100")
        self.assertEqual(main._upgrade_lite_summaries(self.db, Mock(), self.report), 0)
        mail = Mock()
        main._send_email(mail, self.db, self.report, [{"sub_id": "100", "summary": "old"}])
        self.assertEqual(mail.send.call_args.args[0][0]["summary"], "Last version")

    def test_cancelled_spawn_never_starts(self):
        audio = AudioDownloader(self.tmp, 1)
        gate, started = Event(), Event()

        def slow(*args):
            started.set()
            gate.wait(4)
            return "test"

        self.client.get_video_url.side_effect = slow
        self.client.get_stream_params.return_value = ("media", "headers")
        with patch("src.runtime.scheduler.subprocess.Popen") as launch:
            audio.schedule(self.client, "1", "100")
            self.assertTrue(started.wait(2))
            worker = audio._pending["100"]
            audio.release("100")
            audio.shutdown()
            gate.set()
            worker.join(2)
            self.assertFalse(worker.is_alive())
            launch.assert_not_called()
            self.assertEqual(audio.active_count, 0)

    def test_partial_run_checkpoints_then_recovers_without_resummarizing(self):
        output = Path(self.tmp) / "outputs"
        summary = Path(self.tmp) / "coverage"
        path = str(Path(self.tmp) / "courses.db")
        self.enterContext(patch.dict(os.environ, {"GITHUB_OUTPUT": str(output),
                                                   "GITHUB_STEP_SUMMARY": str(summary)}))
        self.enterContext(patch.multiple(main.config, COURSE_IDS=["1", "2"], BOARD_COURSE_IDS=[],
                                         DB_PATH=path, SMTP_EMAIL="", SKIP_CATALOG_CRAWL=True))
        self.scheduler.image_cache.wait.return_value = ([], {})
        models = Mock()
        models.summarize.return_value = ("first lecture summary", "model")
        speech = Mock()
        speech.transcribe_tail.return_value = (
            "lecture", [{"start_ms": 1000, "end_ms": 9000, "text": "lecture"}])
        detail = dict(title="demo", teacher="teacher", lectures=[self.lec])
        self.client.get_course_detail.side_effect = [
            detail, TimeoutError(), detail, dict(title="other", teacher="teacher", lectures=[])]
        with patch.multiple(main, login_with_retry=Mock(), Reporter=Mock(return_value=self.report),
                            ICourseClient=Mock(return_value=self.client),
                            Scheduler=Mock(return_value=self.scheduler),
                            Transcriber=Mock(return_value=speech), Summarizer=Mock(return_value=models)), \
                patch.object(main.BoardStage, "from_env", return_value=None):
            with self.assertRaises(SystemExit):
                main.run()
            self.assertIn("persist=true", output.read_text())
            self.assertIn("Scanned 1/2", summary.read_text())
            db = Database(path)
            self.assertEqual(db.get_lecture("100")["summary"], "first lecture summary")
            self.assertFalse(db.read_meta("last_full_scan"))
            db.conn.close()
            main.run()
        self.assertIn("Scanned 2/2", summary.read_text())
        models.summarize.assert_called_once()
        speech.transcribe_tail.assert_called_once()
        db = Database(path)
        self.assertTrue(db.read_meta("last_full_scan"))
        self.assertTrue(db.read_meta("last_new_summary"))
        db.conn.close()

    def test_only_retry_missing_or_changed_page(self):
        slides = [dict(page_num=n, created_sec=n) for n in (1, 2)]
        self.db.insert_ppt_pages_pending("100", slides)
        self.db.update_ppt_page("100", 1, "valid", "done")
        self.db.update_ppt_page("100", 2, None, "failed")
        self.assertEqual(self.db.prepare_ppt_retry("100"), {1: 1})
        self.db.insert_ppt_pages_pending("100", slides)
        self.assertEqual([r["page_num"] for r in self.db.get_pending_ppt_pages("100")], [2])
        self.db.insert_ppt_pages_pending("100", [dict(page_num=1, created_sec=42)])
        self.assertEqual(self.db.count_pending_ppt_pages("100"), 2)

    def test_prefetched_duplicate_is_not_recognized_twice(self):
        def sync(fn, *args):
            future = Future()
            future.set_result(fn(*args))
            return future

        self.scheduler.image_cache.wait.side_effect = lambda sid: (
            [dict(page_num=n, created_sec=n) for n in (1, 2)], {1: b"AA", 2: b"BB"})
        self.scheduler.submit_ocr.side_effect = sync
        pipeline = ppt.PPTPipeline(self.db, self.scheduler)
        with patch.object(ppt, "compute_dhash", return_value="0000000000000000"), \
                patch.object(ppt, "ocr_image_text", return_value="example course material"), \
                patch.object(ppt, "is_invalid_page", return_value=False):
            pipeline.prefetch_and_ocr(self.client, "1", "100")
            for _ in range(2):
                pipeline.submit(self.client, "1", "100", defer_ocr=True).drain()
        self.assertEqual(self.scheduler.submit_ocr.call_count, 1)
        self.assertEqual(len(self.db.get_done_ppt_pages("100")), 1)

"""Unit tests for evening lecture filtering, local file export, and sealed one-off bundles."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from Crypto.PublicKey import RSA

from src.data.database import Database
from src.pipeline.lecture_selection import is_evening_lecture, should_skip_lecture
from scripts import oneoff_bundle

try:
    from scripts import export_course
    _EXPORT_IMPORT_ERR = None
except ModuleNotFoundError as exc:
    export_course = None
    _EXPORT_IMPORT_ERR = exc


class EveningLectureFilterTests(unittest.TestCase):
    def test_fudan_evening_slots_detected(self):
        for title in (
            "2026-09-16第11-12节",
            "2026-09-30第11-13节",
            "2026-10-14第11-14节",
            "2026-10-28第10-12节",
            "2026-11-11第11节",
            "2026-11-25 晚间讨论课",
        ):
            with self.subTest(title=title):
                self.assertTrue(is_evening_lecture(title))

    def test_fudan_daytime_slots_kept(self):
        for title in (
            "2026-09-14第1-2节",
            "2026-09-16第3-5节",
            "2026-09-21第6-8节",
            "2026-10-05第6-9节",
            "2026-10-12第8-10节",
            "导论课",
            "",
        ):
            with self.subTest(title=title):
                self.assertFalse(is_evening_lecture(title))

    def test_should_skip_lecture_respects_course_id_list(self):
        lec_evening = {"sub_id": "101", "sub_title": "2026-09-16第11-13节"}
        lec_day = {"sub_id": "102", "sub_title": "2026-09-16第6-8节"}
        self.assertTrue(should_skip_lecture("38771", lec_evening, ["38771"]))
        self.assertFalse(should_skip_lecture("38771", lec_day, ["38771"]))
        self.assertFalse(should_skip_lecture("40093", lec_evening, ["38771"]))
        self.assertFalse(should_skip_lecture("38771", lec_evening, []))


class ExportAndBundleTests(unittest.TestCase):
    def test_db_encrypt_decrypt_and_seal_unseal_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            db_path = tmp_path / "oneoff.db"
            db = Database(str(db_path))
            db.upsert_course("38771", "西方哲学史（下）", "孙宁")
            db.insert_lecture("200", "38771", "2026-09-16第3-5节", "2026-09-16")
            db.update_summary("200", "### 康德先验唯心论\n\n核心命题与论证结构。", "gemini/gemini-4-hydrogen")
            db.insert_lecture("199", "38771", "2026-09-09第3-5节", "2026-09-09")
            db.update_summary("199", "### 笛卡尔普遍怀疑\n\n我思故我在。", "gemini/gemini-4-hydrogen")
            db.conn.close()

            # Verify encrypt-db / decrypt-db roundtrip with WAL checkpoint
            os.environ["STUID"] = "20260000001"
            os.environ["UISPSW"] = "test-pass"
            try:
                enc_path = tmp_path / "oneoff.db.enc"
                dec_path = tmp_path / "restored.db"
                oneoff_bundle.encrypt_db(str(db_path), str(enc_path))
                oneoff_bundle.decrypt_db(str(enc_path), str(dec_path))
                self.assertTrue(dec_path.is_file())
                oneoff_bundle.print_status(str(dec_path), "38771")
            finally:
                os.environ.pop("STUID", None)
                os.environ.pop("UISPSW", None)

            # Verify RSA-OAEP + AES-GCM seal/unseal roundtrip
            sample_dir = tmp_path / "sample_pdfs"
            sample_dir.mkdir()
            (sample_dir / "test.pdf").write_bytes(b"%PDF-1.4 sample")
            (sample_dir / "manifest.json").write_text('{"ok": true}', encoding="utf-8")
            key = RSA.generate(2048)
            bundle_bin = tmp_path / "bundle.bin"
            oneoff_bundle.seal_directory(str(sample_dir), str(bundle_bin), key.publickey().export_key())
            extracted_dir = tmp_path / "extracted"
            extracted = oneoff_bundle.unseal_to_directory(
                str(bundle_bin), key.export_key(), str(extracted_dir)
            )
            self.assertEqual(len(extracted), 2)
            self.assertEqual((extracted_dir / "test.pdf").read_bytes(), b"%PDF-1.4 sample")

    def test_export_output_dir_without_smtp(self):
        if export_course is None:
            self.skipTest(f"export_course not importable here: {_EXPORT_IMPORT_ERR}")
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            db_path = tmp_path / "oneoff.db"
            db = Database(str(db_path))
            db.upsert_course("38771", "西方哲学史（下）", "孙宁")
            db.insert_lecture("200", "38771", "2026-09-16第3-5节", "2026-09-16")
            db.update_summary("200", "### 康德先验唯心论\n\n核心命题与论证结构。", "gemini/gemini-4-hydrogen")
            db.insert_lecture("199", "38771", "2026-09-09第3-5节", "2026-09-09")
            db.update_summary("199", "### 笛卡尔普遍怀疑\n\n我思故我在。", "gemini/gemini-4-hydrogen")
            db.conn.close()

            out_dir = tmp_path / "out_md"
            env = {k: v for k, v in os.environ.items() if k not in ("SMTP_EMAIL", "SMTP_PASSWORD", "RECEIVER_EMAIL")}
            res = subprocess.run(
                [
                    sys.executable,
                    "scripts/export_course.py",
                    "--db",
                    str(db_path),
                    "--course-id",
                    "38771",
                    "--md",
                    "--output-dir",
                    str(out_dir),
                ],
                env=env,
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertIn("[OK] Saved:", res.stdout)
            manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
            self.assertEqual(len(manifest), 1)
            self.assertEqual(manifest[0]["lecture_count"], 2)
            md_file = out_dir / manifest[0]["filename"]
            md_text = md_file.read_text(encoding="utf-8")
            # Chronological order: 09-09 before 09-16
            self.assertLess(md_text.index("2026-09-09"), md_text.index("2026-09-16"))

            # Verify HTML PDF template includes TOC and lecture headings
            html = export_course._build_html(
                "西方哲学史（下）",
                "孙宁",
                [
                    {"sub_id": "199", "sub_title": "2026-09-09第3-5节", "date": "2026-09-09", "summary": "测试一"},
                    {"sub_id": "200", "sub_title": "2026-09-16第3-5节", "date": "2026-09-16", "summary": "测试二"},
                ],
                pdf=True,
            )
            self.assertIn('class="toc"', html)
            self.assertIn('class="lecture-heading"', html)
            self.assertIn("@bottom-center", html)


if __name__ == "__main__":
    unittest.main()

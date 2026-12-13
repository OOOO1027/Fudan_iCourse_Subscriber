"""Offline publication tests. All git remotes are temporary local directories."""
import os
from pathlib import Path
import shutil
import sqlite3
import subprocess
import tempfile
import unittest
from contextlib import chdir, closing
from unittest.mock import patch

from scripts import data_branch as branch
from scripts.merge_db import merge
from scripts import db_shard
from src.data.database import Database
from src.data.sharder import shard_database, reassemble_database


class PublicationTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.enterContext(chdir(temp.name))
        self.enterContext(patch.dict(os.environ, {
            "ICOURSE_DATA_KEY": "", "GITHUB_STEP_SUMMARY": "",
            "STUID": "demo", "UISPSW": "fixtures", "ALLOW_INITIAL_DB": "1",
            "SUBSCRIBED_COURSE_IDS": "1", "GIT_ALLOW_PROTOCOL": "file",
        }))
        db = Database("seed.db")
        for cid in ("1", "2"):
            db.upsert_course(cid, "demo", "test")
            db.insert_lecture(cid, cid, "title", "2026-12-01")
            db.update_summary(cid, "old", "sample")
        db.conn.close()

    def test_roundtrip_and_corrupt_manifest_never_replace_target(self):
        index = shard_database("seed.db", "out", "test")
        reassemble_database(index, "out/shards", "copy.db", "test")
        before = Path("copy.db").read_bytes()
        self.assertEqual(self.read("copy.db"), [("1", "old"), ("2", "old")])
        for bad in ({"sha256": "0" * 64}, {"size": 1}, {"name": "missing.db.gz.enc"}):
            broken = [*index["shards"][:-1], {**index["shards"][-1], **bad}]
            with self.assertRaises((ValueError, FileNotFoundError)):
                reassemble_database({**index, "shards": broken}, "out/shards", "copy.db", "test")
            self.assertEqual(Path("copy.db").read_bytes(), before)
        with self.assertRaises(ValueError):
            reassemble_database({"shards": []}, "out/shards", "copy.db", "test")

    def read(self, name):
        with closing(sqlite3.connect(name)) as conn:
            return conn.execute("SELECT sub_id,summary FROM lectures ORDER BY sub_id").fetchall()

    def test_offline_key_rotation_preserves_both_snapshots(self):
        db_shard._cmd_shard("seed.db", "original")
        with patch.dict(os.environ, {"NEW_ICOURSE_DATA_KEY": "X" * 32}):
            db_shard.rekey("original", "rotated")
            with self.assertRaises(ValueError):
                db_shard.rekey("original", "rotated")
        with patch.dict(os.environ, {"ICOURSE_DATA_KEY": "X" * 32}):
            db_shard._cmd_reassemble("rotated", "after.db")
        db_shard._cmd_reassemble("original", "before.db")
        self.assertEqual(self.read("before.db"), self.read("after.db"))

    def test_stale_snapshot_and_same_row_conflict(self):
        for name in ("local.db", "remote.db"):
            shutil.copyfile("seed.db", name)
        db = Database("remote.db")
        db.update_summary("1", "new", "sample")
        db.conn.close()
        branch.delete_selected(Path("remote.db"), "2", "")
        merge("local.db", "remote.db", base_path="seed.db")
        self.assertEqual(self.read("remote.db"), [("1", "new")])
        db = Database("local.db")
        db.update_summary("1", "concurrent", "sample")
        db.conn.close()
        with self.assertRaises(ValueError):
            merge("local.db", "remote.db", base_path="seed.db")
        self.assertEqual(self.read("remote.db"), [("1", "new")])

    def test_delete_checks_membership_and_rolls_back(self):
        for courses, lectures in (("2", "1"), ("1,2", "1"), ("1,3", ""), ("1", "1,invalid")):
            with self.assertRaises(ValueError):
                branch.delete_selected(Path("seed.db"), courses, lectures)
        self.assertEqual(len(self.read("seed.db")), 2)

    def test_last_lecture_removal_keeps_course(self):
        branch.delete_selected(Path("seed.db"), "1", "1")
        self.assertEqual(self.read("seed.db"), [("2", "old")])
        with closing(sqlite3.connect("seed.db")) as conn:
            self.assertEqual(conn.execute("SELECT count(*) FROM courses").fetchone()[0], 2)

    def test_network_failure_cannot_initialize(self):
        with patch.object(subprocess, "run", side_effect=OSError):
            with self.assertRaises(OSError):
                branch.checkout()
        self.assertFalse(branch.READY.exists())

    def test_two_publishers_and_recovery_point(self):
        origin = Path.cwd() / "remote.git"
        branch.git("init", "-q", "--bare", str(origin))
        for name in ("initial", "a", "b"):
            Path(name).mkdir()
            with chdir(name):
                branch.git("init", "-q")
                branch.git("remote", "add", "origin", str(origin))
                branch.checkout()
                if name == "initial":
                    shutil.copyfile("../seed.db", branch.DB)
                    branch.publish()
        with chdir("a"):
            db = Database(str(branch.DB))
            db.update_summary("1", "first", "sample")
            db.conn.close()
            branch.publish()
        with chdir("b"):
            db = Database(str(branch.DB))
            db.update_summary("2", "second", "sample")
            db.conn.close()
            branch.publish()
            tip = branch.fetch_head()
            branch.restore(tip, Path("current.db"))
            self.assertEqual(self.read("current.db"), [("1", "first"), ("2", "second")])
            branch.git("fetch", "--depth=2", "origin", "data")
            branch.restore(tip + "^", Path("previous.db"))
            self.assertEqual(self.read("previous.db"), [("1", "first"), ("2", "old")])
            files = branch.git("ls-tree", "-r", "--name-only", tip).splitlines()
            self.assertTrue(all(name.endswith(".enc") for name in files))
        with chdir("a"):
            with self.assertRaises(RuntimeError):
                branch.publish(deleting=True)

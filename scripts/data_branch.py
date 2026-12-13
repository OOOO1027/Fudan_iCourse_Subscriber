"""Shared, fail-closed checkout and compare-and-swap publication for Actions."""
from datetime import datetime, timezone
import gzip
import os
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
from contextlib import closing

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from scripts.db_shard import _password, _cmd_reassemble, _cmd_shard
from scripts.merge_db import merge
from src.data import crypto_box
from src.data.database import Database

ROOT = Path("data")
DB = ROOT / "icourse.db"
BASE = ROOT / "baseline.db"
READY = ROOT / ".validated-head"


def git(*args, **kw):
    return subprocess.check_output(["git", *args], **kw).decode().strip()


def fetch_head():
    result = subprocess.run(["git", "ls-remote", "--exit-code", "--heads", "origin",
                             "refs/heads/data"], stdout=subprocess.DEVNULL)
    if result.returncode == 2:
        return ""
    result.check_returncode()
    git("fetch", "--depth=1", "origin", "+refs/heads/data:refs/remotes/origin/data")
    return git("rev-parse", "refs/remotes/origin/data")


def validate(path):
    if not path.is_file():
        raise ValueError("Missing database")
    with closing(sqlite3.connect(path)) as conn:
        if conn.execute("PRAGMA integrity_check").fetchone() != ("ok",):
            raise ValueError("SQLite integrity failure")
        if conn.execute("PRAGMA foreign_key_check").fetchone():
            raise ValueError("Orphaned course data")
        return tuple(conn.execute(f"SELECT count(*) FROM {t}").fetchone()[0]
                     for t in ("courses", "lectures", "ppt_pages", "meta", "all_courses"))


def restore(head, path):
    files = git("ls-tree", "-r", "--name-only", head, "data/").splitlines()
    if "data/icourse-index.enc" in files:
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            (folder / "shards").mkdir()
            for name in files:
                if name == "data/icourse-index.enc" or re.fullmatch(
                        r"data/shards/[\w-]+\.db\.gz\.enc", name):
                    (folder / name[5:]).write_bytes(subprocess.check_output(
                        ["git", "show", f"{head}:{name}"]))
            _cmd_reassemble(tmp, str(path))
    else:
        legacy = next((f for f in ("data/icourse.db.gz.enc", "data/icourse.db.enc")
                       if f in files), None)
        if not legacy:
            raise ValueError("Existing data branch has no recognized database")
        compressed = legacy.endswith(".gz.enc")
        payload, _ = crypto_box.decrypt_with_fallback(
            subprocess.check_output(["git", "show", f"{head}:{legacy}"]),
            stuid=os.environ["STUID"], uispsw=os.environ["UISPSW"],
            dashscope=os.getenv("DASHSCOPE_API_KEY", ""), smtp=os.getenv("SMTP_PASSWORD", ""),
            validate=crypto_box.is_gzip if compressed else crypto_box.is_sqlite)
        path.write_bytes(gzip.decompress(payload) if compressed else payload)
        Database(str(path)).conn.close()
    validate(path)


def checkout():
    _password()
    ROOT.mkdir(exist_ok=True)
    if any(p.exists() for p in (BASE, DB, READY)):
        raise RuntimeError("Checkout needs a clean runner")
    head = fetch_head()
    if head:
        restore(head, BASE)
    elif os.getenv("ALLOW_INITIAL_DB") == "1":
        Database(str(BASE)).conn.close()
    else:
        raise RuntimeError("No data branch. Initialization requires explicit opt-in.")
    shutil.copyfile(BASE, DB)
    READY.write_text(head or "initial")


def ids(text):
    values = [s.strip() for s in text.split(",")]
    if not all(re.fullmatch("[0-9]+", value) for value in values):
        raise ValueError("Expected a comma separated list of numeric IDs")
    return set(values)


def delete_selected(path, courses, lectures):
    cids = ids(courses)
    sids = ids(lectures) if lectures else set()
    with closing(sqlite3.connect(path)) as conn, conn:
        conn.execute("BEGIN IMMEDIATE")
        if sids and len(cids) != 1:
            raise ValueError("Lecture selection requires exactly one course")
        for cid in cids:
            if not conn.execute("SELECT 1 FROM courses WHERE course_id=?", (cid,)).fetchone():
                raise ValueError("Unknown course")
            members = {row[0] for row in conn.execute(
                "SELECT sub_id FROM lectures WHERE course_id=?", (cid,))}
            if not sids.issubset(members):
                raise ValueError("Lecture does not belong to selected course")
            targets = sids or members
            conn.executemany("DELETE FROM ppt_pages WHERE sub_id=?", [(sid,) for sid in targets])
            conn.executemany("DELETE FROM lectures WHERE sub_id=? AND course_id=?",
                             [(sid, cid) for sid in targets])
            if not sids:
                conn.execute("DELETE FROM courses WHERE course_id=?", (cid,))
            print(f"Selected {len(targets)} lecture(s) for removal.")


def publish(deleting=False):
    base = READY.read_text()
    if base == "initial":
        base = ""
    elif not re.fullmatch("[0-9a-f]{40}", base):
        raise ValueError("Invalid baseline")
    validate(BASE)
    validate(DB)
    head = fetch_head()
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        source = DB
        if base != head:
            if deleting or not base or not head:
                raise RuntimeError("Database moved during operation; stopped")
            source = folder / "remote.db"
            restore(head, source)
            merge(DB, source, base_path=BASE)
            # An older run must not overwrite newer subscription metadata.
            os.environ.pop("SUBSCRIBED_COURSE_IDS", None)
        output = folder / "data"
        _cmd_shard(str(source), str(output))
        verified = folder / "verified.db"
        _cmd_reassemble(str(output), str(verified))
        if validate(source) != validate(verified):
            raise ValueError("Round-trip count mismatch")
        env = dict(os.environ, GIT_INDEX_FILE=str(folder / "index"),
                   GIT_AUTHOR_NAME="github-actions[bot]", GIT_COMMITTER_NAME="github-actions[bot]",
                   GIT_AUTHOR_EMAIL="41898282+github-actions[bot]@users.noreply.github.com",
                   GIT_COMMITTER_EMAIL="41898282+github-actions[bot]@users.noreply.github.com")
        git("read-tree", "--empty", env=env)
        for file in sorted(output.rglob("*.enc")):
            blob = git("hash-object", "-w", str(file))
            git("update-index", "--add", "--cacheinfo",
                f"100644,{blob},{file.relative_to(folder).as_posix()}", env=env)
        tree = git("write-tree", env=env)
        parents = []
        if head:
            old = git("rev-parse", head + "^{tree}")
            if old == tree:
                print("Encrypted data unchanged.")
                return
            # Keep one recovery point without growing the branch indefinitely.
            if not deleting:
                previous = git("commit-tree", old, "-m", "Previous encrypted snapshot", env=env)
                parents = ["-p", previous]
        commit = git("commit-tree", tree, *parents, "-m", "Publish verified encrypted data", env=env)
        git("push", f"--force-with-lease=refs/heads/data:{head}", "origin",
            f"{commit}:refs/heads/data")
        published = datetime.now(timezone.utc).isoformat()
        print("Published verified snapshot", commit[:12], published)
        if os.getenv("GITHUB_STEP_SUMMARY"):
            with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as stream:
                print(f"Verified data publication: {commit[:12]} at {published}", file=stream)


if __name__ == "__main__":
    if sys.argv[1:] == ["checkout"]:
        checkout()
    elif sys.argv[1:] == ["publish"]:
        publish()
    elif sys.argv[1:] == ["delete"]:
        delete_selected(DB, os.environ["DELETE_COURSES"], os.environ.get("DELETE_LECTURES", ""))
        publish(deleting=True)
    else:
        raise SystemExit("Expected checkout, publish or delete")

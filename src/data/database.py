"""SQLite storage for tracking courses and lectures."""

import os
import json
import time
import sqlite3
import threading
from datetime import datetime

from src.runtime import config
from src.data.schema import (
    LECTURES_MIGRATION_COLUMNS,
    PPT_PAGES_MIGRATION_COLUMNS,
    SCHEMA_SQL,
)


class Database:
    """SQLite database for course and lecture tracking.

    Thread safety: ``check_same_thread=False`` lets OCR worker threads share
    one connection.  The plain sqlite3 wrapper is *not* internally
    thread-safe at the cursor level. Serialize write transactions: prefetched
    OCR for the next lecture can overlap commits for the current summary.
    """

    def __init__(self, db_path: str | None = None):
        self.db_path = db_path or config.DB_PATH
        os.makedirs(os.path.dirname(self.db_path) or ".", exist_ok=True)
        self.conn = sqlite3.connect(self.db_path, check_same_thread=False)
        # WAL gets readers (the frontend's read-only export step, or the
        # status badge in long runs) off the writer's lock chain, so the
        # nightly run's many small writes don't block ad-hoc reads.  Pair
        # with NORMAL sync for ~3-4x write throughput vs FULL — safe enough
        # given the workflow re-encrypts + uploads after the run completes.
        self.conn.execute("PRAGMA journal_mode=WAL")
        self.conn.execute("PRAGMA synchronous=NORMAL")
        self.conn.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        self._init_tables()

    def _init_tables(self):
        with self._lock, self.conn:
            self.conn.executescript(SCHEMA_SQL)

            existing_lectures = {
                row[1]
                for row in self.conn.execute("PRAGMA table_info(lectures)").fetchall()
            }
            for col, typedef in LECTURES_MIGRATION_COLUMNS:
                if col not in existing_lectures:
                    self.conn.execute(
                        f"ALTER TABLE lectures ADD COLUMN {col} {typedef}"
                    )

            existing_ppt = {
                row[1]
                for row in self.conn.execute(
                    "PRAGMA table_info(ppt_pages)"
                ).fetchall()
            }
            for col, typedef in PPT_PAGES_MIGRATION_COLUMNS:
                if col not in existing_ppt:
                    self.conn.execute(
                        f"ALTER TABLE ppt_pages ADD COLUMN {col} {typedef}"
                    )

    def write_meta(self, key: str, value: str):
        """Persist a key-value pair (e.g. COURSE_IDS from CI secret)."""
        with self._lock, self.conn:
            self.conn.execute(
                "INSERT OR REPLACE INTO meta (key, value) VALUES (?, ?)",
                (key, value),
            )

    def read_meta(self, key: str) -> str | None:
        row = self.conn.execute(
            "SELECT value FROM meta WHERE key = ?", (key,),
        ).fetchone()
        return row["value"] if row else None

    def upsert_course(self, course_id: str, title: str, teacher: str):
        with self._lock, self.conn:
            self.conn.execute(
                """INSERT INTO courses (course_id, title, teacher)
                   VALUES (?, ?, ?)
                   ON CONFLICT(course_id) DO UPDATE SET
                       title=excluded.title, teacher=excluded.teacher""",
                (course_id, title, teacher),
            )

    def upsert_all_courses_for_term(self, term: str,
                                    rows: list[dict]) -> tuple[int, int]:
        """Replace the catalog of courses for ``term``.

        Each row in ``rows`` must have at minimum ``course_id``; ``title``,
        ``teacher``, ``dept`` are optional.  Rows with course_ids missing
        from the new list are DELETE-d for this term (so dropped courses
        disappear from the frontend picker).

        Returns ``(deleted, upserted)``.

        We delete-then-upsert under one transaction so the term's catalog
        is never half-empty during a concurrent frontend export.
        """
        now = datetime.now().isoformat()
        keep_ids = {str(r["course_id"]) for r in rows if r.get("course_id")}
        with self._lock, self.conn:
            if keep_ids:
                placeholders = ",".join("?" * len(keep_ids))
                cur = self.conn.execute(
                    f"""DELETE FROM all_courses
                        WHERE term = ?
                          AND course_id NOT IN ({placeholders})""",
                    [term, *keep_ids],
                )
            else:
                cur = self.conn.execute(
                    "DELETE FROM all_courses WHERE term = ?", (term,),
                )
            deleted = cur.rowcount or 0
            upserted = 0
            for r in rows:
                cid = r.get("course_id")
                if not cid:
                    continue
                self.conn.execute(
                    """INSERT INTO all_courses
                          (course_id, term, title, teacher, dept, last_seen_at)
                       VALUES (?, ?, ?, ?, ?, ?)
                       ON CONFLICT(course_id, term) DO UPDATE SET
                          title=excluded.title,
                          teacher=excluded.teacher,
                          dept=excluded.dept,
                          last_seen_at=excluded.last_seen_at""",
                    (str(cid), term,
                     r.get("title"), r.get("teacher"), r.get("dept"), now),
                )
                upserted += 1
        return deleted, upserted

    def list_all_courses(self, term: str | None = None) -> list[dict]:
        """Return the full course catalog, optionally scoped to a term.

        Ordered by term DESC, then title — newest semester first so the
        frontend picker shows current-term courses on top.
        """
        if term is None:
            rows = self.conn.execute(
                "SELECT * FROM all_courses ORDER BY term DESC, title"
            ).fetchall()
        else:
            rows = self.conn.execute(
                "SELECT * FROM all_courses WHERE term = ? ORDER BY title",
                (term,),
            ).fetchall()
        return [dict(r) for r in rows]

    def has_all_courses(self) -> bool:
        """True if the catalog has any rows — cheap existence probe.

        Used by the nightly run to decide whether to skip the catalog
        crawl on non-5th/25th days.  ``SELECT 1 ... LIMIT 1`` runs in
        microseconds even with 20k rows; the previous ``bool(list_all_courses())``
        materialised the whole catalog into Python just to call ``bool`` on it.
        """
        return self.conn.execute(
            "SELECT 1 FROM all_courses LIMIT 1"
        ).fetchone() is not None

    def insert_lecture(
        self, sub_id: str, course_id: str, sub_title: str, date: str
    ) -> bool:
        """Insert a new lecture. Returns True if inserted, False if already exists."""
        try:
            with self._lock, self.conn:
                self.conn.execute(
                    """INSERT INTO lectures (sub_id, course_id, sub_title, date)
                       VALUES (?, ?, ?, ?)""",
                    (sub_id, course_id, sub_title, date),
                )
            return True
        except sqlite3.IntegrityError:
            return False

    def get_processed_sub_ids(self, course_id: str) -> set[str]:
        """Return sub_ids that have been fully processed."""
        rows = self.conn.execute(
            "SELECT sub_id FROM lectures WHERE course_id = ? AND processed_at IS NOT NULL",
            (course_id,),
        ).fetchall()
        return {row["sub_id"] for row in rows}

    def get_unprocessed_lectures(self, course_id: str | None = None,
                                  max_errors: int = 3) -> list[dict]:
        """Return lectures that need (re-)processing.

        Only returns lectures whose ``error_count`` is below *max_errors* —
        a permanently-failing lecture (e.g. ``get-sub-info`` RuntimeError
        for a removed recording) is abandoned after that many attempts
        rather than clogging every workflow run.
        """
        query = (
            "SELECT * FROM lectures"
            " WHERE processed_at IS NULL"
            "   AND (error_count IS NULL OR error_count < ?)"
        )
        params: tuple = (max_errors,)
        if course_id:
            query += " AND course_id = ?"
            params = (max_errors, course_id)
        rows = self.conn.execute(query, params).fetchall()
        return [dict(row) for row in rows]

    def update_transcript(self, sub_id: str, transcript: str, segments=None):
        with self._lock, self.conn:
            self.conn.execute(
                "UPDATE lectures SET transcript=?, segments_json=? WHERE sub_id=?",
                (transcript, json.dumps(segments, ensure_ascii=False) if segments else None, sub_id),
            )

    def defer(self, sub_id, reason, *, stage="playback"):
        """Back off per stage. Waiting for a replay must not delay its first model retry."""
        max_delay = 4 * 3600 if stage == "model" else 86400
        with self._lock, self.conn:
            self.conn.execute("""
                UPDATE lectures SET error_stage=:stage, error_msg=:reason,
                  source_state=CASE WHEN source_state IN ('ppt_only', 'ocr_partial')
                                    THEN source_state ELSE :reason END,
                  retry_at=:now + CASE WHEN error_stage=:stage
                      THEN min(:cap, 3600 * (1 << min(5, coalesce(error_count,0))))
                      ELSE 3600 END,
                  error_count=CASE WHEN error_stage=:stage
                      THEN coalesce(error_count,0)+1 ELSE 1 END
                WHERE sub_id=:sid
            """, dict(stage=stage, reason=reason, now=int(time.time()), cap=max_delay, sid=sub_id))

    def mark_source(self, sub_id, state, retry_at=None):
        with self._lock, self.conn:
            self.conn.execute("UPDATE lectures SET source_state=?, retry_at=? WHERE sub_id=?",
                              (state, retry_at, sub_id))

    def mark_processed(self, sub_id: str):
        with self._lock, self.conn:
            self.conn.execute(
                "UPDATE lectures SET processed_at = ? WHERE sub_id = ?",
                (datetime.now().isoformat(), sub_id),
            )

    def mark_emailed(self, sub_id: str):
        with self._lock, self.conn:
            self.conn.execute(
                "UPDATE lectures SET emailed_at = ? WHERE sub_id = ?",
                (datetime.now().isoformat(), sub_id),
            )

    def mark_emailed_batch(self, sub_ids: list[str]):
        """Mark multiple lectures as emailed in a single transaction."""
        if not sub_ids:
            return
        now = datetime.now().isoformat()
        with self._lock, self.conn:
            self.conn.executemany(
                "UPDATE lectures SET emailed_at = ? WHERE sub_id = ?",
                [(now, sid) for sid in sub_ids],
            )

    def update_error(self, sub_id: str, stage: str, error_msg: str):
        # Raw FFmpeg / HTTP errors may contain credentials.
        self.defer(sub_id, stage, stage=stage)

    def clear_error(self, sub_id: str):
        """Clear error state after successful processing."""
        with self._lock, self.conn:
            self.conn.execute(
                """UPDATE lectures
                   SET error_stage = NULL, error_msg = NULL, error_count = 0
                   WHERE sub_id = ?""",
                (sub_id,),
            )

    def update_ppt_page(self, sub_id: str, page_num: int,
                        text: str | None, status: str):
        """Mark a page's OCR result.

        ``status`` is free-form (no CHECK constraint); the pipeline uses
        'done' | 'failed' | 'dedup_dropped' | 'invalid'. ``get_done_ppt_pages``
        only surfaces 'done', so dropped/invalid pages naturally vanish from
        the prompt.

        Thread-safe: the OCR pool workers all hit this method, so the write
        is serialised on ``self._lock``.
        """
        with self._lock, self.conn:
            self.conn.execute(
                """UPDATE ppt_pages
                   SET text = ?, ocr_status = ?, ocr_at = ?
                   WHERE sub_id = ? AND page_num = ? AND ocr_status != 'done'""",
                (text, status, datetime.now().isoformat(), sub_id, page_num),
            )

    def update_ppt_page_dhash(self, sub_id: str, page_num: int,
                              dhash: str | None):
        """Record the perceptual hash of a page; status is left untouched.

        Called between download and OCR so the dedup pass has dhashes for
        every successfully-downloaded page in one place. ``dhash`` may be
        None when image decode fails (treated as 'no dedup signal').

        Locked even though only the main thread normally writes here, so
        a future caller from another thread doesn't silently race.
        """
        with self._lock, self.conn:
            self.conn.execute(
                "UPDATE ppt_pages SET dhash = ? WHERE sub_id = ? AND page_num = ?",
                (dhash, sub_id, page_num),
            )

    def insert_ppt_pages_pending(self, sub_id: str, items: list[dict]) -> int:
        """Bulk-insert PPT page rows with status='pending'.

        items: list of {page_num, created_sec, pptimgurl}.
        Retry pending pages with the current URL. A changed slide timestamp
        invalidates the previous recognition even if page numbers are reused.
        """
        if not items:
            return 0
        with self._lock, self.conn:
            cur = self.conn.executemany(
                """INSERT INTO ppt_pages
                       (sub_id, page_num, created_sec, pptimgurl, ocr_status)
                   VALUES (?, ?, ?, ?, 'pending')
                   ON CONFLICT(sub_id,page_num) DO UPDATE SET
                       created_sec=excluded.created_sec, pptimgurl=excluded.pptimgurl,
                       ocr_status='pending', text=NULL, ocr_at=NULL, dhash=NULL
                   WHERE ppt_pages.created_sec != excluded.created_sec
                      OR (ppt_pages.ocr_status='pending' AND ppt_pages.pptimgurl IS NOT excluded.pptimgurl)""",
                [
                    (sub_id, int(it["page_num"]), int(it["created_sec"]),
                     it.get("pptimgurl"))
                    for it in items
                ],
            )
            return cur.rowcount or 0

    def prepare_ppt_retry(self, sub_id):
        with self._lock, self.conn:
            self.conn.execute("UPDATE ppt_pages SET ocr_status='pending' "
                              "WHERE sub_id=? AND ocr_status='failed'", (sub_id,))
            return dict(self.conn.execute(
                "SELECT page_num, created_sec FROM ppt_pages WHERE sub_id=? AND ocr_status != 'pending'",
                (sub_id,)))

    def has_missing_pages(self, sub_id):
        return bool(self.conn.execute("SELECT 1 FROM ppt_pages WHERE sub_id=? "
                                      "AND ocr_status IN ('failed','pending') LIMIT 1",
                                      (sub_id,)).fetchone())

    def get_pending_ppt_pages(self, sub_id: str) -> list[dict]:
        """Pages still awaiting OCR. Workers claim via update_ppt_page."""
        rows = self.conn.execute(
            """SELECT page_num, created_sec, pptimgurl, dhash
               FROM ppt_pages
               WHERE sub_id = ? AND ocr_status = 'pending'
               ORDER BY created_sec""",
            (sub_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    def get_done_ppt_pages(self, sub_id: str) -> list[dict]:
        """Successfully-OCR'd pages, sorted by time. Used by the bucketer."""
        rows = self.conn.execute(
            """SELECT page_num, created_sec, text
               FROM ppt_pages
               WHERE sub_id = ? AND ocr_status = 'done'
                 AND text IS NOT NULL AND text != ''
               ORDER BY created_sec""",
            (sub_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    def count_pending_ppt_pages(self, sub_id: str) -> int:
        return self.conn.execute(
            "SELECT COUNT(*) FROM ppt_pages "
            "WHERE sub_id = ? AND ocr_status = 'pending'",
            (sub_id,),
        ).fetchone()[0]

    def count_total_ppt_pages(self, sub_id: str) -> int:
        return self.conn.execute(
            "SELECT COUNT(*) FROM ppt_pages WHERE sub_id = ?",
            (sub_id,),
        ).fetchone()[0]

    def update_summary(self, sub_id: str, summary: str, model: str):
        """Save summary and model name."""
        with self._lock, self.conn:
            self.conn.execute(
                """UPDATE lectures
                   SET summary = ?, summary_model = ?
                   WHERE sub_id = ?""",
                (summary, model, sub_id),
            )

    def get_lite_summary_lectures(
        self, course_ids: list[str], limit: int = 8,
    ) -> list[dict]:
        """Return processed lectures in ``course_ids`` summarized by a low-tier
        fallback model (*-lite or gemini-3-flash-preview), newest first, so
        they can be upgraded from stored transcript + PPT OCR without
        re-downloading media."""
        if not course_ids or limit <= 0:
            return []
        placeholders = ",".join("?" * len(course_ids))
        rows = self.conn.execute(
            f"""SELECT l.*, c.title AS course_title
                FROM lectures l
                JOIN courses c ON l.course_id = c.course_id
                WHERE l.course_id IN ({placeholders})
                  AND l.processed_at IS NOT NULL
                  AND l.error_stage IS NULL
                  AND coalesce(l.source_state, 'complete') = 'complete'
                  AND l.transcript IS NOT NULL
                  AND trim(l.transcript) != ''
                  AND (
                      lower(COALESCE(l.summary_model, '')) LIKE '%lite%'
                      OR lower(COALESCE(l.summary_model, '')) LIKE '%gemini-3-flash-preview%'
                  )
                ORDER BY l.date DESC, l.sub_id DESC
                LIMIT ?""",
            (*course_ids, limit),
        ).fetchall()
        return [dict(r) for r in rows]

    def reset_emailed(self, sub_id: str):
        """Clear emailed_at so a re-summarized lecture re-sends on next run."""
        with self._lock, self.conn:
            self.conn.execute(
                "UPDATE lectures SET emailed_at = NULL WHERE sub_id = ?",
                (sub_id,),
            )

    def get_lecture(self, sub_id: str) -> dict | None:
        """Get a single lecture row by sub_id."""
        row = self.conn.execute(
            "SELECT * FROM lectures WHERE sub_id = ?", (sub_id,)
        ).fetchone()
        return dict(row) if row else None

    def get_unsent_lectures(self) -> list[dict]:
        """Find lectures that are processed but not yet emailed."""
        rows = self.conn.execute(
            """SELECT l.*, c.title AS course_title, c.teacher
               FROM lectures l
               JOIN courses c ON l.course_id = c.course_id
               WHERE l.processed_at IS NOT NULL
                 AND l.emailed_at IS NULL
                 AND l.summary IS NOT NULL""",
        ).fetchall()
        return [dict(row) for row in rows]

    def sync_dates_from_sub(self) -> int:
        """Fix existing date rows where sub_title date differs from date column.

        sub_title format is "2026-03-05第6-8节"; the embedded date is the
        real class date. Returns number of rows corrected.
        """
        with self._lock, self.conn:
            cur = self.conn.execute(r"""
                UPDATE lectures
                SET date = substr(sub_title, 1, 10)
                WHERE sub_title GLOB '????-??-??*'
                  AND substr(sub_title, 1, 10) != date
            """)
            return cur.rowcount or 0

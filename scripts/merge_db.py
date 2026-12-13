"""Three-way merge for overlapping runs. Never replay an entire stale DB."""

import sqlite3
from contextlib import closing

KEYS = {
    "courses": ("course_id",),
    "lectures": ("sub_id",),
    "ppt_pages": ("sub_id", "page_num"),
    "all_courses": ("course_id", "term"),
    "meta": ("key",),
}


def merge(local_path, remote_path, *, base_path):
    """Apply local changes only if the remote still matches the read snapshot.

    Only catalog refresh may remove rows here. Explicit deletions require a
    matching branch head; they must never silently eat a newly arrived lecture.
    """
    with closing(sqlite3.connect(remote_path)) as conn, conn:
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute("ATTACH DATABASE ? AS baseline", (str(base_path),))
        conn.execute("ATTACH DATABASE ? AS incoming", (str(local_path),))
        for table, keys in KEYS.items():
            cols = [row[1] for row in conn.execute(f"PRAGMA main.table_info({table})")]
            fields = ",".join(cols)
            where = " AND ".join(f"{k}=?" for k in keys)
            indices = [cols.index(k) for k in keys]
            lookup = f"SELECT {fields} FROM {{}}.{table} WHERE {where}"
            rows = conn.execute(
                f"SELECT {fields} FROM incoming.{table} EXCEPT "
                f"SELECT {fields} FROM baseline.{table}"
            )
            for row in rows:
                key = tuple(row[i] for i in indices)
                before = conn.execute(lookup.format("baseline"), key).fetchone()
                current = conn.execute(lookup.format("main"), key).fetchone()
                if current == row:
                    continue
                if table == "ppt_pages" and current:
                    status = cols.index("ocr_status")
                    if current[status] == "done" and row[status] != "done":
                        continue
                if table == "meta" and key[0] in ("last_full_scan", "last_new_summary") and current:
                    if current[1] >= row[1]:
                        continue
                elif before != current:
                    raise ValueError(f"Concurrent {table} change; refusing stale write")
                values = ",".join("?" for _ in cols)
                conn.execute(f"INSERT OR REPLACE INTO main.{table} ({fields}) VALUES ({values})", row)
        conn.execute("""
            DELETE FROM main.all_courses AS live
            WHERE EXISTS (SELECT 1 FROM baseline.all_courses AS old
                WHERE old.term=live.term AND old.course_id=live.course_id
                  AND old.last_seen_at IS live.last_seen_at)
            AND NOT EXISTS (SELECT 1 FROM incoming.all_courses AS new
                WHERE new.term=live.term AND new.course_id=live.course_id)
        """)

"""iCourse Subscriber — top-level orchestration.

The runtime is split across cooperating components — Scheduler (pools +
resource monitor), Reporter (centralised logging), PPTPipeline, LectureRunner,
AudioDownloader.  This file does only orchestration:

  1. Build all components.
  2. Login + enumerate.
  3. Drive LectureRunner across the queued lectures.
  4. Resummarize old (pre-v2) lectures.
  5. Email + bookkeeping.
  6. Shutdown.

Anything more interesting belongs in one of ``src/*`` modules.
"""

import datetime
import json
from collections import Counter
from zoneinfo import ZoneInfo
import os
import time
import traceback

from src.runtime import config
from src.data.database import Database
from src.api.emailer import Emailer
from src.api.icourse import ICourseClient
from src.pipeline.lecture_selection import (
    lecture_needs_processing,
    should_skip_lecture,
)
from src.pipeline.board_stage import BoardStage
from src.pipeline.lecture_runner import LectureRunner
from src.runtime.reporter import Reporter
from src.runtime.scheduler import Scheduler
from src.ai.summarizer import Summarizer
from src.ai.transcriber import Transcriber
from src.api.webvpn import WebVPNSession, AuthenticationActionRequired


def login_with_retry(max_attempts: int = 5) -> WebVPNSession:
    """Login to WebVPN + iCourse CAS, retrying on transient failures.

    The iCourse CAS step (authenticate_icourse) has its own inner retry
    loop for transient redirect-chain hiccups; this outer loop only runs
    when those inner retries are exhausted, which generally means the
    WebVPN session itself needs a fresh login.  5 attempts handles the
    long tail of times when CAS rejects multiple fresh sessions in a
    row before letting one through.
    """
    from src.api.session_cache import load_verified_session, save_session
    for attempt in range(max_attempts):
        vpn = WebVPNSession()
        try:
            cached = load_verified_session()
            if cached is not None:
                vpn.session.close()
                save_session(cached)
                return cached
            print(f"\n[Login] WebVPN (attempt {attempt + 1}/{max_attempts})...")
            vpn.login()
            print("[Login] iCourse CAS...")
            vpn.authenticate_icourse()
            save_session(vpn)
            return vpn
        except AuthenticationActionRequired:
            vpn.session.close()
            print("[Login] Official additional verification is required; stopping "
                  "automatic password retries. Course processing has not started.")
            raise
        except Exception as e:
            vpn.session.close()
            if attempt < max_attempts - 1:
                delay = min(30 * (2 ** attempt), 240)
                print(f"  Failed: {type(e).__name__}: {e}; retrying in {delay}s...")
                time.sleep(delay)
            else:
                raise


def _check_session(client: ICourseClient) -> None:
    """Verify WebVPN session; re-login in place if expired.

    Mutates ``client`` so background workers holding the same instance
    automatically pick up refreshed cookies.
    """
    if client.check_alive():
        return
    print("[Session] WebVPN session expired, re-logging in...")
    client.vpn = login_with_retry()
    client._userinfo = None


def _enumerate_lectures(client: ICourseClient, db: Database,
                        reporter: Reporter, audit=None) -> list[tuple[str, str, dict]]:
    """Sync, fast: list every (course_id, course_title, lecture) we'll
    process this run.  Done up-front so the prefetch loop can see across
    course boundaries when picking the "next" lecture."""
    out: list[tuple[str, str, dict]] = []
    for course_id in config.COURSE_IDS:
        try:
            _check_session(client)
            detail = client.get_course_detail(course_id)
            course_title = detail["title"]
            teacher = detail["teacher"]
            lectures = detail["lectures"]
            playback_count = sum(1 for l in lectures if l.get("has_playback"))
            reporter.course_header(
                course_id, course_title, teacher,
                total=len(lectures), playback=playback_count,
            )
            db.upsert_course(course_id, course_title, teacher)

            # Same title can represent different recordings. Prefer the playable
            # entry only when the platform returns the very same ID twice.
            by_id = {}
            for lec in lectures:
                sid = str(lec["sub_id"])
                if sid not in by_id or lec.get("has_playback"):
                    by_id[sid] = lec
            lectures = list(by_id.values())

            if config.SKIP_EVENING_COURSE_IDS and str(course_id) in config.SKIP_EVENING_COURSE_IDS:
                kept_lectures = []
                skipped_evening = 0
                for lec in lectures:
                    if should_skip_lecture(course_id, lec, config.SKIP_EVENING_COURSE_IDS):
                        skipped_evening += 1
                        print(
                            f"  [SkipEvening] {course_id}: skipping "
                            f"{lec.get('sub_title', '')} ({lec.get('sub_id')})",
                            flush=True,
                        )
                    else:
                        kept_lectures.append(lec)
                print(
                    f"  [SkipEvening] {course_id}: kept {len(kept_lectures)}, "
                    f"skipped {skipped_evening} evening lecture(s).",
                    flush=True,
                )
                lectures = kept_lectures

            known_processed = db.get_processed_sub_ids(course_id)
            new_lectures = []
            for lec in lectures:
                sid = str(lec["sub_id"])
                existing = db.get_lecture(sid)
                if not lec.get("has_playback"):
                    if existing and not existing.get("summary"):
                        db.mark_source(sid, "pending_release")
                    continue
                if existing and existing.get("source_state") == "pending_release":
                    lec = dict(lec, force_retry=True)
                if lecture_needs_processing(lec, existing, known_processed):
                    new_lectures.append(lec)
            reporter.course_new_count(len(new_lectures))

            for lecture in new_lectures:
                sub_id = str(lecture["sub_id"])
                db.insert_lecture(
                    sub_id, course_id,
                    lecture.get("sub_title", ""),
                    lecture.get("date", ""),
                )
                out.append((course_id, course_title, lecture))
            if audit is not None:
                audit[course_id] = [str(l["sub_id"]) for l in lectures if l.get("has_playback")]
                reporter.info(f"  Waiting for release: {len(lectures) - len(audit[course_id])}")
        except AuthenticationActionRequired:
            raise
        except Exception as exc:
            reporter.course_enumeration_error(course_id)
            reporter.info(f"::warning::Coverage incomplete: {type(exc).__name__}")
    return out


def _drive_lectures(client: ICourseClient, db: Database,
                    scheduler: Scheduler, transcriber: Transcriber,
                    summarizer: Summarizer, reporter: Reporter,
                    all_lectures: list[tuple[str, str, dict]],
                    email_items: list,
                    boards: BoardStage | None = None) -> None:
    """Phase 2: run each lecture through LectureRunner.

    Pre-schedules the first lecture's prefetch (audio + images) before
    entering the loop; subsequent prefetches are kicked off from inside
    each LectureRunner.run via ``next_info``.
    """
    if not all_lectures:
        return

    first_course, _, first_lec = all_lectures[0]
    first_sid = str(first_lec["sub_id"])
    if not (db.get_lecture(first_sid) or {}).get("transcript"):
        scheduler.prefetch_lecture(client, first_course, first_sid)

    runner = LectureRunner(
        client, db, scheduler, transcriber, summarizer, reporter, boards,
    )

    for i, (course_id, course_title, lecture) in enumerate(all_lectures):
        sub_id = str(lecture["sub_id"])
        next_info: tuple[str, str] | None = None
        if i + 1 < len(all_lectures):
            next_course, _, next_lec = all_lectures[i + 1]
            next_sid = str(next_lec["sub_id"])
            if not (db.get_lecture(next_sid) or {}).get("transcript"):
                next_info = (next_course, next_sid)

        _check_session(client)
        try:
            summary = runner.run(
                course_id, course_title, lecture, next_info=next_info,
            )
            if summary:
                email_items.append({
                    "sub_id": sub_id,
                    "course_title": course_title,
                    "sub_title": lecture.get("sub_title", sub_id),
                    "date": lecture.get("date", ""),
                    "summary": summary,
                })
        except Exception as exc:
            reporter.lecture_error(sub_id)
            current = db.get_lecture(sub_id)
            if not current.get("retry_at") or current["retry_at"] <= time.time():
                db.defer(sub_id, "pipeline", stage="pipeline")
            reporter.info(f"::warning::Lecture deferred: {type(exc).__name__}")
        finally:
            # Belt-and-braces: drop any lingering prefetch entry for this
            # lecture so we don't leak bytes if the runner crashed before
            # PPTPipeline.submit released the cache.
            scheduler.image_cache.discard(sub_id)
            scheduler.audio_downloader.release(sub_id)


def _upgrade_lite_summaries(
    db: Database,
    summarizer: Summarizer | None,
    reporter: Reporter,
    boards: BoardStage | None = None,
    limit: int = 8,
) -> int:
    """Re-summarize non-board lectures that fell back to a *-lite model.

    Board-enabled courses are skipped here and upgraded inside
    ``boards.backfill()`` so their stored board readings and pre-board
    summaries stay intact.
    """
    if summarizer is None or not config.COURSE_IDS:
        return 0
    from src.ai import bucketer
    from src.pipeline.board_stage import is_lite_model

    protected = set(config.BOARD_COURSE_IDS) | set(os.getenv("BOARD_PROTECTED_IDS", "").split(","))
    non_board_ids = [
        cid for cid in config.COURSE_IDS
        if cid not in protected and not (boards is not None and boards.wants(cid))
    ]
    candidates = db.get_lite_summary_lectures(non_board_ids, limit=limit)
    if not candidates:
        return 0

    reporter.resummarize_header(len(candidates))
    upgraded = 0
    for row in candidates:
        sub_id = str(row["sub_id"])
        course_title = row.get("course_title") or row["course_id"]
        sub_title = row.get("sub_title") or sub_id
        if "### 板书记录" in (row.get("summary") or ""):
            continue
        old_model = row.get("summary_model") or ""
        old_len = len(row.get("summary") or "")
        reporter.resummarize_one(course_title, sub_title)
        try:
            kept_pages = db.get_done_ppt_pages(sub_id)
            prompt_text, mode = bucketer.assemble(row["transcript"], json.loads(row.get("segments_json") or "null"), kept_pages)
            reporter.info(
                f"    [Resummarize] {sub_id}: mode={mode}, prompt={len(prompt_text)} chars"
            )
            summary, model_used = summarizer.summarize(course_title, prompt_text)
            if not summary or is_lite_model(model_used):
                reporter.info(
                    f"    [Resummarize] {sub_id}: skipped (model={model_used})"
                )
                continue
            db.update_summary(sub_id, summary, model_used)
            upgraded += 1
            reporter.info(
                f"    [Resummarize] Upgraded {sub_id}: {old_model} -> {model_used} "
                f"({old_len} -> {len(summary)} chars)"
            )
        except Exception as e:
            reporter.info(
                f"    [Resummarize] Failed for {sub_id}: {type(e).__name__}: {e}"
            )
    return upgraded


def _send_email(emailer: Emailer | None, db: Database, reporter: Reporter,
                email_items: list) -> None:
    """Append any previously-processed-but-unsent lectures, then send."""
    if not emailer:
        return
    for item in email_items:
        item["summary"] = db.get_lecture(item["sub_id"])["summary"]
    unsent = db.get_unsent_lectures()
    if unsent:
        seen_sub_ids = {item["sub_id"] for item in email_items}
        for row in unsent:
            if row["sub_id"] not in seen_sub_ids:
                email_items.append({
                    "sub_id": row["sub_id"],
                    "course_title": row["course_title"],
                    "sub_title": row["sub_title"],
                    "date": row["date"],
                    "summary": row["summary"],
                })
        reporter.email_recovered_unsent(len(unsent))

    if not (emailer and email_items):
        return
    try:
        reporter.email_summary(len(email_items))
        if emailer.send(email_items):
            db.mark_emailed_batch([item["sub_id"] for item in email_items])
        else:
            reporter.email_failed()
    except Exception:
        reporter.info("[Email] Failed to send:")
        traceback.print_exc()


def _crawl_semester_catalog(client: ICourseClient, db: Database,
                            reporter: Reporter) -> bool | None:
    """Auto-discover every available semester and refresh ``all_courses``.

    Walks every page of get-course-list for each discovered term and
    replaces the term's catalog in one transaction.  No longer requires
    the ``CRAWL_TERM`` secret — the API tells us what terms exist.
    """
    reporter.info("Discovering available semesters from API...")
    try:
        _check_session(client)
        terms = client.discover_terms()
    except Exception as e:
        reporter.crawl_courses_failed("discovery", e)
        return

    if not terms:
        reporter.info("No semesters found via API discovery.")
        return

    reporter.info(f"Found {len(terms)} semester(s): "
                  f"{', '.join(t['name'] for t in terms)}")

    complete = True
    for term_info in terms:
        code = term_info["code"]
        name = term_info["name"]
        expected = term_info["count"]
        reporter.crawl_courses_start(name)
        t0 = time.time()
        try:
            _check_session(client)
            rows = client.list_semester_courses(code)
            if not rows or len(rows) < int(expected or 0):
                complete = False
                reporter.info(f"  Term {name}: incomplete catalog, keeping existing rows.")
                continue
            # Pass the human-readable term name (not the API code) to the
            # DB so the frontend displays "2025-20262" instead of "25".
            deleted, upserted = db.upsert_all_courses_for_term(name, rows)
            reporter.crawl_courses_done(
                name, len(rows), deleted, upserted, time.time() - t0,
            )
        except Exception as e:
            complete = False
            reporter.crawl_courses_failed(name, e)
            continue
        reporter.info(f"  ({code}) → {expected} API courses, "
                      f"{len(rows)} fetched")

    reporter.info("Semester catalog crawl complete.")
    return complete


def _model_alerts(db, cid, pending, now):
    """Alert once per unresolved lecture per day, independently of retry timing."""
    key = f"model_alerts:{cid}"
    previous = json.loads(db.read_meta(key) or "{}")
    active = {}
    alerts = []
    for sid in pending:
        last = previous.get(sid)
        if last is None or not 0 <= now - last < 86400:
            alerts.append(sid)
            last = now
        active[sid] = last
    # Drop resolved incidents so a later regression gets a fresh alert.
    if active != previous:
        db.write_meta(key, json.dumps(active, sort_keys=True))
    return alerts


def _report_coverage(db, audit, queued, completed, model_stats=None):
    """Account for every advertised replay, including those currently cooling down."""
    missing = set(config.COURSE_IDS) - set(audit)
    lines = [f"Scanned {len(audit)}/{len(set(config.COURSE_IDS))} courses; "
             f"queued {queued}; summarized {completed}."]
    failed = bool(missing)
    full_scan = os.getenv("ICOURSE_SCAN") == "full"
    now = int(time.time())
    block_alerts = []
    for cid, ids in audit.items():
        states = Counter()
        model_pending = []
        for sid in ids:
            row = db.get_lecture(sid) or {}
            if row.get("error_stage"):
                state = row.get("source_state") or "failed"
            elif row.get("summary") and row.get("processed_at"):
                state = row.get("source_state") or "complete"
            else:
                state = "pending"
            states[state] += 1
            if full_scan and row.get("error_stage") == "model" and state == "summarize":
                model_pending.append(str(sid))
            elif state not in ("complete", "ppt_only", "not_open", "no_url",
                               "ocr_partial", "empty_material"):
                failed = True
        if states["complete"] != len(ids):
            print(f"::warning::Course {cid} has outstanding material: {dict(states)}")
        if full_scan:
            alerts = _model_alerts(db, cid, model_pending, now)
            if model_pending:
                lines.append(f"Course {cid}: partial; pending model retry: "
                             f"{', '.join(model_pending)}. Automatic retries continue.")
            if alerts:
                failed = True
                lines.append(f"Summary alert (new or still pending after 24h): {', '.join(alerts)}")
            key = "blocked:" + str(cid)
            if len(ids) >= 2 and states["no_url"] == len(ids):
                signature = ",".join(sorted(ids))
                if db.read_meta(key) != signature:
                    block_alerts.append(cid)
                    db.write_meta(key, signature)
            elif ids and db.read_meta(key):
                db.write_meta(key, "")
        lines.append(f"Course {cid}: {len(ids)} advertised, {dict(states)}")
    if isinstance(model_stats, dict):
        for model, stats in model_stats.items():
            lines.append(f"Model {model}: {stats}")
    if block_alerts:
        failed = True
        lines.append(f"New whole-course playback block: {len(block_alerts)} course(s); daily retries continue.")
    if missing:
        lines.append(f"Failed course scans: {len(missing)}")
    if audit and not missing and full_scan:
        db.write_meta("last_full_scan", datetime.datetime.now(datetime.timezone.utc).isoformat())
    print("\n".join(lines), flush=True)
    if os.getenv("GITHUB_STEP_SUMMARY"):
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as out:
            out.write("### iCourse coverage\n\n" + "\n".join("- " + line for line in lines) + "\n")
    return failed


def _checkpoint(db):
    db.conn.close()
    if os.getenv("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a") as out:
            print("persist=true", file=out)


def run():
    """Single execution of the full pipeline."""
    reporter = Reporter()
    reporter.run_header()

    if not config.COURSE_IDS and not config.CRAWL_TERM:
        reporter.info(
            "No COURSE_IDS configured. Set COURSE_IDS to process lectures "
            "or leave empty for crawl-only mode."
        )
        # Fall through — crawl-only mode is valid.

    db = Database()
    corrected = db.sync_dates_from_sub()
    if corrected:
        print(f"  [Date] Synced {corrected} lecture date(s) from sub_title", flush=True)
    transcriber = Transcriber()
    summarizer = Summarizer() if config.COURSE_IDS else None
    emailer = Emailer() if (
        config.SMTP_EMAIL and config.SMTP_PASSWORD
    ) else None

    vpn = login_with_retry()
    client = ICourseClient(vpn)
    email_items: list = []

    # Refresh the semester catalog: run on the 5th and 25th of each month,
    # or immediately if the database has no catalog data yet.
    has_catalog = db.has_all_courses()
    today = datetime.datetime.now(ZoneInfo("Asia/Shanghai")).date()
    if config.SKIP_CATALOG_CRAWL:
        reporter.info("Skipping catalog crawl (SKIP_CATALOG_CRAWL enabled).")
    elif (not config.COURSE_IDS or not has_catalog or
          (today.day in (5, 25) and db.read_meta("catalog_date") != today.isoformat())):
        if _crawl_semester_catalog(client, db, reporter):
            db.write_meta("catalog_date", today.isoformat())
    else:
        reporter.info("Skipping catalog crawl (has data, not the 5th or 25th).")

    if not config.COURSE_IDS:
        # Crawl-only mode: nothing to process, just persist + exit.
        queries = [q.strip() for q in os.environ.get("CATALOG_QUERY", "").split(",") if q.strip()]
        if queries:
            for row in db.list_all_courses():
                if any(q in (row.get("title") or "") for q in queries):
                    print("[CatalogMatch] " + json.dumps(row, ensure_ascii=False), flush=True)
        reporter.info("\n[Crawl-only mode] No COURSE_IDS — skipping lectures.")
        reporter.run_footer()
        _checkpoint(db)
        return

    scheduler = Scheduler(reporter=reporter)
    # Board pages for the courses in BOARD_COURSE_IDS; None when that is empty.
    boards = BoardStage.from_env(reporter.info)
    if config.BOARD_COURSE_IDS and boards is None:
        reporter.info("::warning::Board stage unavailable; existing board notes are protected.")

    try:
        audit = {}
        all_lectures = _enumerate_lectures(client, db, reporter, audit)
        _drive_lectures(
            client, db, scheduler, transcriber, summarizer, reporter,
            all_lectures, email_items, boards,
        )

    finally:
        scheduler.shutdown()

    _upgrade_lite_summaries(db, summarizer, reporter, boards)

    if boards is not None:
        boards.backfill(client, db, summarizer, _check_session)

    failed = _report_coverage(db, audit, len(all_lectures), len(email_items),
                              getattr(summarizer, "stats", None))
    if email_items:
        db.write_meta("last_new_summary", datetime.datetime.now(datetime.timezone.utc).isoformat())
    _send_email(emailer, db, reporter, email_items)
    _checkpoint(db)
    reporter.run_footer()
    if failed:
        raise SystemExit("Incomplete course scan or processing error. See coverage summary.")


if __name__ == "__main__":
    run()

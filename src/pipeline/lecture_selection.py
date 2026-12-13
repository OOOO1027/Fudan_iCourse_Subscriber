"""Lecture queue selection helpers."""

import re
import time
from collections.abc import Callable, Iterable

from src.ai.summarizer import InvalidSummaryError, Summarizer


PPT_ONLY_SUMMARY_MARKER = "本节没有可用语音转写"

# Fudan University timetable: periods 1-5 morning, 6-10 afternoon,
# 11-14 evening (18:30-22:00).  Match e.g. "第11-12节", "第11-13节", "第10-12节".
_PERIOD_RANGE_RE = re.compile(r"第\s*(\d+)(?:\s*[-~—到]\s*(\d+))?\s*节")


def is_evening_lecture(sub_title: str) -> bool:
    """Return True when *sub_title* denotes a Fudan evening slot (period >= 11)."""
    if not sub_title:
        return False
    if "晚" in sub_title:
        return True
    match = _PERIOD_RANGE_RE.search(sub_title)
    if not match:
        return False
    start = int(match.group(1))
    end = int(match.group(2)) if match.group(2) else start
    return start >= 11 or end >= 11


def should_skip_lecture(
    course_id: str,
    lecture: dict,
    skip_evening_course_ids: Iterable[str],
) -> bool:
    """Return True if *lecture* should be excluded by per-course filters."""
    skip_ids = {str(cid).strip() for cid in skip_evening_course_ids if str(cid).strip()}
    if str(course_id) not in skip_ids:
        return False
    return is_evening_lecture(lecture.get("sub_title", ""))


def has_usable_summary(existing: dict | None) -> bool:
    """Whether an existing lecture row has a summary worth keeping."""
    if not (existing and existing.get("summary")):
        return False
    try:
        Summarizer._validate_summary_text(existing["summary"])
    except InvalidSummaryError:
        return False
    return True


def lecture_needs_processing(
    lecture: dict,
    existing: dict | None,
    processed_sub_ids: set[str],
) -> bool:
    """Return True when a playback lecture should enter this run's queue."""
    if not lecture.get("has_playback"):
        return False

    sub_id = str(lecture["sub_id"])
    if existing and not lecture.get("force_retry"):
        if (existing.get("retry_at") or 0) > time.time():
            return False
        if existing.get("source_state") in ("ppt_only", "ocr_partial"):
            return True
    if sub_id not in processed_sub_ids:
        return True

    if not has_usable_summary(existing):
        return True

    if lecture.get("hidden_playback") and existing is not None:
        if not existing.get("summary"):
            return True
        if not existing.get("transcript") and PPT_ONLY_SUMMARY_MARKER not in existing["summary"]:
            return True

    return False


def promote_hidden_playbacks(
    lectures: list[dict],
    has_video_url: Callable[[str], bool],
) -> tuple[list[dict], int]:
    """Mark non-playback lectures as playable when a deep video URL exists."""
    promoted: list[dict] = []
    promoted_count = 0

    for lecture in lectures:
        if lecture.get("has_playback"):
            promoted.append(lecture)
            continue

        sub_id = str(lecture["sub_id"])
        if has_video_url(sub_id):
            lecture = dict(lecture)
            lecture["has_playback"] = True
            lecture["hidden_playback"] = True
            promoted_count += 1

        promoted.append(lecture)

    return promoted, promoted_count

"""Export all summaries for one or more courses as emails or PDF attachments.

Usage:
    python scripts/export_course.py --course-id 30004
    python scripts/export_course.py --course-id 30004,30005
    python scripts/export_course.py --course-id 30004,30005 --pdf
    python scripts/export_course.py --course-id 30004 --sub-ids 1,2,5

Options:
    --course-id   Comma-separated course IDs to export (required).
    --sub-ids     Optional comma-separated lecture sub_ids.  When set, only
                  lectures with matching sub_id are exported.  Used by the
                  frontend "导出" dialog to honour per-lecture selection.
    --pdf         Convert summaries to PDF and send as attachment.
                  Without this flag the summaries are sent as HTML emails.
    --db          Database path (default: data/icourse.db).

When multiple course IDs are given:
  - PDF mode:  each course becomes a separate PDF; all PDFs are sent in
               a single email as attachments.
  - Email mode: each course is sent as a separate HTML email.
"""

import argparse
import json
import os
import smtplib
import sys
from email import encoders
from email.mime.base import MIMEBase
from email.mime.image import MIMEImage
from email.mime.multipart import MIMEMultipart
from email.mime.text import MIMEText
from email.utils import formataddr
from html import escape

# Allow importing from the project root when run as `python scripts/export_course.py`
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.runtime import config
from src.data.database import Database  # noqa: E402
from src.api.emailer import _EMAIL_CSS, _PYGMENTS_CSS, _md_to_html  # noqa: E402

# Override hardcoded pixel dimensions for PDF rendering.
# WeasyPrint maps CSS px to physical size at 96 DPI, which makes the
# pre-scaled latex images appear too small. This CSS lets the renderer
# size them naturally based on the image's intrinsic dimensions instead.
_PDF_LATEX_CSS = (
    "@page {\n"
    "    size: A4;\n"
    "    margin: 18mm 16mm 20mm 16mm;\n"
    "    @bottom-center {\n"
    "        content: counter(page) \" / \" counter(pages);\n"
    "        font-size: 10px;\n"
    "        color: #7f8c8d;\n"
    "        font-family: \"Microsoft YaHei\", \"Noto Sans CJK SC\", sans-serif;\n"
    "    }\n"
    "}\n"
    "img { max-width: 100% !important; height: auto !important; }\n"
    'body { font-family: "Microsoft YaHei", "Noto Sans CJK SC", sans-serif; max-width: none; padding: 0; font-size: 13.5px; line-height: 1.65; }\n'
    "h1 { color: #1a252f; margin-bottom: 6px; }\n"
    "h2, h3, h4 { page-break-after: avoid; break-after: avoid; }\n"
    "h2.lecture-heading { page-break-before: always; break-before: page; margin-top: 0; }\n"
    ".toc { background: #f8f9fa; border: 1px solid #e1e4e8; border-radius: 6px; padding: 14px 18px; margin: 16px 0 24px 0; }\n"
    ".toc h3 { margin-top: 0; margin-bottom: 8px; color: #2c3e50; }\n"
    ".toc ol { margin: 0; padding-left: 22px; }\n"
    ".toc li { margin-bottom: 3px; }\n"
    ".toc a { color: #2c3e50; text-decoration: none; }\n"
    "table { page-break-inside: auto; font-size: 12.5px; }\n"
    "tr { page-break-inside: avoid; break-inside: avoid; }\n"
    "pre { white-space: pre-wrap; word-break: break-word; font-size: 12px; }\n"
)


def _build_html(course_title: str, teacher: str, lectures: list[dict],
                pdf: bool = False, cid_images: dict | None = None) -> str:
    """Build a complete styled HTML document from course summaries.

    Args:
        cid_images: When provided (dict), LaTeX images are downloaded and
                    embedded via CID references.  The dict is populated with
                    ``{cid_name: png_bytes}`` entries for the caller to attach
                    to the MIME message.
    """
    body_parts = [
        f"<h1>{escape(course_title)}</h1>",
        f"<p>任课教师：{escape(teacher)} &nbsp;|&nbsp; 共 {len(lectures)} 讲</p>",
    ]
    if pdf and len(lectures) > 1:
        toc_items = [
            f'<li><a href="#lec-{idx}">{escape(lec["sub_title"])} '
            f'<small>({escape(lec["date"])})</small></a></li>'
            for idx, lec in enumerate(lectures, 1)
        ]
        body_parts.append(
            '<div class="toc"><h3>目录</h3><ol>' + "\n".join(toc_items) + "</ol></div>"
        )
    else:
        body_parts.append("<hr>")

    for idx, lec in enumerate(lectures, 1):
        cls = ' class="lecture-heading"' if pdf else ""
        body_parts.append(
            f'<h2 id="lec-{idx}"{cls}>{escape(lec["sub_title"])} '
            f"<small>({escape(lec['date'])})</small></h2>"
        )
        body_parts.append(_md_to_html(lec["summary"], cid_images=cid_images))
        if not pdf:
            body_parts.append("<hr>")

    extra_css = f"\n{_PDF_LATEX_CSS}" if pdf else ""
    return (
        "<!DOCTYPE html>"
        "<html><head><meta charset='utf-8'>"
        f"<style>{_EMAIL_CSS}\n{_PYGMENTS_CSS}{extra_css}</style>"
        "</head><body>"
        + "\n".join(body_parts)
        + "</body></html>"
    )


def _build_plain(course_title: str, teacher: str, lectures: list[dict]) -> str:
    """Build a plain-text version of the summaries."""
    parts = [
        f"# 课程：{course_title}",
        f"任课教师：{teacher}",
        # "=" * 40,
    ]
    for lec in lectures:
        # parts.append(f"\n{'─' * 40}")
        parts.append(f"## {lec['sub_title']} ({lec['date']})")
        # parts.append("─" * 40)
        parts.append(lec["summary"])
    return "\n".join(parts)


def _smtp_connect():
    """Return an authenticated SMTP_SSL connection."""
    server = smtplib.SMTP_SSL(config.SMTP_HOST, config.SMTP_PORT)
    server.login(config.SMTP_EMAIL, config.SMTP_PASSWORD)
    return server


def _send_html_email(subject: str, html: str, plain: str,
                     cid_images: dict[str, bytes] | None = None) -> None:
    """Send a multipart HTML email with CID-embedded LaTeX images.

    Uses ``multipart/related`` wrapping ``multipart/alternative`` so that
    CID image references in the HTML resolve correctly, matching the MIME
    structure used in the main programme (``src/emailer.py``).
    """
    msg = MIMEMultipart("related")
    msg["Subject"] = subject
    msg["From"] = formataddr(("iCourse Subscriber", config.SMTP_EMAIL))
    msg["To"] = config.RECEIVER_EMAIL

    msg_alt = MIMEMultipart("alternative")
    msg_alt.attach(MIMEText(plain, "plain", "utf-8"))
    msg_alt.attach(MIMEText(html, "html", "utf-8"))
    msg.attach(msg_alt)

    if cid_images:
        for cid, png_data in cid_images.items():
            img_part = MIMEImage(png_data, "png")
            img_part.add_header("Content-ID", f"<{cid}>")
            img_part.add_header("Content-Disposition", "inline",
                                filename=f"{cid}.png")
            msg.attach(img_part)

    with _smtp_connect() as server:
        server.sendmail(config.SMTP_EMAIL, config.RECEIVER_EMAIL, msg.as_string())


def _send_pdf_email(subject: str,
                    attachments: list[tuple[bytes, str]]) -> None:
    """Send an email with one or more PDF files attached.

    Args:
        attachments: List of ``(pdf_bytes, filename)`` tuples.
    """
    msg = MIMEMultipart()
    msg["Subject"] = subject
    msg["From"] = formataddr(("iCourse Subscriber", config.SMTP_EMAIL))
    msg["To"] = config.RECEIVER_EMAIL

    for pdf_bytes, filename in attachments:
        part = MIMEBase("application", "pdf", name=filename)
        part.set_payload(pdf_bytes)
        encoders.encode_base64(part)
        part.add_header("Content-Disposition", "attachment", filename=filename)
        msg.attach(part)

    with _smtp_connect() as server:
        server.sendmail(config.SMTP_EMAIL, config.RECEIVER_EMAIL, msg.as_string())

def _send_md_email(subject: str, md_content: list[tuple[bytes, str]]) -> None:
    """Send an email with Markdown content.

    Args:
        md_content: List of ``(md_bytes, filename)`` tuples.
    """
    msg = MIMEMultipart()
    msg["Subject"] = subject
    msg["From"] = formataddr(("iCourse Subscriber", config.SMTP_EMAIL))
    msg["To"] = config.RECEIVER_EMAIL

    for md_bytes, filename in md_content:
        part = MIMEBase("text", "markdown", name=filename)
        part.set_payload(md_bytes)
        encoders.encode_base64(part)
        part.add_header("Content-Disposition", "attachment", filename=filename)
        msg.attach(part)

    with _smtp_connect() as server:
        server.sendmail(config.SMTP_EMAIL, config.RECEIVER_EMAIL, msg.as_string())

def _safe_filename(title: str) -> str:
    """Sanitise a course title for use as a filename."""
    return "".join(c if c.isalnum() or c in " _-" else "_" for c in title)


def _query_course(db: Database, course_id: str,
                  sub_ids: list[str] | None = None) -> tuple[str, str, list[dict]] | None:
    """Return ``(course_title, teacher, lectures)`` for *course_id*.

    Returns ``None`` if the course is missing or has no summaries.

    Args:
        sub_ids: When provided, restrict the result to lectures whose
                 ``sub_id`` is in the list.  String comparison — pass the
                 same form the database stores (the schema treats sub_id
                 as TEXT/INTEGER interchangeably).
    """
    course = db.conn.execute(
        "SELECT * FROM courses WHERE course_id = ?", (course_id,)
    ).fetchone()
    if not course:
        print(f"Course {course_id} not found in database – skipping.")
        return None

    course_title = course["title"]
    teacher = course["teacher"]

    rows = db.conn.execute(
        """SELECT sub_id, sub_title, date, summary
           FROM lectures
           WHERE course_id = ? AND summary IS NOT NULL AND TRIM(summary) != ''
           ORDER BY date ASC, CAST(sub_id AS INTEGER) ASC""",
        (course_id,),
    ).fetchall()
    lectures = [dict(row) for row in rows]

    if sub_ids:
        wanted = {str(s) for s in sub_ids}
        lectures = [lec for lec in lectures if str(lec["sub_id"]) in wanted]

    if not lectures:
        print(f"No summaries found for course {course_id} ({course_title}) – skipping.")
        return None

    print(f"Found {len(lectures)} summarized lecture(s) for {course_title}.")
    return course_title, teacher, lectures


def main():
    parser = argparse.ArgumentParser(description="Export course summaries.")
    parser.add_argument(
        "--course-id", required=True,
        help="Comma-separated course IDs to export (e.g. 30004 or 30004,30005)",
    )
    parser.add_argument(
        "--sub-ids", default="",
        help="Optional comma-separated sub_ids; when set, only those "
             "lectures are exported (used by the frontend's per-lecture "
             "selection in the export dialog)",
    )
    parser.add_argument(
        "--pdf",
        action="store_true",
        help="Export as PDF attachment instead of inline HTML email",
    )
    parser.add_argument(
        "--md",
        action="store_true",
        help="Export as Markdown attachment instead of HTML email (experimental)",
    )
    parser.add_argument(
        "--db", default="data/icourse.db",
        help="Database path (default: data/icourse.db)",
    )
    parser.add_argument(
        "--output-dir", default="",
        help="Write exported files directly to this directory instead of sending email",
    )
    args = parser.parse_args()

    if not os.path.isfile(args.db):
        print(f"Database not found: {args.db}")
        sys.exit(1)

    db = Database(args.db)

    # Parse comma-separated course IDs
    course_ids = [cid.strip() for cid in args.course_id.split(",") if cid.strip()]
    if not course_ids:
        print("No valid course IDs provided.")
        sys.exit(1)

    # Parse optional sub_ids filter
    sub_ids = [s.strip() for s in args.sub_ids.split(",") if s.strip()] or None
    if sub_ids:
        print(f"Filtering to {len(sub_ids)} sub_id(s): {', '.join(sub_ids)}")

    output_dir = args.output_dir.strip()
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)
    elif not config.SMTP_EMAIL or not config.SMTP_PASSWORD or not config.RECEIVER_EMAIL:
        print("Email configuration incomplete. Set SMTP_EMAIL, SMTP_PASSWORD, RECEIVER_EMAIL.")
        sys.exit(1)

    manifest: list[dict] = []

    if args.pdf:
        try:
            import weasyprint  # noqa: PLC0415
        except ImportError:
            print("weasyprint is required for PDF export. Install it with: pip install weasyprint")
            sys.exit(1)

        # PDF mode: one PDF per course
        attachments: list[tuple[bytes, str]] = []
        titles: list[str] = []
        for cid in course_ids:
            result = _query_course(db, cid, sub_ids=sub_ids)
            if result is None:
                continue
            course_title, teacher, lectures = result
            titles.append(course_title)

            html = _build_html(course_title, teacher, lectures, pdf=True)
            print(f"Generating PDF for {course_title}...")
            pdf_bytes = weasyprint.HTML(string=html).write_pdf()
            filename = f"{_safe_filename(course_title)}_summaries.pdf"
            attachments.append((pdf_bytes, filename))
            manifest.append({
                "course_id": cid,
                "title": course_title,
                "teacher": teacher,
                "filename": filename,
                "bytes": len(pdf_bytes),
                "lecture_count": len(lectures),
                "lectures": [
                    {
                        "sub_id": str(lec["sub_id"]),
                        "sub_title": lec["sub_title"],
                        "date": lec["date"],
                        "chars": len(lec["summary"] or ""),
                    }
                    for lec in lectures
                ],
            })
            print(f"  PDF ready ({len(pdf_bytes)} bytes): {filename}")

        if not attachments:
            print("No courses with summaries found – nothing to export.")
            sys.exit(0)

        if output_dir:
            for pdf_bytes, filename in attachments:
                out_path = os.path.join(output_dir, filename)
                with open(out_path, "wb") as f:
                    f.write(pdf_bytes)
                print(f"[OK] Saved: {out_path}")
            manifest_path = os.path.join(output_dir, "manifest.json")
            with open(manifest_path, "w", encoding="utf-8") as f:
                json.dump(manifest, f, ensure_ascii=False, indent=2)
            print(f"[OK] Manifest saved: {manifest_path}")
            return

        subject = "[iCourse 课程摘要导出] " + ", ".join(titles)
        total_bytes = sum(len(b) for b, _ in attachments)
        print(f"Sending email with {len(attachments)} PDF(s) ({total_bytes} bytes)...")
        _send_pdf_email(subject, attachments)
        print(f"[OK] Sent: {subject}")

    elif args.md:
        # Markdown mode: one MD file per course
        attachments: list[tuple[bytes, str]] = []
        titles: list[str] = []
        for cid in course_ids:
            result = _query_course(db, cid, sub_ids=sub_ids)
            if result is None:
                continue
            course_title, teacher, lectures = result
            titles.append(course_title)

            markdown:str = _build_plain(course_title, teacher, lectures)
            markdown_bytes = markdown.encode("utf-8")
            filename = f"{_safe_filename(course_title)}_summaries.md"
            attachments.append((markdown_bytes, filename))
            manifest.append({
                "course_id": cid,
                "title": course_title,
                "teacher": teacher,
                "filename": filename,
                "bytes": len(markdown_bytes),
                "lecture_count": len(lectures),
            })
            print(f"  Markdown ready ({len(markdown_bytes)} bytes): {filename}")

        if not attachments:
            print("No courses with summaries found – nothing to export.")
            sys.exit(0)

        if output_dir:
            for md_bytes, filename in attachments:
                out_path = os.path.join(output_dir, filename)
                with open(out_path, "wb") as f:
                    f.write(md_bytes)
                print(f"[OK] Saved: {out_path}")
            manifest_path = os.path.join(output_dir, "manifest.json")
            with open(manifest_path, "w", encoding="utf-8") as f:
                json.dump(manifest, f, ensure_ascii=False, indent=2)
            return

        subject = "[iCourse 课程摘要导出] " + ", ".join(titles)
        total_bytes = sum(len(b) for b, _ in attachments)
        print(f"Sending email with {len(attachments)} MD(s) ({total_bytes} bytes)...")
        _send_md_email(subject, attachments)
        print(f"[OK] Sent: {subject}")

    else:
        # HTML mode: write files when --output-dir is set, else send email
        sent = 0
        for cid in course_ids:
            result = _query_course(db, cid, sub_ids=sub_ids)
            if result is None:
                continue
            course_title, teacher, lectures = result

            if output_dir:
                html = _build_html(course_title, teacher, lectures, pdf=False)
                filename = f"{_safe_filename(course_title)}_summaries.html"
                out_path = os.path.join(output_dir, filename)
                with open(out_path, "w", encoding="utf-8") as f:
                    f.write(html)
                print(f"[OK] Saved: {out_path}")
                sent += 1
                continue

            cid_images: dict[str, bytes] = {}
            html = _build_html(course_title, teacher, lectures,
                               cid_images=cid_images)
            plain = _build_plain(course_title, teacher, lectures)
            subject = f"[iCourse 课程摘要导出] {course_title}"

            print(f"Sending HTML email for {course_title}...")
            if cid_images:
                print(f"  Embedded {len(cid_images)} LaTeX image(s) as CID")
            _send_html_email(subject, html, plain, cid_images=cid_images)
            print(f"[OK] Sent: {subject}")
            sent += 1

        if sent == 0:
            print("No courses with summaries found – nothing to export.")
            sys.exit(0)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""Helpers for isolated one-off PDF export workflow.

Subcommands:
    encrypt-db <in_db> <out_enc>
    decrypt-db <in_enc> <out_db>
    status     <db_path> <course_ids>
    seal       <input_dir> <out_bin>       (reads PUBKEY_B64 env var)
    unseal     <in_bin> <privkey_pem> <output_dir>
"""

from __future__ import annotations

import base64
import gzip
import io
import os
import sqlite3
import sys
import tarfile
from pathlib import Path

from Crypto.Cipher import AES, PKCS1_OAEP
from Crypto.Hash import SHA256
from Crypto.PublicKey import RSA

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data import crypto_box
from src.pipeline import board_store


def _db_password() -> str:
    stuid = os.environ.get("STUID") or os.environ.get("StuId", "")
    uispsw = os.environ.get("UISPSW") or os.environ.get("UISPsw", "")
    if not stuid or not uispsw:
        raise SystemExit("error: STUID and UISPSW env vars required")
    return crypto_box.derive_new_password(stuid, uispsw)


def encrypt_db(in_db: str, out_enc: str) -> None:
    # Flush any WAL journal pages into the main SQLite file before archiving.
    conn = sqlite3.connect(in_db)
    try:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    finally:
        conn.close()
    raw = Path(in_db).read_bytes()
    gz = gzip.compress(raw, compresslevel=6)
    enc = crypto_box.encrypt(gz, _db_password())
    out_path = Path(out_enc)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(enc)
    print(f"[OneOff] Encrypted DB ({len(raw)} -> {len(enc)} bytes): {out_enc}")


def decrypt_db(in_enc: str, out_db: str) -> None:
    enc = Path(in_enc).read_bytes()
    gz = crypto_box.decrypt(enc, _db_password())
    if not crypto_box.is_gzip(gz):
        raise ValueError("decrypted payload is not a valid gzip stream")
    raw = gzip.decompress(gz)
    if not crypto_box.is_sqlite(raw):
        raise ValueError("decompressed payload is not a valid SQLite database")
    out_path = Path(out_db)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(raw)
    print(f"[OneOff] Decrypted DB ({len(enc)} -> {len(raw)} bytes): {out_db}")


def print_status(db_path: str, course_ids_csv: str) -> None:
    if not os.path.isfile(db_path):
        print(f"[OneOff] DB not found: {db_path}")
        return
    cids = [c.strip() for c in course_ids_csv.split(",") if c.strip()]
    conn = sqlite3.connect(db_path)
    conn.row_factory = sqlite3.Row
    try:
        for cid in cids:
            course = conn.execute(
                "SELECT title, teacher FROM courses WHERE course_id = ?", (cid,)
            ).fetchone()
            title = course["title"] if course else cid
            teacher = course["teacher"] if course else ""
            rows = conn.execute(
                """SELECT sub_id, sub_title, date, summary_model,
                          LENGTH(COALESCE(transcript, '')) AS tr_len,
                          LENGTH(COALESCE(summary, '')) AS sum_len,
                          last_error
                   FROM lectures
                   WHERE course_id = ?
                   ORDER BY date ASC, CAST(sub_id AS INTEGER) ASC""",
                (cid,),
            ).fetchall()
            done = sum(1 for r in rows if (r["sum_len"] or 0) > 0)
            print(
                f"[OneOffStatus] {cid} {title} ({teacher}): "
                f"{done}/{len(rows)} summarized"
            )
            for r in rows:
                state = "OK" if (r["sum_len"] or 0) > 0 else "PENDING"
                extra = f" err={r['last_error']}" if r["last_error"] else ""
                print(
                    f"  - [{state}] {r['sub_id']} {r['sub_title']} ({r['date']}) "
                    f"tr={r['tr_len']} sum={r['sum_len']} model={r['summary_model'] or '-'}{extra}"
                )
    finally:
        conn.close()


def seal_directory(input_dir: str, out_bin: str, pubkey_pem: bytes) -> int:
    src = Path(input_dir)
    if not src.is_dir():
        raise ValueError(f"input directory does not exist: {input_dir}")
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for entry in sorted(src.iterdir()):
            if entry.is_file():
                tar.add(entry, arcname=entry.name)
    sealed = board_store.seal_for_review(buf.getvalue(), pubkey_pem)
    out_path = Path(out_bin)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(sealed)
    print(f"[OneOff] Sealed {input_dir} -> {out_bin} ({len(sealed)} bytes)")
    return len(sealed)


def unseal_to_directory(in_bin: str, privkey_pem: bytes, output_dir: str) -> list[str]:
    blob = Path(in_bin).read_bytes()
    if len(blob) < 6 or blob[:4] != b"BRD1":
        raise ValueError("not a sealed BRD1 bundle")
    wrapped_len = int.from_bytes(blob[4:6], "big")
    pos = 6
    wrapped = blob[pos:pos + wrapped_len]
    pos += wrapped_len
    nonce = blob[pos:pos + 12]
    pos += 12
    tag = blob[pos:pos + 16]
    pos += 16
    ciphertext = blob[pos:]

    session = PKCS1_OAEP.new(RSA.import_key(privkey_pem), hashAlgo=SHA256).decrypt(wrapped)
    plaintext = AES.new(session, AES.MODE_GCM, nonce=nonce).decrypt_and_verify(ciphertext, tag)

    dst = Path(output_dir).resolve()
    dst.mkdir(parents=True, exist_ok=True)
    extracted: list[str] = []
    with tarfile.open(fileobj=io.BytesIO(plaintext), mode="r:gz") as tar:
        for member in tar.getmembers():
            if not member.isfile():
                continue
            target = (dst / Path(member.name).name).resolve()
            if target.parent != dst:
                raise ValueError(f"unsafe archive member: {member.name}")
            src_f = tar.extractfile(member)
            if src_f is None:
                continue
            target.write_bytes(src_f.read())
            extracted.append(str(target))
    return extracted


def main() -> None:
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    cmd = sys.argv[1]
    if cmd == "encrypt-db" and len(sys.argv) == 4:
        encrypt_db(sys.argv[2], sys.argv[3])
    elif cmd == "decrypt-db" and len(sys.argv) == 4:
        decrypt_db(sys.argv[2], sys.argv[3])
    elif cmd == "status" and len(sys.argv) == 4:
        print_status(sys.argv[2], sys.argv[3])
    elif cmd == "seal" and len(sys.argv) == 4:
        pubkey_b64 = os.environ.get("PUBKEY_B64", "").strip()
        if not pubkey_b64:
            raise SystemExit("error: PUBKEY_B64 env var required")
        pubkey_pem = base64.b64decode(pubkey_b64)
        seal_directory(sys.argv[2], sys.argv[3], pubkey_pem)
    elif cmd == "unseal" and len(sys.argv) == 5:
        privkey_pem = Path(sys.argv[3]).read_bytes()
        files = unseal_to_directory(sys.argv[2], privkey_pem, sys.argv[4])
        for path in files:
            print(f"[OK] Extracted: {path}")
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main()

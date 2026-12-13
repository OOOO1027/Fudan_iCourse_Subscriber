#!/usr/bin/env python3
"""Bidirectional DB shard CLI used by GitHub Actions workflows.

Usage:
    python scripts/db_shard.py shard      <db_path>    <output_dir>
    python scripts/db_shard.py reassemble <input_dir>  <db_path>

    python scripts/db_shard.py rekey      <input_dir> <new_output_dir>

Uses ICOURSE_DATA_KEY when configured, else STUID + UISPSW. All commands
operate on the layout produced by `src.sharder`:
    <dir>/icourse-index.enc
    <dir>/shards/shard-NNNN.db.gz.enc
"""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import tempfile
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.data.crypto_box import derive_new_password, decrypt, encrypt
from src.data.sharder import (
    INDEX_FILENAME,
    SHARDS_DIR,
    load_index,
    reassemble_database,
    shard_database,
)


def _independent_key(value):
    if len(value) < 32:
        raise ValueError("Independent data key must contain at least 32 characters")
    return hashlib.sha256(("ICSdata:" + value).encode()).hexdigest()


def _password() -> str:
    if os.getenv("ICOURSE_DATA_KEY"):
        return _independent_key(os.environ["ICOURSE_DATA_KEY"])
    stuid = os.environ.get("STUID") or os.environ.get("StuId", "")
    uispsw = os.environ.get("UISPSW") or os.environ.get("UISPsw", "")
    if not stuid or not uispsw:
        print("error: STUID and UISPSW env vars required", file=sys.stderr)
        sys.exit(2)
    return derive_new_password(stuid, uispsw)


def _cmd_shard(db_path: str, output_dir: str):
    if not os.path.isfile(db_path):
        print(f"error: not a file: {db_path}", file=sys.stderr)
        sys.exit(1)
    os.makedirs(output_dir, exist_ok=True)
    index = shard_database(db_path, output_dir, _password())
    n = len(index["shards"])
    print(f"sharded → {n} shard(s) under {output_dir}/")


def _cmd_reassemble(input_dir: str, db_path: str):
    index_path = os.path.join(input_dir, INDEX_FILENAME)
    if not os.path.isfile(index_path):
        print(f"error: index not found at {index_path}", file=sys.stderr)
        sys.exit(1)
    pw = _password()
    index = load_index(index_path, pw)
    shards_dir = os.path.join(input_dir, SHARDS_DIR)
    reassemble_database(index, shards_dir, db_path, pw)
    n = len(index["shards"])
    print(f"reassembled {n} shard(s) → {db_path}")


def rekey(input_dir, output_dir):
    """Offline opt-in migration. Never edit, delete or publish the input."""
    original, output = Path(input_dir), Path(output_dir)
    if output.exists() or original.resolve() in output.resolve().parents:
        raise ValueError("Choose a fresh output directory separate from the original")
    previous = _password()
    new = _independent_key(os.environ["NEW_ICOURSE_DATA_KEY"])
    if previous == new:
        raise ValueError("The new data key must differ")
    index = load_index(str(original / INDEX_FILENAME), previous)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "output"
        (stage / SHARDS_DIR).mkdir(parents=True)
        # Validate the entire old inventory before rotating a single shard.
        reassemble_database(index, original / SHARDS_DIR, Path(temp) / "before.db", previous)
        for entry in index["shards"]:
            relative = Path(SHARDS_DIR) / entry["name"]
            payload = decrypt((original / relative).read_bytes(), previous)
            ciphertext = encrypt(payload, new, deterministic=True)
            if decrypt(ciphertext, new) != payload:
                raise ValueError("Key rotation failed round trip")
            (stage / relative).write_bytes(ciphertext)
            entry.update(size=len(ciphertext), sha256=hashlib.sha256(ciphertext).hexdigest())
        (stage / INDEX_FILENAME).write_bytes(encrypt(json.dumps(index).encode(), new))
        verified = load_index(str(stage / INDEX_FILENAME), new)
        reassemble_database(verified, stage / SHARDS_DIR, Path(temp) / "after.db", new)
        stage.rename(output)


def main():
    if len(sys.argv) != 4:
        print(__doc__, file=sys.stderr)
        sys.exit(2)
    cmd, a, b = sys.argv[1], sys.argv[2], sys.argv[3]
    if cmd == "shard":
        _cmd_shard(a, b)
    elif cmd == "rekey":
        rekey(a, b)
    elif cmd == "reassemble":
        _cmd_reassemble(a, b)
    else:
        print(__doc__, file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()

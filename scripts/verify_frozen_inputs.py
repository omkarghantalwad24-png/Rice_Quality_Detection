#!/usr/bin/env python3
"""Verify that all frozen Phase 2-5 input artifacts are byte-for-byte unchanged.

Phase 6.7 governance requires that historical artifacts (split manifests, feature
tables, group assignments, metrics and frozen model pipelines) are never modified
by integration work. This script re-hashes each entry recorded in
``artifacts/phase4_2/preserved_inputs_sha256.json`` and reports MATCH / MISMATCH /
MISSING for every path.

Exit codes:
    0  every recorded input matched its recorded SHA-256
    1  at least one input was missing or modified, or the record itself is absent
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
MANIFEST_PATH = REPO_ROOT / "artifacts" / "phase4_2" / "preserved_inputs_sha256.json"


def sha256_file(path: Path) -> str:
    """Return the hexadecimal SHA-256 digest of a file."""
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _expected_digest(entry: Any) -> str:
    """Accept either a bare digest string or a {'sha256': ...} record."""
    if isinstance(entry, dict):
        return str(entry.get("sha256", ""))
    return str(entry)


def verify(manifest_path: Path = MANIFEST_PATH) -> Tuple[bool, List[Tuple[str, str, str, str]]]:
    """Re-hash every recorded artifact.

    Returns:
        (all_ok, rows) where each row is (relative_path, status, expected, actual).
    """
    if not manifest_path.is_file():
        return False, [("<record>", "RECORD_MISSING", "", str(manifest_path))]

    record: Dict[str, Any] = json.loads(manifest_path.read_text(encoding="utf-8"))
    rows: List[Tuple[str, str, str, str]] = []

    for rel_path, entry in record.items():
        expected = _expected_digest(entry)
        target = REPO_ROOT / rel_path
        if not target.is_file():
            rows.append((rel_path, "MISSING", expected, ""))
            continue
        actual = sha256_file(target)
        rows.append((rel_path, "MATCH" if actual == expected else "MISMATCH", expected, actual))

    all_ok = all(status == "MATCH" for _, status, _, _ in rows) and bool(rows)
    return all_ok, rows


def main() -> int:
    print("=" * 78)
    print(" DhanyaDrishti AI - Frozen Input Artifact Verification (Phase 6.7.2)")
    print("=" * 78)
    print(f"Record: {MANIFEST_PATH.relative_to(REPO_ROOT)}")

    all_ok, rows = verify()

    for rel_path, status, expected, actual in rows:
        if status != "MATCH":
            print(f"  [{status}] {rel_path}")
            print(f"            expected: {expected}")
            print(f"            actual  : {actual}")

    counts: Dict[str, int] = {}
    for _, status, _, _ in rows:
        counts[status] = counts.get(status, 0) + 1

    print("-" * 78)
    print(f"Checked: {len(rows)} files")
    print(f"MATCH: {counts.get('MATCH', 0)} | MISMATCH: {counts.get('MISMATCH', 0)} | "
          f"MISSING: {counts.get('MISSING', 0)} | RECORD_MISSING: {counts.get('RECORD_MISSING', 0)}")
    print("=" * 78)

    if all_ok:
        print("RESULT: PASS - frozen inputs unchanged")
        return 0

    print("RESULT: FAIL - frozen inputs were modified, missing, or unrecorded")
    return 1


if __name__ == "__main__":
    sys.exit(main())

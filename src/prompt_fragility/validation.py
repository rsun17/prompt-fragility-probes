"""Portable file identity and structural checks; no personal review records."""
from __future__ import annotations
import hashlib
import hmac
import json
from pathlib import Path
import re


def load_verified_manifest(manifest, expected_sha256):
    """Verify a trusted external SHA256, then validate the same immutable bytes.

    The expected digest comes from the locally reviewed upload manifest. A hash
    establishes file identity, not independent human review or semantic validity.
    No reviewer's identity, checker hash, or attestation is read or recorded.
    """
    if not isinstance(expected_sha256, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", expected_sha256):
        raise ValueError("Real inference requires --manifest-sha256 from the locally verified upload manifest")
    content = Path(manifest).read_bytes()
    actual = hashlib.sha256(content).hexdigest()
    if not hmac.compare_digest(actual, expected_sha256.lower()):
        raise ValueError("Manifest SHA256 mismatch; refuse changed or unapproved data")
    rows = []
    for number, line in enumerate(content.decode("utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ValueError(f"Invalid manifest JSON at line {number}") from exc
    if not rows:
        raise ValueError("Verified manifest must not be empty")
    from .generate import validate_manifest
    validate_manifest(rows)
    return rows, {"schema_version": 1, "manifest_sha256": actual, "records": len(rows),
                  "structural_validation": "passed",
                  "scope": "File identity and production structural checks only; not a human-review attestation."}

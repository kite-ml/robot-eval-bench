"""Episode seeds for each version and task.

Every model gets the same seeds, so results compare episode by episode: episode i uses seed_base + i,
as in Kite's /v1/evaluations. Practice seeds are public. Test seeds come from a secret that only the
operator and the auditor hold, one secret per version. The commitment for each task is published when
the version freezes; when the version retires the secret is published too, and anyone can check that
the seeds used were the ones committed to.
"""

from __future__ import annotations

import hashlib
import hmac

SPLITS = ("practice", "test")


def _digest(version: str, task: str, split: str, secret: bytes | None) -> bytes:
    msg = f"{version}|{task}|{split}".encode()
    if split == "practice":
        return hashlib.sha256(msg).digest()
    if split == "test":
        if not secret:
            raise ValueError("test seeds need the version's secret")
        return hmac.new(secret, msg, hashlib.sha256).digest()
    raise ValueError(f"split must be one of {SPLITS}")


def seed_base(version: str, task: str, split: str, secret: bytes | None = None) -> int:
    return int.from_bytes(_digest(version, task, split, secret)[:4], "big")


def commitment(version: str, task: str, secret: bytes) -> str:
    """Published at freeze. It hides the full 256-bit digest, so the 32-bit seed can't be brute-forced from it."""
    return hashlib.sha256(_digest(version, task, "test", secret)).hexdigest()

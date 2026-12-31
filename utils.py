"""Shared helpers and exceptions."""
from __future__ import annotations

import hashlib
import logging
import re
import unicodedata
from datetime import datetime, timezone

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")


class AssistantError(Exception):
    """An error whose message is safe to show to a user."""


class DriveError(AssistantError):
    pass


class IndexMissingError(AssistantError):
    pass


class IndexCorruptError(AssistantError):
    pass


class LLMError(AssistantError):
    pass


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


_QUOTES = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
                         "\u2013": "-", "\u2014": "-", "\u00ad": ""})


def normalise(text: str) -> str:
    """Canonical form used to compare quotes with source text."""
    text = unicodedata.normalize("NFKC", text).translate(_QUOTES).lower()
    return re.sub(r"\s+", " ", text).strip()

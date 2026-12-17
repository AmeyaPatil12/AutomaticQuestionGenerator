"""
Small, dependency-free helper functions shared by all modules.
"""

from __future__ import annotations

import hashlib
import logging
import re
import unicodedata
from typing import Iterable, Set


def get_logger(name: str) -> logging.Logger:
    """Return a logger that prints readable messages to the terminal."""
    logger = logging.getLogger(name)
    if not logger.handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter("%(asctime)s | %(levelname)s | %(name)s | %(message)s", "%H:%M:%S"))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger


# --------------------------------------------------------------------------- #
# String helpers
# --------------------------------------------------------------------------- #
def normalize_ws(text: str) -> str:
    """Collapse all runs of whitespace into single spaces."""
    return re.sub(r"\s+", " ", text or "").strip()


def strip_end_punct(text: str) -> str:
    """Remove trailing sentence punctuation and spaces."""
    return re.sub(r"[\s.!?;:,]+$", "", text or "").strip()


def capitalize_first(text: str) -> str:
    """Upper-case the first alphabetical character (keeps the rest unchanged)."""
    for i, ch in enumerate(text):
        if ch.isalpha():
            return text[:i] + ch.upper() + text[i + 1:]
    return text


def lower_first_word(text: str) -> str:
    """Lower-case the first letter unless the first word looks like an acronym."""
    if not text:
        return text
    first = text.split(" ", 1)[0]
    if len(first) > 1 and first.isupper():
        return text
    return text[0].lower() + text[1:]


def normalize_for_match(text: str) -> str:
    """Lower-case, strip punctuation and collapse spaces: used for comparisons."""
    text = unicodedata.normalize("NFKC", text or "").lower()
    text = re.sub(r"[^a-z0-9\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def text_hash(text: str) -> str:
    """Stable short hash of a text (used to cache NLP analysis)."""
    return hashlib.md5((text or "").encode("utf-8", "ignore")).hexdigest()


def jaccard(a: Iterable, b: Iterable) -> float:
    sa: Set = set(a)
    sb: Set = set(b)
    if not sa or not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def containment(small: Iterable, big: Iterable) -> float:
    """Share of `small` that is contained in `big` (0-1)."""
    ss: Set = set(small)
    if not ss:
        return 1.0
    return len(ss & set(big)) / len(ss)


def pluralize(word: str) -> str:
    """Very small English pluraliser (good enough for nouns like 'risk')."""
    w = word.strip()
    if not w:
        return w
    lw = w.lower()
    if lw.endswith("s"):
        return w
    if lw.endswith("y") and len(lw) > 1 and lw[-2] not in "aeiou":
        return w[:-1] + "ies"
    if lw.endswith(("x", "z", "ch", "sh")):
        return w + "es"
    return w + "s"


def safe_filename(name: str, default: str = "questions") -> str:
    """Turn any string into a safe file name stem."""
    stem = re.sub(r"[^A-Za-z0-9_-]+", "_", name or "").strip("_")
    return stem[:60] or default


_PDF_REPLACEMENTS = {
    "\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
    "\u2013": "-", "\u2014": "-", "\u2026": "...", "\u00a0": " ",
    "\u2022": "-", "\u2192": "->", "\u2264": "<=", "\u2265": ">=",
}


def pdf_safe(text: str) -> str:
    """Replace characters that the built-in PDF fonts cannot draw."""
    for bad, good in _PDF_REPLACEMENTS.items():
        text = text.replace(bad, good)
    return text.encode("latin-1", "replace").decode("latin-1")


# --------------------------------------------------------------------------- #
# Quick statistics (regex only, so they are instant while the user types)
# --------------------------------------------------------------------------- #
def quick_text_stats(text: str) -> dict:
    text = text or ""
    words = re.findall(r"\b[\w'-]+\b", text)
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s.strip()]
    return {
        "characters": len(text),
        "words": len(words),
        "sentences": len(sentences),
        "reading_minutes": max(1, round(len(words) / 200)) if words else 0,
    }

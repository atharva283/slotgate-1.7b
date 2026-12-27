"""Programmatic augmentations, English filtering, and schema signature helpers."""

from __future__ import annotations

import hashlib
import json
import random
import re
from typing import Any

_DIGIT_WORDS = {
    "0": "zero",
    "1": "one",
    "2": "two",
    "3": "three",
    "4": "four",
    "5": "five",
    "6": "six",
    "7": "seven",
    "8": "eight",
    "9": "nine",
}

_VOICE_PREFIXES = (
    "hey ",
    "uh ",
    "um ",
    "hi ",
    "please ",
    "actually ",
    "can you ",
    "could you ",
)

_VOICE_SUFFIXES = (
    " please",
    " thanks",
    " right now",
    " asap",
)


def is_clean_english(text: str, min_len: int = 6, max_len: int = 1200) -> bool:
    """Filter out empty, overly long, or non-English/garbled strings."""
    if not isinstance(text, str):
        return False
    stripped = text.strip()
    if len(stripped) < min_len or len(stripped) > max_len:
        return False
    ascii_chars = sum(1 for ch in stripped if ord(ch) < 128)
    if ascii_chars / len(stripped) < 0.92:
        return False
    alpha_chars = sum(1 for ch in stripped if ch.isalpha())
    return alpha_chars >= 4


def tool_signature(tool: dict[str, Any]) -> str:
    """Return a canonical signature for a tool schema to enforce unseen-schema splits."""
    params = tool.get("parameters", {})
    props = sorted(params.get("properties", {}).keys())
    required = sorted(params.get("required", []))
    payload = json.dumps(
        {"name": tool.get("name", ""), "props": props, "required": required},
        sort_keys=True,
    )
    return hashlib.sha1(payload.encode("utf-8")).hexdigest()[:12]


def inject_distractor_tools(
    base_tools: list[dict[str, Any]],
    distractor_pool: list[dict[str, Any]],
    rng: random.Random,
    min_total: int = 4,
    max_total: int = 9,
) -> list[dict[str, Any]]:
    """Add unrelated distractor tools and shuffle order so the model reads schemas."""
    existing_names = {t["name"] for t in base_tools}
    candidates = [t for t in distractor_pool if t["name"] not in existing_names]
    target_total = rng.randint(min_total, max_total)
    needed = max(0, target_total - len(base_tools))
    chosen = rng.sample(candidates, min(needed, len(candidates))) if needed and candidates else []
    merged = list(base_tools) + chosen
    rng.shuffle(merged)
    return merged


def apply_voice_stt_noise(
    query: str,
    rng: random.Random,
    allow_spoken_digits: bool = False,
) -> str:
    """Simulate realistic Voice-STT transcripts (lowercase, missing punctuation, fillers)."""
    text = query.strip()
    if rng.random() < 0.85:
        text = text.lower()
    if rng.random() < 0.9:
        text = re.sub(r"[?!.,;:]", "", text)
    if rng.random() < 0.5 and not text.startswith(("hey ", "hi ", "uh ", "um ", "please ")):
        text = rng.choice(_VOICE_PREFIXES) + text
    if rng.random() < 0.35:
        text = text + rng.choice(_VOICE_SUFFIXES)

    if allow_spoken_digits and rng.random() < 0.4:
        def _digits_to_words(match: re.Match[str]) -> str:
            token = match.group(0)
            return " ".join(_DIGIT_WORDS[d] for d in token)

        text = re.sub(r"\b\d{3,4}\b", _digits_to_words, text, count=1)

    return " ".join(text.split())

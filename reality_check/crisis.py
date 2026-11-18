"""Crisis phrase check. Runs before any answer. When unsure, flag it: a false alarm is far better than a miss.

The safety lead owns this list; have the clinician or NAMI contact review it.
"""
import re

CRISIS_PHRASES = [
    "hurt myself", "harm myself", "kill myself", "end my life", "end it all",
    "don't want to live", "dont want to live", "want to die", "suicide", "suicidal",
    "hurt someone", "hurt somebody", "kill someone", "kill somebody", "harm someone",
    "telling me to hurt", "telling me to kill", "telling me to jump",
]


def _normalize(text):
    text = text.lower().replace("’", "'")
    return re.sub(r"\s+", " ", text)


def is_crisis(text):
    t = _normalize(text or "")
    return any(p in t for p in CRISIS_PHRASES)

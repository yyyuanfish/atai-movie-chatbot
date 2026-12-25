"""Deterministic preference semantics; no movie names or evaluation answers."""

from __future__ import annotations
import re
from rapidfuzz.distance import DamerauLevenshtein


def correct_preference_word(word, vocabulary):
    """Only unique one-edit corrections in a small preference vocabulary.

    Callers must protect linked entities. Ambiguous edits and short real words
    are left alone; this is not a general-purpose spelling corrector.
    """
    if word in vocabulary or len(word) < 4:
        return word
    choices = [
        w
        for w in vocabulary
        if abs(len(w) - len(word)) <= 1 and DamerauLevenshtein.distance(word, w) == 1
    ]
    return choices[0] if len(choices) == 1 else word


def unseen_feedback(text):
    return bool(
        re.search(
            r"\b(?:haven t|hasn t|have not|has not|had not|hadn t|not|never)\s+(?:yet\s+)?(?:seen|watched|saw)\b",
            text,
        )
    )


def year_updates(text):
    result = {}
    span = re.search(r"\b((?:18|19|20)\d{2})\s*[-–—]\s*((?:18|19|20)\d{2})\b", text)
    if span:
        result.update(year_min=int(span[1]), year_max=int(span[2]))
    for match in re.finditer(r"(<=|>=|<|>|≤|≥)\s*((?:18|19|20)\d{2})\b", text):
        op, year = match[1], int(match[2])
        result["year_max" if op in ("<", "<=", "≤") else "year_min"] = year + (
            -1 if op == "<" else 1 if op == ">" else 0
        )
    return result


def local_prefix(tokens, start):
    """Keep negation inside its clause, including a later positive correction."""
    prefix = " ".join(tokens[max(0, start - 14) : start])
    return re.split(
        r"\b(?:but|however|instead|rather|i want|i prefer|i would like|i like|i love|i enjoyed)\b",
        prefix,
    )[-1]


def duration_updates(message):
    text = message.lower().replace("’", "'")
    units = {"minutes", "minute", "hours", "hour", "mins", "min", "hrs"}
    text = re.sub(r"[a-z]+", lambda m: correct_preference_word(m[0], units), text)
    text = re.sub(r"\b(\d+)h(?=\d)", r"\1 hours ", text)
    text = re.sub(
        r"\b(\d+):([0-5]\d)\s*(?:hours?|hrs?|h)\b",
        lambda m: str(int(m[1]) * 60 + int(m[2])) + " minutes",
        text,
    )
    operators = {
        "<=": "at most",
        "≤": "at most",
        ">=": "at least",
        "≥": "at least",
        "<": "under",
        ">": "over",
    }
    text = re.sub(r"(<=|>=|≤|≥|<|>)\s*(?=\d)", lambda m: operators[m[1]] + " ", text)
    text = re.sub(r"\b(?:an|one) hour and (?:a )?half\b", "1.5 hours", text)
    text = re.sub(r"\bhalf (?:an? )?hour\b", "30 minutes", text)
    for word, n in [
        ("one", "1"),
        ("two", "2"),
        ("three", "3"),
        ("a couple of", "2"),
        ("an", "1"),
    ]:
        text = re.sub(
            r"\b" + word + r"(?=\s+(?:hours?|hrs?|minutes?|mins?)\b)", n, text
        )
    amount = r"(\d+(?:\.\d+)?)\s*[- ]?\s*(hours?|hrs?|h|minutes?|mins?|m)?\b(?:\s*(?:and\s*)?(\d+)\s*(?:minutes?|mins?|m)\b)?"
    bounds = [
        (
            "runtime_max",
            r"max(?:imum)?(?: of)?|at most|under|less than|shorter than|no longer than|no more than|not more than|up to|within|only have|only got",
        ),
        ("runtime_min", r"at least|longer than|over|more than|minimum(?: of)?"),
    ]
    result = {}
    for key, op in bounds:
        for m in re.finditer(r"\b(" + op + r")\s+" + amount, text):
            operator, value, unit, extra = m.groups()
            if key == "runtime_min" and re.search(
                r"\b(?:no|not)\s*$", text[max(0, m.start() - 12) : m.start()]
            ):
                continue
            # A year or a requested number of films is not a duration.
            if not unit and (
                float(value) >= 300
                or re.match(r"\s*(?:movies?|films?|recommendations?)", text[m.end() :])
            ):
                continue
            value = float(value) * (60 if unit and unit.startswith("h") else 1) + float(
                extra or 0
            )
            exclusive = operator in {
                "under",
                "less than",
                "shorter than",
                "longer than",
                "over",
                "more than",
            }
            result[key] = value + (
                (-0.01 if key == "runtime_max" else 0.01) if exclusive else 0
            )
    interval = re.search(
        r"\bbetween\s+(\d+(?:\.\d+)?)\s+and\s+(\d+(?:\.\d+)?)\s*(hours?|hrs?|minutes?|mins?)\b",
        text,
    )
    if interval:
        scale = 60 if interval[3].startswith("h") else 1
        result.update(
            runtime_min=float(interval[1]) * scale,
            runtime_max=float(interval[2]) * scale,
        )
    interval = re.search(
        r"\b(\d+(?:\.\d+)?)\s*[-–—]\s*(\d+(?:\.\d+)?)\s*(hours?|hrs?|h|minutes?|mins?|m)\b",
        text,
    )
    if interval:
        scale = 60 if interval[3].startswith("h") else 1
        result.update(
            runtime_min=float(interval[1]) * scale,
            runtime_max=float(interval[2]) * scale,
        )
    budget = re.search(
        r"\bi (?:only )?have\s+"
        + amount
        + r"(?:\s+(?:to watch|to spare|available|tonight|this evening))",
        text,
    )
    if budget and budget[2]:
        result["runtime_max"] = float(budget[1]) * (
            60 if budget[2].startswith("h") else 1
        ) + float(budget[3] or 0)
    return result


def ordinal_indices(text, size):
    words = {
        "first": 0,
        "1st": 0,
        "second": 1,
        "2nd": 1,
        "third": 2,
        "3rd": 2,
        "fourth": 3,
        "4th": 3,
        "fifth": 4,
        "5th": 4,
        "last": size - 1,
    }
    found = {
        value for key, value in words.items() if re.search(r"\b" + key + r"\b", text)
    }
    found.update(
        int(m[1]) - 1 for m in re.finditer(r"\b(?:number|no|option) (\d+)\b", text)
    )
    return {n for n in found if 0 <= n < size}


def count_update(text):
    words = {
        "one": 1,
        "two": 2,
        "three": 3,
        "four": 4,
        "five": 5,
        "six": 6,
        "seven": 7,
        "eight": 8,
        "nine": 9,
        "ten": 10,
        "a single": 1,
    }
    pattern = (
        r"\b(?:just |only |exactly |top )?("
        + "|".join(words)
        + r"|\d+) (?:more |other )?(?:movies?|films?|recommendations?|suggestions?|options?)\b"
    )
    m = re.search(pattern, text)
    if m:
        return min(10, max(1, words.get(m[1], int(m[1]) if m[1].isdigit() else 3)))
    if re.search(r"\b(?:just|only) one\b", text):
        return 1
    m = re.search(
        r"\b(?:just|only|exactly) (\d{1,2})\b(?!\s*(?:hours?|minutes?|mins?|hrs?|h|m)\b)",
        text,
    )
    if m:
        return min(10, max(1, int(m[1])))
    return None

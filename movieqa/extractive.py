"""Conservative extraction of explicit retention periods from retrieved text.

This covers a bounded grammatical form, not named documents or answer tables.
Unmatched subjects, ambiguous periods and exceptions remain with the RAG model.
"""

import re
from .rag_retrieval import words

RETENTION_QUESTION = re.compile(
    r"\b(?:how long|how many years|retention period)\b", re.I
)
RETENTION_ACTION = re.compile(
    r"\b(?:keep|kept|retain|retained|store|stored|preserve|preserved|retention)\b", re.I
)
PERIOD = re.compile(
    r"\bfor a period ending (?P<period>\d+\s+(?:years?|months?|days?)\s+after\s+[^,;:.]{12,220}),\s*keep\b",
    re.I,
)
QUESTION_FUNCTION = {
    "long",
    "many",
    "year",
    "month",
    "day",
    "keep",
    "kept",
    "retain",
    "retained",
    "store",
    "stored",
    "preserve",
    "preserved",
    "retention",
    "period",
    "available",
    "after",
    "enters",
    "enter",
    "service",
}


def retention_answer(question, evidence):
    if not RETENTION_QUESTION.search(question) or not RETENTION_ACTION.search(question):
        return None
    if "\nCurrent follow-up:" in question:
        return None
    terms = set(words(question)) - QUESTION_FUNCTION
    if len(terms) < 3:
        return None
    choices = []
    for c in evidence:
        text = c["text"]
        if not terms <= set(words(text)):
            continue
        if re.search(r"\b(?:unless|except|provided that|whichever)\b", text, re.I):
            continue
        matches = list(PERIOD.finditer(text))
        if len(matches) != 1:
            continue
        answer = "For " + matches[0]["period"].strip() + "."
        choices.append((answer, c))
    if not choices or len({answer.casefold() for answer, _ in choices}) != 1:
        return None
    answer, c = choices[0]
    return {
        "answerable": True,
        "answer": answer,
        "evidence": [{"id": c["id"], "quote": c["text"]}],
        "method": "verified_retention_period_extraction",
    }

import json
from io import StringIO

import pytest

from movieqa import rag


def evidence():
    return {
        "id": "source:one",
        "parent_id": "source",
        "citation": "Provided document",
        "title": "Access rule",
        "text": "Visitors must hold a valid ticket before entering.",
    }


def answer():
    c = evidence()
    return {
        "answerable": True,
        "answer": "Visitors need a valid ticket to enter.",
        "evidence": [{"id": c["id"], "quote": c["text"]}],
    }


@pytest.mark.parametrize(
    "quote",
    [
        "...Visitors must hold a valid ticket...",
        "…Visitors must hold a valid ticket…",
        "[...]Visitors must hold a valid ticket[...]",
    ],
)
def test_outer_omission_markers_return_the_original_continuous_source(quote):
    assert (
        rag.verified_quote(quote, evidence()["text"])
        == "Visitors must hold a valid ticket"
    )


@pytest.mark.parametrize(
    "quote",
    [
        "Visitors must ... ticket before entering.",
        "...Visitors need not hold a valid ticket...",
    ],
)
def test_omission_markers_cannot_join_passages_or_change_the_rule(quote):
    assert rag.verified_quote(quote, evidence()["text"]) is None

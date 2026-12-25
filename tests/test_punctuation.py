"""Presentation noise must preserve the query, not merely produce some answer."""

import pytest
from rdflib import Literal
from rdflib.namespace import RDFS

from tests.test_qa import (
    qa,
)  # Reuse the fictional graph, never real-world memorized facts.
from movieqa import FactualMovieQA
from movieqa.schema import WD, WDT, DDIS
from tests.variants import punctuation_variants

SAMPLE_SHAPES = [
    (
        "Who wrote the screenplay for 'Test Film'?",
        WDT.P58,
        "tail",
        {"Director English", "Test Writer"},
    ),
    (
        "What are the countries of origin of 'Test Film'?",
        WDT.P495,
        "tail",
        {"Test Country", "Second Country"},
    ),
    ("When did the movie 'Test Film' come out?", WDT.P577, "tail", {"2001-01-03"}),
    (
        "Which movie directed by 'Test Director' has the earliest release date?",
        WDT.P57,
        "head",
        {"Test Film"},
    ),
    (
        "Which awards did the movie 'Test Film' receive?",
        WDT.P166,
        "tail",
        {"Academy Award for Best Actor"},
    ),
    ("Who is the composer of 'Test Film'?", WDT.P86, "tail", {"Test Composer"}),
]
CASES = [
    (kind, mutated, prop, direction, expected, question)
    for question, prop, direction, expected in SAMPLE_SHAPES
    for kind, mutated in punctuation_variants(
        "Please answer this question with a factual approach: " + question
    ).items()
]


@pytest.mark.parametrize(
    "kind,question,prop,direction,expected,original",
    CASES,
    ids=[f"{i // 32 + 1}-{case[0]}" for i, case in enumerate(CASES)],
)
def test_sample_mutations(qa, kind, question, prop, direction, expected, original):
    result = qa.analyze(question)
    assert result.status == "ok", result.as_dict()
    assert set(result.answers) == expected, result.as_dict()
    assert result.relation == str(prop)
    assert result.direction == direction
    assert result.entity == str(WD.Q2 if direction == "head" else WD.Q1)
    assert result.query == qa.analyze(original).query
    assert result.text == "The factual answer is: " + " and ".join(result.answers)


PUNCTUATED_TITLES = [
    "WALL·E",
    "Face/Off",
    "M*A*S*H",
    "Mr. & Mrs. Smith",
    "Spider-Man: Homecoming",
    "Schindler's List",
    "The King's Speech",
    "Léon: The Professional",
    "8½",
    "Se7en",
    "Love + Hate",
    "Dr. Strangelove or: How I Learned to Stop Worrying and Love the Bomb",
    "A_B",
    "A (B)",
    "Rock & Roll",
    'A "Quoted" Film',
]


@pytest.mark.parametrize("title", PUNCTUATED_TITLES)
@pytest.mark.parametrize(
    "left,right", [('"', '"'), ("‘", "’"), ("「", "」"), ("`", "`")]
)
def test_legitimate_title_punctuation(qa, title, left, right):
    if left == '"' and '"' in title:
        left, right = "'", "'"  # A delimiter inside a name needs another quote style.
    qa.graph.add((WD.Q950, RDFS.label, Literal(title)))
    qa.graph.add((WD.Q950, WDT.P31, WD.Q11424))
    qa.graph.add((WD.Q950, WDT.P57, WD.Q3))
    # Remove a matching pre-existing title fixture so the name is unambiguous.
    for subject in list(qa.graph.subjects(RDFS.label, Literal(title))):
        if subject != WD.Q950:
            qa.graph.remove((subject, None, None))
    result = FactualMovieQA(qa.graph).analyze(f"Who directed {left}{title}{right}?!")
    assert result.entity == str(WD.Q950), result.as_dict()
    assert result.answers == ["Test Composer"]


@pytest.mark.parametrize(
    "kind,question",
    list(punctuation_variants("Who directed 'Totally Unknown Film 9382091'?").items()),
)
def test_unknown_title_stays_unknown(qa, kind, question):
    result = qa.analyze(question)
    assert result.status == "unknown_entity", result.as_dict()
    assert result.answers == []


@pytest.mark.parametrize(
    "value",
    [
        "a\u200bword",
        "ＡＢＣ",
        "Rock &amp; Roll",
        'a "quoted" tag',
        "line one\nline two",
        "a\\b",
        "x + y; {z}",
    ],
)
def test_raw_sparql_literals_remain_byte_for_byte(qa, value):
    qa.graph.add((WD.Q1, DDIS.tag, Literal(value)))
    query = f"SELECT ?film WHERE {{ ?film {DDIS.tag.n3()} {Literal(value).n3()} }}"
    result = qa.analyze(query)
    assert result.status == "raw_sparql"
    assert result.query == query
    assert result.text == "Test Film"


def test_sparql_like_punctuation_in_unknown_name_is_data(qa):
    result = qa.analyze("Who directed 'Missing Film } UNION { ?s ?p ?o } #'?")
    assert result.status == "unknown_entity"
    assert result.query is None


def test_cannot_guess_ambiguous_punctuation_collision(qa):
    for qid, title in [("Q951", "Love + Hate"), ("Q952", "Love / Hate")]:
        qa.graph.add((WD[qid], RDFS.label, Literal(title)))
        qa.graph.add((WD[qid], WDT.P31, WD.Q11424))
        qa.graph.add((WD[qid], WDT.P57, WD.Q2))
    result = FactualMovieQA(qa.graph).analyze("Who directed 'Love Hate'?")
    assert result.status == "ambiguous_entity"
    assert result.answers == []


@pytest.mark.parametrize(
    "title,qid", [("Love + Hate", "Q951"), ("Love / Hate", "Q952")]
)
def test_exact_punctuation_disambiguates_title(qa, title, qid):
    for node, name in [("Q951", "Love + Hate"), ("Q952", "Love / Hate")]:
        qa.graph.add((WD[node], RDFS.label, Literal(name)))
        qa.graph.add((WD[node], WDT.P31, WD.Q11424))
        qa.graph.add((WD[node], WDT.P57, WD.Q2))
    result = FactualMovieQA(qa.graph).analyze(f"Who directed ‘{title}’?")
    assert result.status == "ok", result.as_dict()
    assert result.entity == str(WD[qid])

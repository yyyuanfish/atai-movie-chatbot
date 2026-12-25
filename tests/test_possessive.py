"""Explicitly qualified director interpretation for possessive filmographies."""

import pytest
from rdflib import Graph, Literal
from rdflib.namespace import RDFS
from movieqa import FactualMovieQA
from movieqa.schema import WD, WDT


@pytest.fixture
def filmography():
    graph = Graph()
    for node, name in [
        (WD.Q1, "Example Director"),
        (WD.Q2, "Example Actor"),
        (WD.Q10, "Early Film"),
        (WD.Q11, "Tied Film"),
        (WD.Q12, "Late Film"),
    ]:
        graph.add((node, RDFS.label, Literal(name)))
    for node, year in [(WD.Q10, "2001"), (WD.Q11, "2001"), (WD.Q12, "2020")]:
        graph.add((node, WDT.P31, WD.Q11424))
        graph.add((node, WDT.P57, WD.Q1))
        graph.add((node, WDT.P161, WD.Q2))
        graph.add((node, WDT.P577, Literal(year + "-01-01")))
    return FactualMovieQA(graph, entity_backend="rules")


@pytest.mark.parametrize(
    "order", ["earliest", "first", "oldest", "latest", "newest", "most recent"]
)
@pytest.mark.parametrize(
    "template",
    [
        "Which is Example Director's {order} movie?",
        "What was Example Director’s {order} film?",
        "What Example Director's {order} movie?",
    ],
)
def test_possessive_preserves_query_ties_and_states_role(filmography, order, template):
    result = filmography.analyze(template.format(order=order))
    explicit = filmography.analyze(
        f"Which movie directed by Q1 has the {order} release date?"
    )
    assert result.status == "ok" and result.query == explicit.query
    assert result.answers == explicit.answers
    assert result.direction == "head" and result.relation == str(WDT.P57)
    assert result.text.startswith(
        "For films directed by Example Director, the factual answer is:"
    )


def test_actor_without_director_links_requires_role(filmography):
    result = filmography.analyze("Which is Example Actor's earliest movie?")
    assert result.status == "unknown_relation" and result.query is None
    assert "featuring Example Actor" in result.text


def test_homonyms_are_not_selected_by_director_facts(filmography):
    filmography.graph.add((WD.Q3, RDFS.label, Literal("Example Director")))
    qa = FactualMovieQA(filmography.graph, entity_backend="rules")
    result = qa.analyze("Which is Example Director's earliest movie?")
    assert result.status == "ambiguous_entity" and len(result.candidates) == 2
    assert result.query is None


@pytest.mark.parametrize(
    "question",
    [
        "Which is Unknown Director's earliest movie?",
        "Which is Early Film's earliest movie?",
        "Which is Example Director and Example Actor's earliest movie?",
    ],
)
def test_unknown_or_invalid_possessive_does_not_force_answer(filmography, question):
    result = filmography.analyze(question)
    assert not result.answers and result.query is None

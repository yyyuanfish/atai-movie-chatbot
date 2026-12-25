"""Generalized topic boundaries and default-backend regression coverage."""

import pytest
from rdflib import Literal
from rdflib.namespace import RDFS

from tests.test_qa import qa
from movieqa import FactualMovieQA
from movieqa.entities import EntityIndex
from movieqa.schema import WD, WDT


@pytest.mark.parametrize(
    "title", ["Children of Men", "A Tale by Moonlight: The Return", "Love and Death"]
)
@pytest.mark.parametrize(
    "template",
    [
        "{title}: who directed it?",
        "{title} — who directed it?",
        "Concerning {title}, name its director.",
        "As for {title}, who was the director?",
        "We saw {title} last night; who directed it?",
        "I viewed {title} recently; who was the director?",
    ],
)
def test_complete_topics_with_new_names(qa, title, template):
    qa.graph.add((WD.Q8800, RDFS.label, Literal(title)))
    qa.graph.add((WD.Q8800, WDT.P57, WD.Q2))
    service = FactualMovieQA(qa.graph)
    # One deletion in a non-numeric token exercises existing bounded recovery.
    typo = title[:2] + title[3:]
    result = service.analyze(template.format(title=typo))
    assert result.status == "ok" and result.entity == str(WD.Q8800), result.as_dict()
    assert result.answers == ["Director English"]


@pytest.mark.parametrize(
    "question",
    [
        "Unknown Movie: who directed it?",
        "Test Film Returns: who directed it?",
        "Regarding Test Film Returns, name its director.",
        "I watched Test Film Returns yesterday; who directed it?",
        "I forgot the title; who directed it?",
        "Test Film II: who directed it?",
        "Unknown Movie: who directed and composed it?",
    ],
)
def test_unknown_topics_never_become_a_suffix_or_pronoun(qa, question):
    result = qa.analyze(question)
    assert result.status != "ok" and not result.answers and result.query is None


@pytest.mark.parametrize(
    "question",
    [
        "Who directed It?",
        "Who directed 'It'?",
        "It: who directed it?",
        "Regarding It, name its director.",
        "I watched It yesterday; who directed it?",
    ],
)
def test_explicit_it_title_is_still_supported(qa, question):
    result = qa.analyze(question)
    assert result.status == "ok" and result.entity == str(WD.Q104)


@pytest.mark.parametrize(
    "title", ["Test Film", "Children of Men", "A Film by Night: The Return"]
)
def test_cast_boundary_preserves_internal_prepositions(qa, title):
    qa.graph.add((WD.Q8801, RDFS.label, Literal(title)))
    qa.graph.add((WD.Q8801, WDT.P161, WD.Q9))
    qa.graph.add((WD.Q8801, WDT.P31, WD.Q11424))
    if title == "Test Film":
        qa.graph.remove((WD.Q1, RDFS.label, None))
    result = FactualMovieQA(qa.graph).analyze(f"List the cast members in {title}.")
    assert result.entity == str(WD.Q8801) and result.answers == ["Test Actor"]


@pytest.mark.parametrize(
    "question",
    [
        "Who directed and composed Test Film?",
        "Who produced or edited Test Film?",
        "Test Film: who directed and composed it?",
        "Regarding Test Film, who did not direct it?",
    ],
)
def test_unsupported_conditions_are_kept_after_topic_masking(qa, question):
    result = qa.analyze(question)
    assert result.status == "unsupported" and result.query is None


def test_default_entity_index_uses_rules(qa):
    index = EntityIndex(qa.graph)
    assert index.backend == "rules" and index.extractor is None


def test_cli_default_uses_rules(qa, monkeypatch, capsys):
    from movieqa import app

    monkeypatch.setattr(app, "load_graph", lambda path: qa.graph)
    captured = {}

    def factory(graph, **kwargs):
        captured.update(kwargs)
        return FactualMovieQA(graph, **kwargs)

    monkeypatch.setattr(app, "FactualMovieQA", factory)
    assert app.main(["--question", "Who directed Test Film?"]) == 0
    assert captured["entity_backend"] == "rules"
    assert "Director English" in capsys.readouterr().out

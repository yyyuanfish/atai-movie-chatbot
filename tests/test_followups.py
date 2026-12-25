"""Regression cases for the report's disambiguation and missing-label findings."""

import pytest
from rdflib import Literal
from rdflib.namespace import RDFS, SKOS

from tests.test_qa import qa
from movieqa import FactualMovieQA
from movieqa.schema import WD, WDT


def remakes(qa, same_year=False):
    qa.graph.add((WD.Q888, RDFS.label, Literal("Test Film")))
    qa.graph.add((WD.Q888, WDT.P31, WD.Q11424))
    qa.graph.add(
        (WD.Q888, WDT.P577, Literal("2001-02-01" if same_year else "2020-02-01"))
    )
    return FactualMovieQA(qa.graph)


@pytest.mark.parametrize(
    "question",
    [
        "Who composed 'Test Film'?",
        "Who starred in Test Film?",
        "Who directed 'Test Flm'?",
    ],
)
def test_missing_edges_do_not_resolve_same_title(qa, question):
    result = remakes(qa).analyze(question)
    assert result.status == "ambiguous_entity"
    assert not result.answers and result.query is None
    assert {c["id"] for c in result.candidates} == {str(WD.Q1), str(WD.Q888)}


@pytest.mark.parametrize(
    "title",
    [
        "'Test Film' (2001)",
        "Test Film (2001)",
        "'Test Film (2001)'",
        "'Test Film (2001 film)'",
        "the 2001 film Test Film",
        "the 2001 movie 'Test Film'",
        "'Test Film' released in 2001",
    ],
)
def test_release_year_forms(qa, title):
    result = remakes(qa).analyze(f"Who starred in {title}?")
    assert result.entity == str(WD.Q1), result.as_dict()
    assert result.answers == ["Test Actor"]


def test_explicit_year_with_missing_fact_does_not_fall_back(qa):
    result = remakes(qa).analyze("Who starred in 'Test Film (2020)'?")
    assert result.status == "no_answer" and result.entity == str(WD.Q888)


def test_same_year_candidates_offer_ids(qa):
    service = remakes(qa, same_year=True)
    result = service.analyze("Who starred in 'Test Film' (2001)?")
    assert result.status == "ambiguous_entity"
    assert "Q1" in result.text and "Q888" in result.text
    assert service.analyze("Who starred in Q1?").answers == ["Test Actor"]
    assert service.analyze("Who starred in Q888?").status == "no_answer"


def test_release_year_never_falls_back_to_nonfilm_homonym(qa):
    qa.graph.add((WD.Q887, RDFS.label, Literal("Test Film")))
    qa.graph.add((WD.Q887, WDT.P31, WD.Q5))
    service = FactualMovieQA(qa.graph)
    result = service.analyze("Who starred in 'Test Film' (1997)?")
    assert result.status == "unknown_entity" and result.query is None
    result = service.analyze("Who starred in 'Test Film' (2001)?")
    assert result.entity_details["years"] == ["2001"]


def test_exact_title_containing_parenthesized_year_takes_priority(qa):
    qa.graph.add((WD.Q889, RDFS.label, Literal("Test Film (2001)")))
    qa.graph.add((WD.Q889, WDT.P57, WD.Q3))
    result = FactualMovieQA(qa.graph).analyze("Who directed 'Test Film (2001)'?")
    assert result.entity == str(WD.Q889)


@pytest.mark.parametrize(
    "predicate", [RDFS.label, SKOS.prefLabel, WDT.P1476, SKOS.altLabel]
)
def test_missing_rdfs_label_uses_only_other_graph_names(qa, predicate):
    qa.graph.add((WD.Q990, predicate, Literal("Graph Supplied Title")))
    qa.graph.add((WD.Q990, WDT.P57, WD.Q2))
    service = FactualMovieQA(qa.graph)
    assert service.analyze("Who directed 'Graph Supplied Title'?").entity == str(
        WD.Q990
    )
    assert service.index.name_source(WD.Q990) == str(predicate)


def test_unlabelled_entities_keep_identity_and_provenance(qa):
    qa.graph.add((WD.Q190525, WDT.P57, WD.Q2))
    service = FactualMovieQA(qa.graph)
    assert service.analyze("Who directed 'Memento'?").status == "unknown_entity"
    assert service.analyze("Who directed Q190525?").answers == ["Director English"]
    result = service.analyze("Which films did 'Test Director' direct?")
    entry = next(v for v in result.answer_details if v["id"] == str(WD.Q190525))
    assert (
        entry["label"] == "Q190525" and entry["label_source"] == "identifier_fallback"
    )
    assert service.analyze("Who directed Q99999999999?").status == "unknown_entity"


@pytest.mark.parametrize(
    "question,prop,answers",
    [
        (
            "Who is credited with the photography in 'Test Film'?",
            WDT.P344,
            {"Test Cinematographer"},
        ),
        (
            "Who handled cinematography on 'Test Film'?",
            WDT.P344,
            {"Test Cinematographer"},
        ),
        ("Who is credited as director of 'Test Film'?", WDT.P57, {"Director English"}),
        ("Name the performers in 'Test Film'.", WDT.P161, {"Test Actor"}),
        ("Who belongs to the cast of 'Test Film'?", WDT.P161, {"Test Actor"}),
        (
            "Who created the script for 'Test Film'?",
            WDT.P58,
            {"Test Writer", "Director English"},
        ),
        ("Who provided the musical score for 'Test Film'?", WDT.P86, {"Test Composer"}),
        ("On what date was 'Test Film' first released?", WDT.P577, {"2001-01-03"}),
        (
            "What accolades were received by 'Test Film'?",
            WDT.P166,
            {"Academy Award for Best Actor"},
        ),
        ("Where did filming of 'Test Film' take place?", WDT.P915, {"Test City"}),
        (
            "What language was originally spoken in 'Test Film'?",
            WDT.P364,
            {"Test Language"},
        ),
        ("Which movies include 'Test Actor' in their cast?", WDT.P161, {"Test Film"}),
        ("Which films have a screenplay by 'Test Writer'?", WDT.P58, {"Test Film"}),
    ],
)
def test_additional_wording(qa, question, prop, answers):
    result = qa.analyze(question)
    assert result.status == "ok" and result.relation == str(prop), result.as_dict()
    assert set(result.answers) == answers


@pytest.mark.parametrize(
    "title",
    [
        "Phantasm III: Lord of the Dead",
        "A Story of The Dead",
        "A Film for The Dead",
        "A Film by The Dead",
    ],
)
@pytest.mark.parametrize(
    "prefix",
    [
        "What production company made",
        "Which studio produced",
        "Which companies produced",
    ],
)
def test_complete_title_precedes_internal_preposition(qa, title, prefix):
    for node, name in [(WD.Q881, title), (WD.Q882, "The Dead"), (WD.Q883, "The Dead")]:
        qa.graph.add((node, RDFS.label, Literal(name)))
        qa.graph.add((node, WDT.P31, WD.Q11424))
    qa.graph.add((WD.Q881, WDT.P272, WD.Q10))
    result = FactualMovieQA(qa.graph).analyze(f"{prefix} {title}?")
    assert result.entity == str(WD.Q881) and result.answers == ["Test Studio"]


def test_unknown_complete_title_cannot_use_its_known_suffix(qa):
    qa.graph.add((WD.Q882, RDFS.label, Literal("The Dead")))
    qa.graph.add((WD.Q882, WDT.P272, WD.Q10))
    result = FactualMovieQA(qa.graph).analyze(
        "What production company made Unknown Film of The Dead?"
    )
    assert result.status == "unknown_entity" and result.query is None

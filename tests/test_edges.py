"""Recovery tests paired with cases where missing information must NOT be guessed."""

import pytest
from rdflib import Literal
from rdflib.namespace import RDFS

from tests.test_qa import qa
from movieqa import FactualMovieQA
from movieqa.schema import WD, WDT
from tests.variants import omission_variants
from tests.test_punctuation import SAMPLE_SHAPES


@pytest.mark.parametrize(
    "question,prop,answers",
    [
        ("Who directed Test Film", WDT.P57, {"Director English"}),
        ("Who directed 'Test Film", WDT.P57, {"Director English"}),
        ("Who directed Test Film'", WDT.P57, {"Director English"}),
        ("Who directed “Test Film", WDT.P57, {"Director English"}),
        ("Who directed Test Film”", WDT.P57, {"Director English"}),
        ("Who directed 'Test Film?", WDT.P57, {"Director English"}),
        ("Who directed Test Film'?", WDT.P57, {"Director English"}),
        (
            "Please answer this question with a factual approach Who directed Test Film",
            WDT.P57,
            {"Director English"},
        ),
        ("Who directd Test Film", WDT.P57, {"Director English"}),
        ("Who dircted 'Test Film'", WDT.P57, {"Director English"}),
        ("Who is the direcor of Test Film", WDT.P57, {"Director English"}),
        (
            "Who wrote screenply for Test Film",
            WDT.P58,
            {"Test Writer", "Director English"},
        ),
        ("Who is composer of Test Film", WDT.P86, {"Test Composer"}),
        ("Who is the compsoser of 'Test Film'", WDT.P86, {"Test Composer"}),
        (
            "What countries of origin of Test Film",
            WDT.P495,
            {"Test Country", "Second Country"},
        ),
        ("When did Test Film come out", WDT.P577, {"2001-01-03"}),
        ("What is the relase date of Test Film", WDT.P577, {"2001-01-03"}),
        (
            "Which movie directed by Test Director has earlest release date",
            WDT.P57,
            {"Test Film"},
        ),
        ("Who directed Test Flm", WDT.P57, {"Director English"}),
        ("Who directed Test Flim", WDT.P57, {"Director English"}),
        ("Who directed TestFilm", WDT.P57, {"Director English"}),
        ("Who directed 'T est Film'", WDT.P57, {"Director English"}),
        ("Who directed Test Film (2001)", WDT.P57, {"Director English"}),
    ],
)
def test_recoverable_omissions(qa, question, prop, answers):
    result = qa.analyze(question)
    assert result.status == "ok", result.as_dict()
    assert result.relation == str(prop)
    assert set(result.answers) == answers
    assert result.query.startswith("SELECT")


@pytest.mark.parametrize(
    "question",
    [
        "Who directed 'Test Film 2'?",
        "Who directed Test Film 2?",
        "Who directed 'Test Film II'?",
        "Who directed Test Film Returns?",
        "Who directed 'Test Film' and 'Unknown Film 9382091'?",
        "Who directed Test Film and Unknown Film 9382091?",
        "Who directed 'Test Film' and Test Director?",
        "Who directed Test Film and Test Director?",
        "Who directed or wrote 'Test Film'?",
        "Who wrote and directed Test Film?",
        "Who did not direct 'Test Film'?",
        "Who didn't direct Test Film?",
        "Who directed 'Test Film' (2001 or 2020)?",
        "Which films were released in 2001 or 2020?",
        "Who is 'Test Film'?",
        "Who directed?",
        "Test Film?",
        "When did 'Test Film' come?",
        "What is the date of 'Test Film'?",
        "Which films were released before 2001?",
        "Which films were not released in 2001?",
        "Which movies directed by 'Test Director' were released in 2001?",
        "Which movie directed by 'Test Director' has the earliest and latest release date?",
        "Did 'Test Film' win an award?",
        "Who directed 'Missing Long Title 9382091'?",
        "Where was Test Film Returns filmed?",
        "How long is Test Film Returns?",
        "What genre is Test Film Returns?",
        "What language is Test Film Returns in?",
    ],
)
def test_incomplete_or_conflicting_question_is_not_a_positive_fact(qa, question):
    result = qa.analyze(question)
    assert result.status != "ok", result.as_dict()
    assert not result.answers
    assert result.query is None


@pytest.mark.parametrize(
    "message",
    [
        None,
        123,
        [],
        {},
        "",
        " ",
        "\n\t",
        "\u200b\ufeff",
        "?!...",
        "'",
        '"',
        "'  '",
        "Who " * 2000,
    ],
)
def test_empty_invalid_and_oversized_inputs(qa, message):
    result = qa.analyze(message)
    assert result.status != "ok"
    assert not result.answers
    assert result.query is None


@pytest.mark.parametrize("quoted", [True, False])
def test_exact_title_beats_nearby_spelling(qa, quoted):
    qa.graph.add((WD.Q980, RDFS.label, Literal("Test Fill")))
    qa.graph.add((WD.Q980, WDT.P31, WD.Q11424))
    qa.graph.add((WD.Q980, WDT.P57, WD.Q3))
    service = FactualMovieQA(qa.graph)
    name = "'Test Fill'" if quoted else "Test Fill"
    assert service.analyze("Who directed " + name).entity == str(WD.Q980)


def test_ambiguous_typo_cannot_pick_using_available_edges(qa):
    for qid, name in [("Q981", "Silver Moon"), ("Q982", "Silver Mood")]:
        qa.graph.add((WD[qid], RDFS.label, Literal(name)))
        qa.graph.add((WD[qid], WDT.P31, WD.Q11424))
    qa.graph.add((WD.Q981, WDT.P57, WD.Q2))
    result = FactualMovieQA(qa.graph).analyze("Who directed 'Silver Moo'?")
    assert result.status != "ok"


@pytest.mark.parametrize("quoted", [True, False])
def test_dropped_article_and_apostrophe(qa, quoted):
    name = "Kings Speech"
    if quoted:
        name = repr(name)
    result = qa.analyze("Who directed " + name)
    assert result.entity == str(WD.Q107), result.as_dict()


def test_missing_relation_must_not_use_nearest_word(qa):
    assert qa.analyze("Who delighted 'Test Film'?").status != "ok"


def test_recovered_spelling_retains_all_homonyms(qa):
    qa.graph.add((WD.Q985, RDFS.label, Literal("Test Film")))
    qa.graph.add((WD.Q985, WDT.P31, WD.Q11424))
    qa.graph.add((WD.Q985, WDT.P57, WD.Q4))
    service = FactualMovieQA(qa.graph)
    assert service.analyze("Who composed 'Test Flm'?").status == "ambiguous_entity"
    assert service.analyze("Who directed 'Test Flm'?").status == "ambiguous_entity"


@pytest.mark.parametrize(
    "question",
    [
        "Where was Beauty and the Beast Part 2 filmed?",
        "Where was 'Beauty and the Beast Part 2' filmed?",
    ],
)
def test_conjunction_inside_full_title_is_not_multiple_entities(qa, question):
    qa.graph.add((WD.Q986, RDFS.label, Literal("Beauty and the Beast Part 2")))
    qa.graph.add((WD.Q986, WDT.P31, WD.Q11424))
    qa.graph.add((WD.Q986, WDT.P915, WD.Q11))
    result = FactualMovieQA(qa.graph).analyze(question)
    assert result.entity == str(WD.Q986)
    assert result.answers == ["Test City"]


def test_negation_in_title_is_not_request_negation(qa):
    qa.graph.add((WD.Q983, RDFS.label, Literal("Never Let Me Go")))
    qa.graph.add((WD.Q983, WDT.P31, WD.Q11424))
    qa.graph.add((WD.Q983, WDT.P57, WD.Q2))
    assert FactualMovieQA(qa.graph).analyze(
        "Who directed 'Never Let Me Go'?"
    ).entity == str(WD.Q983)


def test_typo_does_not_mask_missing_fact(qa):
    qa.graph.remove((WD.Q1, WDT.P86, None))
    result = qa.analyze("Who is the compsoser of Test Flm?")
    assert result.status == "no_answer", result.as_dict()


@pytest.mark.parametrize("title", ["It", "Up", "M", "1984", "No", "Who", "When"])
def test_short_or_numeric_exact_titles_remain_supported(qa, title):
    for s in list(qa.graph.subjects(RDFS.label, Literal(title))):
        qa.graph.remove((s, None, None))
    qa.graph.add((WD.Q984, RDFS.label, Literal(title)))
    qa.graph.add((WD.Q984, WDT.P31, WD.Q11424))
    qa.graph.add((WD.Q984, WDT.P57, WD.Q2))
    result = FactualMovieQA(qa.graph).analyze(f"Who directed '{title}'?")
    assert result.entity == str(WD.Q984), result.as_dict()


def one_character_mutations(text):
    mutations = {text[:i] + text[i + 1 :] for i in range(len(text))}
    mutations |= {
        text[:i] + text[i + 1] + text[i] + text[i + 2 :] for i in range(len(text) - 1)
    }
    mutations |= {text[:i] + "x" + text[i:] for i in range(len(text) + 1)}
    return sorted(mutations - {text})


@pytest.mark.parametrize("name", one_character_mutations("Test Film"))
@pytest.mark.parametrize("quoted", [True, False])
def test_systematic_single_character_title_errors(qa, name, quoted):
    name = repr(name) if quoted else name
    result = qa.analyze("Who directed " + name + "?")
    assert result.entity == str(WD.Q1), result.as_dict()
    assert result.answers == ["Director English"]


@pytest.mark.parametrize("word", one_character_mutations("directed"))
def test_systematic_single_character_relation_errors(qa, word):
    result = qa.analyze("Who " + word + " 'Test Film'?")
    assert result.relation == str(WDT.P57), result.as_dict()
    assert result.answers == ["Director English"]


OMISSION_CASES = [
    (kind, mutated, original, expected)
    for original, _, _, expected in SAMPLE_SHAPES
    for kind, mutated in omission_variants(
        "Please answer this question with a factual approach: " + original
    ).items()
]


@pytest.mark.parametrize("kind,question,original,expected", OMISSION_CASES)
def test_sample_omission_matrix(qa, kind, question, original, expected):
    result = qa.analyze(question)
    baseline = qa.analyze(original)
    assert result.status == "ok", result.as_dict()
    assert set(result.answers) == expected
    for key in ("entity", "relation", "direction", "query"):
        assert getattr(result, key) == getattr(baseline, key)

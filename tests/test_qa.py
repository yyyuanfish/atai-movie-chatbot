"""Synthetic graph: deliberately fictional answers catch hardcoded knowledge.

Run from the checkout with python -m pytest tests -q
"""

import importlib.util
import sys
from pathlib import Path

import pytest
from rdflib import Graph, Literal
from rdflib.namespace import RDFS, SKOS
from rdflib import namespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from movieqa import FactualMovieQA
from movieqa.schema import WD, WDT, DDIS


@pytest.fixture
def qa():
    g = Graph()

    def entity(qid, name, kind=None):
        node = WD[qid]
        g.add((node, RDFS.label, Literal(name)))
        if kind:
            g.add((node, WDT.P31, kind))
        return node

    film = entity("Q1", "Test Film", WD.Q11424)
    director = entity("Q2", "Test Director", WD.Q5)
    composer = entity("Q3", "Test Composer", WD.Q5)
    writer = entity("Q4", "Test Writer", WD.Q5)
    us = entity("Q5", "Test Country")
    uk = entity("Q6", "Second Country")
    award = entity("Q7", "Academy Award for Best Actor")
    nominee = entity("Q8", "Nomination Prize")
    actor = entity("Q9", "Test Actor", WD.Q5)
    company = entity("Q10", "Test Studio")
    location = entity("Q11", "Test City")
    book = entity("Q12", "Test Book")
    genre = entity("Q13", "fictional genre")
    language = entity("Q14", "Test Language")
    editor = entity("Q15", "Test Editor", WD.Q5)
    cinematographer = entity("Q16", "Test Cinematographer", WD.Q5)
    for pid, obj in [
        ("P57", director),
        ("P58", writer),
        ("P58", director),
        ("P86", composer),
        ("P495", us),
        ("P495", uk),
        ("P166", award),
        ("P1411", nominee),
        ("P161", actor),
        ("P272", company),
        ("P162", writer),
        ("P915", location),
        ("P144", book),
        ("P136", genre),
        ("P364", language),
        ("P1040", editor),
        ("P344", cinematographer),
        ("P750", company),
        ("P2515", editor),
        ("P725", actor),
    ]:
        g.add((film, WDT[pid], obj))
    g.add((film, WDT.P577, Literal("2001-01-03", datatype=namespace.XSD.date)))
    g.add((film, WDT.P345, Literal("tt0123456")))
    g.add((film, WDT.P2047, Literal(122)))
    g.add((film, DDIS.rating, Literal("8.4")))
    g.add((film, DDIS.tag, Literal('a "quoted" tag')))
    g.add((director, WDT.P19, location))
    g.add((director, WDT.P166, award))
    for i, title in enumerate(
        [
            "The Director",
            "Release",
            "The Award",
            "Up",
            "It",
            "M",
            "Schindler's List",
            "The King's Speech",
            "Amélie",
            "A Very Long Movie Title With More Than Fifteen Words That Should Still Match In Its Entirety",
        ]
    ):
        node = entity("Q" + str(100 + i), title, WD.Q11424)
        g.add((node, WDT.P57, director))
    g.add((film, SKOS.altLabel, Literal("Alternate Title", lang="en")))
    g.add((director, RDFS.label, Literal("Director English", lang="en")))
    return FactualMovieQA(g)


@pytest.mark.parametrize(
    "question,answers",
    [
        ("Who directed 'Test Film'?", {"Director English"}),
        ("Who helmed Test Film?", {"Director English"}),
        (
            "Who wrote the screenplay for Test Film?",
            {"Test Writer", "Director English"},
        ),
        ("Who penned 'Test Film'?", {"Test Writer", "Director English"}),
        ("Who wrote the music for 'Test Film'?", {"Test Composer"}),
        ("Who composed Test Film?", {"Test Composer"}),
        ("Who is the composer of 'Test Film'?", {"Test Composer"}),
        ("What countries is Test Film from?", {"Test Country", "Second Country"}),
        ("Where is 'Test Film' from?", {"Test Country", "Second Country"}),
        (
            "What are the countries of origin of 'Test Film'?",
            {"Test Country", "Second Country"},
        ),
        (
            "Which countries was 'Test Film' produced in?",
            {"Test Country", "Second Country"},
        ),
        ("Where was 'Test Film' filmed?", {"Test City"}),
        ("When did Test Film come out?", {"2001-01-03"}),
        ("When was 'Test Film' released?", {"2001-01-03"}),
        ("What awards did Test Film win?", {"Academy Award for Best Actor"}),
        ("What awards was 'Test Film' nominated for?", {"Nomination Prize"}),
        ("Who is the director of photography of Test Film?", {"Test Cinematographer"}),
        ("Who are the cast members of Test Film?", {"Test Actor"}),
        ("Who starred in Test Film?", {"Test Actor"}),
        ("What genre is 'Test Film'?", {"fictional genre"}),
        ("Which studio produced Test Film?", {"Test Studio"}),
        ("What company produced 'Test Film'?", {"Test Studio"}),
        ("Who produced Test Film?", {"Test Writer"}),
        ("Who edited Test Film?", {"Test Editor"}),
        ("What language is Test Film in?", {"Test Language"}),
        ("Who distributed Test Film?", {"Test Studio"}),
        ("What is Test Film based on?", {"Test Book"}),
        ("Which film is 'Test Film' based on?", {"Test Book"}),
        ("What is the IMDb ID of Test Film?", {"tt0123456"}),
        ("What is the IMDb rating of Test Film?", {"8.4"}),
        ("How long is Test Film?", {"122"}),
        ("Who designed the costumes for Test Film?", {"Test Editor"}),
        ("Who are the voice actors of Test Film?", {"Test Actor"}),
        ("Who directed 'Alternate Title'?", {"Director English"}),
        ("Who directed ‘The King’s Speech’?", {"Director English"}),
        (
            "Please answer this question with a factual approach: Who directed 'Test Film'?",
            {"Director English"},
        ),
        (
            "Please answer this question: Who directed 'Test Film'?",
            {"Director English"},
        ),
        ("Who directed 'Test Flim'?", {"Director English"}),
        ("Which movies were written by 'Test Writer'?", {"Test Film"}),
        ("What did 'Test Writer' write?", {"Test Film"}),
        ("Which movies starred 'Test Actor'?", {"Test Film"}),
        ("Which films did 'Test Actor' act in?", {"Test Film"}),
        ("Which movies won 'Academy Award for Best Actor'?", {"Test Film"}),
        ("Who won 'Academy Award for Best Actor'?", {"Director English"}),
        ("Who received 'Academy Award for Best Actor'?", {"Director English"}),
        ("Who was born in 'Test City'?", {"Director English"}),
        ("Which films were released in 2001?", {"Test Film"}),
        ("How many movies were written by 'Test Writer'?", {"1"}),
    ],
)
def test_questions(qa, question, answers):
    result = qa.analyze(question)
    assert set(result.answers) == answers, result.as_dict()
    if answers:
        assert result.status == "ok"
        assert result.query.startswith("SELECT")
        assert result.text == "The factual answer is: " + " and ".join(result.answers)


@pytest.mark.parametrize(
    "name",
    [
        "The Director",
        "Release",
        "The Award",
        "Up",
        "It",
        "M",
        "Schindler's List",
        "The King's Speech",
        "Amelie",
        "A Very Long Movie Title With More Than Fifteen Words That Should Still Match In Its Entirety",
    ],
)
@pytest.mark.parametrize("quoted", [True, False])
def test_entity_names(qa, name, quoted):
    title = repr(name) if quoted else name
    assert qa.analyze(f"Who directed {title}?").answers == ["Director English"]


def test_unknown_does_not_fall_back_to_relation_words(qa):
    assert qa.analyze("Who directed 'Unknown Film 9382091'?").status == "unknown_entity"


def test_release_year_is_not_an_entity(qa):
    qa.graph.add((WD.Q2001, RDFS.label, Literal("2001")))
    qa = FactualMovieQA(qa.graph)
    assert qa.analyze("Which films were released in 2001?").answers == ["Test Film"]


def test_never_invent_missing_fact(qa):
    qa.graph.remove((WD.Q1, WDT.P86, None))
    assert qa.analyze("Who composed 'Test Film'?").status == "no_answer"


def test_ambiguous_title_and_year(qa):
    qa.graph.add((WD.Q888, RDFS.label, Literal("Test Film")))
    qa.graph.add((WD.Q888, WDT.P31, WD.Q11424))
    qa.graph.add((WD.Q888, WDT.P57, WD.Q4))
    qa.graph.add((WD.Q888, WDT.P577, Literal("2020-02-01")))
    qa = FactualMovieQA(qa.graph)
    assert qa.analyze("Who directed 'Test Film'?").status == "ambiguous_entity"
    assert qa.analyze("Who directed 'Test Film' (2020)?").answers == ["Test Writer"]
    assert qa.analyze("Who directed 'Test Film' (1999)?").status == "unknown_entity"


def test_ordering_ties_and_rereleases(qa):
    for qid, date in [
        ("Q501", "1999-02-01"),
        ("Q502", "1999-02-01"),
        ("Q503", "2022-01-01"),
    ]:
        qa.graph.add((WD[qid], RDFS.label, Literal(qid)))
        qa.graph.add((WD[qid], WDT.P31, WD.Q11424))
        qa.graph.add((WD[qid], WDT.P57, WD.Q2))
        qa.graph.add((WD[qid], WDT.P577, Literal(date)))
    qa.graph.add((WD.Q501, WDT.P577, Literal("2025-01-01")))
    qa = FactualMovieQA(qa.graph)
    result = qa.analyze(
        "Which movie directed by 'Test Director' has the earliest release date?"
    )
    assert set(result.answers) == {"Q501", "Q502"}, result.as_dict()
    assert "MIN(" in result.query
    assert "LIMIT 1" not in result.query
    assert qa.analyze(
        "What is the latest movie directed by 'Test Director'?"
    ).answers == ["Q503"]


def test_dates_and_all_answers(qa):
    qa.graph.add(
        (
            WD.Q1,
            WDT.P577,
            Literal("2001-01-03T00:00:00Z", datatype=namespace.XSD.dateTime),
        )
    )
    qa.graph.add((WD.Q1, WDT.P577, Literal("2001-01-04", datatype=namespace.XSD.date)))
    assert qa.analyze("When did 'Test Film' come out?").answers == [
        "2001-01-03",
        "2001-01-04",
    ]


def test_subclass_films(qa):
    qa.graph.remove((WD.Q1, WDT.P31, None))
    qa.graph.add((WD.Q1, WDT.P31, WD.Q777))
    qa.graph.add((WD.Q777, WDT.P279, WD.Q11424))
    qa = FactualMovieQA(qa.graph)
    assert qa.analyze("Which films were written by 'Test Writer'?").answers == [
        "Test Film"
    ]


def test_missing_label_is_not_dropped(qa):
    qa.graph.add((WD.Q1, WDT.P58, WD.Q9999))
    assert "Q9999" in qa.analyze("Who wrote 'Test Film'?").answers


def test_property_labels(qa):
    qa.graph.add((WDT.P123456, RDFS.label, Literal("special property")))
    qa.graph.add((WD.Q1, WDT.P123456, Literal("stored value")))
    qa = FactualMovieQA(qa.graph)
    assert qa.analyze("What is the special property of 'Test Film'?").answers == [
        "stored value"
    ]


def test_answers_really_come_from_sparql(qa, monkeypatch):
    original = qa.graph.query
    calls = []

    def traced(query, *args, **kwargs):
        calls.append(query)
        return original(query, *args, **kwargs)

    monkeypatch.setattr(qa.graph, "query", traced)
    assert qa.analyze("Who directed 'Test Film'?").answers
    assert len(calls) == 1 and "SELECT DISTINCT ?answer" in calls[0]


def test_raw_queries(qa):
    assert qa.answer(f"ASK {{ {WD.Q1.n3()} {WDT.P57.n3()} {WD.Q2.n3()} }}") == "true"
    assert (
        qa.answer(f"SELECT ?d WHERE {{ {WD.Q1.n3()} {WDT.P57.n3()} ?d }}")
        == "Director English"
    )
    assert "No results" in qa.answer("SELECT ?s WHERE { ?s <urn:missing> ?o }")


@pytest.mark.parametrize(
    "query",
    [
        "SELECT ?s WHERE { SERVICE <http://example.org/> { ?s ?p ?o } }",
        "SELECT ?s FROM <http://example.org/> WHERE { ?s ?p ?o }",
    ],
)
def test_raw_queries_stay_local(qa, query):
    with pytest.raises(ValueError, match="local film graph"):
        qa.answer(query)


def test_callback_survives_error(qa):
    from movieqa.transport import Agent
    from threading import RLock

    agent = Agent.__new__(Agent)
    agent.qa, agent._lock = qa, RLock()

    class Room:
        room_id = "test"

        def __init__(self):
            self.messages = []

        def post_messages(self, msg):
            self.messages.append(msg)

    room = Room()
    agent.on_new_message("SELECT invalid SPARQL", room)
    agent.on_new_message("Who directed 'Test Film'?", room)
    assert len(room.messages) == 2
    assert room.messages[1] == "The factual answer is: Director English"


def test_import_main_does_not_load_or_login():
    path = Path(__file__).resolve().parents[1] / "main.py"
    spec = importlib.util.spec_from_file_location("movieqa_main", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert callable(mod.main)

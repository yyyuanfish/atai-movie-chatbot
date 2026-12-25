from __future__ import annotations

import re
import html
import unicodedata
from dataclasses import dataclass, field

from rdflib import Namespace
from rdflib.term import Identifier

WD = Namespace("http://www.wikidata.org/entity/")
WDT = Namespace("http://www.wikidata.org/prop/direct/")
DDIS = Namespace("http://ddis.ch/atai/")

# Copy/paste formatting controls are not token boundaries in English questions.
INVISIBLE = str.maketrans(
    "",
    "",
    "\u00ad\u200b\u200c\u200d\u200e\u200f\u2060\ufeff"
    "\u202a\u202b\u202c\u202d\u202e\u2066\u2067\u2068\u2069",
)
WRAPPER = re.compile(
    r"^\s*please answer this question(?:\s+with a factual approach)?\s*:\s*", re.I
)
QUESTION_START = re.compile(
    r"^(?:please\b|who\b|what\b|which\b|when\b|where\b|how\b|name\b|list\b|show\b|find\b)",
    re.I,
)


def surface_key(text: str) -> str:
    """Keep meaningful title punctuation when breaking a normalized-name tie."""
    text = unicodedata.normalize("NFKC", text.translate(INVISIBLE)).casefold()
    text = text.translate(str.maketrans({"‘": "'", "’": "'", "“": '"', "”": '"'}))
    return " ".join(text.split())


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKD", text.translate(INVISIBLE).casefold())
    text = "".join(c for c in text if not unicodedata.combining(c))
    return " ".join(re.findall(r"\w+", text))


def strip_evaluation_wrapper(text: str) -> str:
    # Also used before raw SPARQL detection: no changes to query contents.
    return WRAPPER.sub("", text, count=1).strip()


def clean_question(text: str) -> str:
    """Normalize presentation noise in natural language only, never raw SPARQL.

    Do not delete punctuation globally: it can belong to a title or literal.
    One HTML decode handles copied LMS text without recursively interpreting it.
    """
    text = unicodedata.normalize(
        "NFKC", html.unescape(text).translate(INVISIBLE)
    ).strip()
    text = re.sub(r"""\\(["'])""", r"\1", text)
    for _ in range(4):
        previous = text
        fence = re.fullmatch(
            r"```(?:text|plaintext|markdown)?[ \t]*\n(.*?)\n?```", text, re.S | re.I
        )
        if fence:
            text = fence[1].strip()
        if text.startswith("> "):
            text = text[2:].strip()
        for left, right in [
            ("**", "**"),
            ("__", "__"),
            ("*", "*"),
            ("_", "_"),
            ("`", "`"),
            ('"', '"'),
            ("'", "'"),
            ("“", "”"),
            ("‘", "’"),
            ("«", "»"),
            ("「", "」"),
        ]:
            if text.startswith(left) and text.endswith(right):
                inner = text[len(left) : -len(right)].strip()
                if QUESTION_START.match(inner):
                    text = inner
                    break
        text = strip_evaluation_wrapper(text)
        text = re.sub(
            r"^please answer this question(?:\s+with a factual approach)?\s*[:—-]?\s*(?=(?:who|what|which|when|where|how)\b)",
            "",
            text,
            flags=re.I,
        )
        if text == previous:
            break
    return text


@dataclass(frozen=True)
class Mention:
    node: Identifier
    surface: str
    masked: str
    score: float
    explicit: bool = False


@dataclass(frozen=True)
class QueryPlan:
    anchor: Identifier | None
    property_uri: Identifier
    inverse: bool = False
    movies_only: bool = False
    order: str | None = None
    count: bool = False
    year: str | None = None
    people_only: bool = False
    date_comparison: str | None = None
    date_value: str | None = None
    numeric_comparison: str | None = None
    numeric_value: str | None = None


@dataclass
class QAResult:
    status: str
    text: str
    answers: list[str] = field(default_factory=list)
    query: str | None = None
    entity: str | None = None
    relation: str | None = None
    direction: str | None = None
    candidates: list[dict] = field(default_factory=list)
    answer_details: list[dict] = field(default_factory=list)
    entity_details: dict | None = None

    def as_dict(self) -> dict:
        from dataclasses import asdict

        return asdict(self)

from __future__ import annotations

import re
from dataclasses import dataclass

from rdflib import Graph, URIRef
from rdflib.namespace import RDFS

from .schema import DDIS, WD, WDT, normalize


@dataclass(frozen=True)
class Relation:
    uri: URIRef
    name: str
    patterns: tuple[str, ...]


def relation(pid, name, *patterns):
    return Relation(
        DDIS[pid[5:]] if pid.startswith("ddis:") else WDT[pid], name, patterns
    )


# Specific phrases precede generic verbs. Entity names are masked before matching.
RELATIONS = (
    relation(
        "P344",
        "cinematographer",
        r"cinematograph\w*",
        r"photography",
        r"who (?:shot|photographed)",
    ),
    relation("P2515", "costume designer", r"costume\w*"),
    relation(
        "P915",
        "filming location",
        r"filming locations?",
        r"where.*(?:filmed|filming|shot)",
        r"(?:filmed|shot).*(?:where|in|at|location|countr)",
    ),
    relation("P1411", "nominated for", r"nominat\w*"),
    relation(
        "P86",
        "composer",
        r"compos\w*",
        r"scor(?:e|ed|ing)",
        r"soundtrack",
        r"music(?:al)?",
        r"theme music",
    ),
    relation(
        "P495",
        "country of origin",
        r"countr(?:y|ies) of origin",
        r"originat\w*",
        r"countr(?:y|ies).*(?:from|made|produc\w*|origin\w*)",
        r"(?:from|made in).*countr(?:y|ies)",
        r"origin countr(?:y|ies)",
        r"where.*(?:made|produced|from)",
    ),
    relation(
        "P272",
        "production company",
        r"production compan\w*",
        r"compan\w*.*produc\w*",
        r"produc\w*.*compan\w*",
        r"studios?",
    ),
    relation("P345", "IMDb ID", r"imdb(?: identifier| id| number)?"),
    relation("P1657", "MPA film rating", r"mpaa?", r"age (?:rating|classification)"),
    relation(
        "ddis:rating",
        "user rating",
        r"(?:user|audience|imdb) rating",
        r"rating",
        r"rated",
    ),
    relation(
        "P569",
        "date of birth",
        r"(?:when|date|year).*born",
        r"birth ?date",
        r"date of birth",
        r"birthday",
    ),
    relation(
        "P570", "date of death", r"(?:when|date|year).*die[ds]?", r"date of death"
    ),
    relation(
        "P19",
        "place of birth",
        r"(?:where|place|city|town|countr\w*).*born",
        r"born in",
        r"birthplace",
        r"place of birth",
    ),
    relation(
        "P20", "place of death", r"(?:where|place|city).*die[ds]?", r"place of death"
    ),
    relation("P27", "country of citizenship", r"citizenship", r"nationalit\w*"),
    relation(
        "P166",
        "award received",
        r"awards?",
        r"prizes?",
        r"honou?rs?",
        r"won",
        r"wins?",
        r"accolades?",
    ),
    relation(
        "P58",
        "screenwriter",
        r"screen\s?play\w*",
        r"screen\s?writer\w*",
        r"scripts?",
        r"writers?",
        r"writ(?:e|es|ing|ten)",
        r"wrote",
        r"penned",
        r"authored",
    ),
    relation(
        "P57",
        "director",
        r"direct(?:or|ors|ed|s|ing)?",
        r"helm(?:ed|s|ing)?",
        r"filmmaker",
    ),
    relation(
        "P161",
        "cast member",
        r"cast",
        r"performers?",
        r"actors?",
        r"actress(?:es)?",
        r"star(?:red|ring|s)?",
        r"act(?:ed|s|ing)? in",
        r"appear(?:ed|s|ing)? in",
        r"featur(?:e|ed|es|ing)",
        r"portray\w*",
    ),
    relation("P136", "genre", r"genres?", r"(?:kind|type|category) of (?:film|movie)"),
    relation("P162", "producer", r"produc(?:er|ers|ed|e|es|ing)"),
    relation("P1040", "film editor", r"edit(?:or|ors|ed|ing)?"),
    relation(
        "P364", "original language of film or TV show", r"languages?", r"spoken in"
    ),
    relation("P750", "distributor", r"distribut\w*"),
    relation(
        "P144",
        "based on",
        r"based on",
        r"adapt(?:ed|ation) (?:from|of)",
        r"source (?:material|novel|book)",
        r"remakes?",
    ),
    relation(
        "P577",
        "publication date",
        r"releas\w*",
        r"(?:came|come|comes) out",
        r"premier\w*",
        r"publication date",
        r"debut\w*",
        r"opening date",
    ),
    relation(
        "P2047",
        "duration",
        r"runtime",
        r"running time",
        r"duration",
        r"how long",
        r"length",
        r"minutes",
    ),
    relation("P179", "part of the series", r"(?:film |movie )?(?:series|franchise)"),
    relation(
        "P155",
        "follows",
        r"prequel",
        r"preced(?:e|es|ed|ing)",
        r"follows",
        r"came before",
    ),
    relation("P156", "followed by", r"sequel", r"followed by", r"came after"),
    relation("P921", "main subject", r"main subject", r"about", r"themes?"),
    relation(
        "P840",
        "narrative location",
        r"set in",
        r"where.*set",
        r"setting",
        r"take place",
        r"takes place",
        r"narrative location",
    ),
    relation("P180", "depicts", r"depict\w*"),
    relation("P725", "voice actor", r"voice actors?", r"voiced"),
    relation("P26", "spouse", r"spouse", r"married", r"wife", r"husband"),
    relation("P106", "occupation", r"occupations?", r"professions?"),
    relation("P1542", "has effect", r"has effect"),
    relation("ddis:tag", "user tag", r"tags?"),
)


class RelationMatcher:
    def __init__(self, graph: Graph):
        self.rules = [
            (r, [re.compile(r"\b(?:" + p + r")\b") for p in r.patterns])
            for r in RELATIONS
        ]
        self.graph_labels: dict[str, URIRef] = {}
        # Also support precise labels of properties present in this particular KG.
        for subject, label in graph.subject_objects(RDFS.label):
            uri = str(subject)
            if uri.startswith(str(WDT)) or uri.startswith(str(DDIS)):
                self.graph_labels.setdefault(normalize(str(label)), subject)
            elif uri.startswith(str(WD)) and re.fullmatch(
                r"P\d+", uri.rsplit("/", 1)[-1]
            ):
                self.graph_labels.setdefault(
                    normalize(str(label)), WDT[uri.rsplit("/", 1)[-1]]
                )

    def match(self, text: str, ordered: bool = False) -> Relation | None:
        if re.search(r"\bwho\b.*\b(?:received|won) entityanchor\b", text):
            return next(r for r in RELATIONS if r.uri == WDT.P166)
        if re.search(r"\bimdb rating\b", text):
            return next(r for r in RELATIONS if r.uri == DDIS.rating)
        # Multiword exact KG property labels outrank broad single-word synonyms.
        precise = [
            (label, uri)
            for label, uri in self.graph_labels.items()
            if len(label.split()) >= 2
            and re.search(r"\b" + re.escape(label) + r"\b", text)
            and not (ordered and uri == WDT.P577)
        ]
        if precise:
            label, uri = max(precise, key=lambda item: len(item[0]))
            return Relation(uri, label, ())
        # Distinguish voice actors from general cast members.
        if re.search(r"\b(?:voice actor|voiced)\b", text):
            return next(r for r in RELATIONS if r.uri == WDT.P725)
        if "followed by" in text:
            return next(r for r in RELATIONS if r.uri == WDT.P156)
        for item, patterns in self.rules:
            if ordered and item.uri == WDT.P577:
                continue
            if any(pattern.search(text) for pattern in patterns):
                return item
        for label, uri in self.graph_labels.items():
            if len(label) >= 4 and re.search(r"\b" + re.escape(label) + r"\b", text):
                return Relation(uri, label, ())
        return None

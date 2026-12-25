from __future__ import annotations

import logging
import re

from rdflib import Graph, Literal

from .entities import EntityIndex, QUOTES
from .relations import RelationMatcher
from .schema import (
    DDIS,
    WDT,
    QAResult,
    QueryPlan,
    clean_question,
    normalize,
    strip_evaluation_wrapper,
)
from .sparql import compile_highest_rating_by_director, compile_query, raw_sparql
from .recovery import repair_context

LOG = logging.getLogger(__name__)
SPARQL_START = re.compile(
    r"^\s*(?:\#[^\n]*(?:\n|$)\s*)*(?:PREFIX\b|BASE\b|SELECT\b|ASK\b|CONSTRUCT\b|DESCRIBE\b)",
    re.I,
)
ORDER = re.compile(r"\b(earliest|first|oldest|latest|newest|most recent)\b")
MOVIE_REQUEST = re.compile(
    r"\b(?:which|what|name|list|find|show|give|tell|how many)\s+"
    r"(?:(?:me|is|was|are|were|the|a|an|all|some|of|first|earliest|oldest|latest|newest|most|recent|other)\s+){0,8}"
    r"(?:movies?|films?)\b(?!\s+(?:director|producer|writer|editor|composer|genre|language|studio))"
)


def intent(text: str, prop, is_film: bool) -> tuple[bool, bool]:
    if prop == WDT.P144 and re.search(r"\bremakes?\b", text):
        return True, True
    if prop == WDT.P144 and re.search(r"entityanchor (?:is |was )?based on", text):
        return False, False
    movies = bool(
        MOVIE_REQUEST.search(text)
        or re.search(
            r"\b(?:movies?|films?) (?:directed|written|produced|scored|starring|featuring|distributed|edited)\b",
            text,
        )
    )
    if movies:
        return True, True
    if re.search(r"\b(?:what|which) (?:did|does|has) entityanchor\b", text):
        return True, prop in {WDT.P57, WDT.P58, WDT.P86, WDT.P161, WDT.P162, WDT.P1040}
    # Head retrieval isn't limited to movies: award winners / people born in a city.
    if re.search(r"\bwho\b", text) and prop in {WDT.P166, WDT.P1411}:
        return True, False
    if prop == WDT.P19 and re.search(
        r"\b(?:who|which (?:actors?|directors?|people|persons?))\b.*\bborn in entityanchor",
        text,
    ):
        return True, False
    if prop == WDT.P27 and re.search(
        r"\b(?:who|which (?:actors?|people|persons?))\b", text
    ):
        return True, False
    if re.search(r"\b(?:which|what)\b.*\b(?:has|have) entityanchor (?:as|for)\b", text):
        return True, False
    return False, False


class FactualMovieQA:
    """Pure QA service; no network/login/LLM side effects during construction."""

    def __init__(
        self,
        graph: Graph,
        entity_backend="rules",
        spacy_model="en_core_web_md",
        allow_raw=True,
    ):
        self.allow_raw = allow_raw
        self.graph = graph
        self.index = EntityIndex(graph, backend=entity_backend, spacy_model=spacy_model)
        self.matcher = RelationMatcher(graph)

    def answer(self, message: str) -> str:
        return self.analyze(message).text

    def analyze(self, message: str) -> QAResult:
        if not isinstance(message, str) or len(message) > 10000:
            return QAResult(
                "unsupported", "Please send one short factual movie question as text."
            )
        # Literal contents of raw SPARQL must survive all typography/HTML cleanup.
        raw_question = strip_evaluation_wrapper(message)
        if SPARQL_START.match(raw_question):
            if not self.allow_raw:
                return QAResult(
                    "unsupported", "Please ask a movie question in plain English."
                )
            return QAResult(
                "raw_sparql",
                raw_sparql(self.graph, raw_question, self.index.name),
                query=raw_question,
            )
        question = clean_question(message)
        # Remove politeness only before an explicit wh-question. A yes/no
        # question needs a different query plan and must keep its meaning.
        question = re.sub(
            r"^(?:please\s+)?(?:(?:can|could|would) you (?:please )?)?"
            r"(?:(?:tell|show) me |let me know |do you know )"
            r"(?=(?:who|what|which|when|how|where)\b)",
            "",
            question,
            flags=re.I,
        )
        if not normalize(question):
            return QAResult(
                "unsupported", "Please ask a factual question about a movie."
            )

        from .compositional import run as compositional_query

        compound = compositional_query(self, question)
        if compound is not None:
            return compound

        possessive = self._possessive_filmography(question)
        if possessive is not None:
            return possessive

        quoted_names = {
            normalize(next(x for x in m.groups() if x is not None))
            for m in QUOTES.finditer(question)
        }
        if len(quoted_names) > 1:
            return QAResult(
                "unsupported", "Please ask about one named movie or person at a time."
            )

        highest_rating = self._highest_rating_by_director(question)
        if highest_rating is not None:
            return highest_rating

        # A year in an explicit release-year question is a literal constraint,
        # even if the graph also has an entity labelled "2001".
        if not QUOTES.search(question):
            if (
                MOVIE_REQUEST.search(normalize(question))
                and len(set(re.findall(r"\b(?:18|19|20)\d{2}\b", question))) > 1
            ):
                return QAResult("unsupported", "Please specify one release year.")
            literal_plan = self._literal_plan(question)
            if literal_plan is not None:
                supported_comparison = bool(
                    literal_plan.date_comparison or literal_plan.numeric_comparison
                )
                problem = self._context_problem(
                    repair_context(normalize(question)),
                    allow_supported_comparison=supported_comparison,
                )
                if problem:
                    return problem
                return self._execute(literal_plan)

        mentions, explicit = self.index.mentions(question, self.matcher)
        ranked = []
        saw_relation = False
        for mention in mentions:
            text = repair_context(mention.masked)
            problem = self._context_problem(text)
            if problem:
                return problem
            ordering = ORDER.search(text)
            rel = self.matcher.match(text, ordered=bool(ordering))
            if rel is None and ordering:
                rel = self.matcher.match(text)
            if rel is None:
                continue
            saw_relation = True
            inverse, movies_only = intent(
                text, rel.uri, self.index.is_film(mention.node)
            )
            order = None
            if ordering:
                if not inverse:
                    # "earliest release of X" is a date request, not film ranking.
                    if rel.uri != WDT.P577:
                        continue
                else:
                    order = (
                        "latest"
                        if ordering.group() in {"latest", "newest", "most recent"}
                        else "earliest"
                    )
                    movies_only = True
            # Respect an explicit film year; do not silently answer for another version.
            years = set(re.findall(r"\b(?:18|19|20)\d{2}\b", text))
            if len(years) > 1:
                return QAResult(
                    "unsupported",
                    "Please specify one release year to identify the movie.",
                )
            year = re.search(r"\b(?:18|19|20)\d{2}\b", text)
            if year and inverse:
                return QAResult(
                    "unsupported",
                    "Please ask for the film list and release-year filter separately.",
                )
            if year and (
                not self.index.is_film(mention.node)
                or year.group() not in self.index.years(mention.node)
            ):
                continue
            # Missing facts cannot disambiguate homonyms in an incomplete graph.
            score = mention.score
            if not inverse and self.index.is_film(mention.node):
                score += 3
            if not explicit and re.search(r"\bentityanchor\b", text):
                # Reject incidental vocabulary entities at the beginning of a question.
                if text.startswith("entityanchor ") and mention.surface in {
                    "who",
                    "what",
                    "which",
                    "when",
                    "where",
                    "how",
                }:
                    continue
            plan = QueryPlan(
                mention.node,
                rel.uri,
                inverse,
                movies_only,
                order,
                bool(re.search(r"\b(?:how many|number of)\b", text)),
                people_only=inverse
                and bool(re.search(r"\b(?:who|which people|which persons)\b", text)),
            )
            ranked.append((score, mention, plan))

        if not ranked:
            special = self._literal_plan(question)
            if special:
                return self._execute(special)
            if mentions and not saw_relation:
                return QAResult(
                    "unknown_relation",
                    "I could not identify the requested relation. Please ask for one movie fact, such as its director, cast, or release date.",
                )
            return QAResult(
                "unknown_entity",
                "I could not identify that name in the movie knowledge graph. Please include its exact title or name, and a release year if needed.",
            )

        ranked.sort(key=lambda item: (-item[0], str(item[1].node)))
        top = ranked[0]
        # Distinct mentioned entities require a separate multi-anchor interpretation;
        # don't answer only half of a conjunctive question.
        if explicit and len({normalize(m.surface) for _, m, _ in ranked}) > 1:
            return QAResult(
                "unsupported", "Please ask about one named movie or person at a time."
            )
        ties = {str(m.node): m for score, m, _ in ranked if abs(score - top[0]) < 0.001}
        if len(ties) > 1:
            options = []
            candidates = []
            for node, m in sorted(ties.items()):
                years = "/".join(sorted(self.index.years(m.node)))
                qid = node.rsplit("/", 1)[-1]
                options.append(
                    f"{self.index.name(m.node)} ({years + '; ' if years else ''}{qid})"
                )
                candidates.append(
                    {
                        "id": node,
                        "label": self.index.name(m.node),
                        "years": sorted(self.index.years(m.node)),
                    }
                )
            return QAResult(
                "ambiguous_entity",
                "Which one do you mean: "
                + " or ".join(options)
                + "? Please repeat the question with a release year or QID.",
                candidates=candidates,
            )
        result = self._execute(top[2])
        # Explicit date extrema still retrieve all dates with SPARQL first.
        if result.answers and top[2].property_uri == WDT.P577 and not top[2].inverse:
            ordering = ORDER.search(top[1].masked)
            if ordering:
                fn = (
                    max
                    if ordering.group() in {"latest", "newest", "most recent"}
                    else min
                )
                result.answers = [fn(result.answers)]
                result.text = "The factual answer is: " + result.answers[0]
                result.answer_details = [
                    d for d in result.answer_details if d["label"] in result.answers
                ]
        return result

    def _possessive_filmography(self, question):
        """Make the omitted role explicit for a bounded possessive movie query.

        A director-filmography interpretation is stated in the reply, never
        silently inferred for an actor or used to choose between homonyms.
        """
        match = re.fullmatch(
            r"(?:which|what)\s+(?:(?:is|was)\s+)?(?P<name>.+?)['’]s\s+"
            r"(?P<order>earliest|first|oldest|latest|newest|most recent)\s+"
            r"(?:movie|film)[?!.]*",
            question,
            re.I,
        )
        if not match:
            return None
        surface = match["name"].strip().strip('"“”')
        nodes, _, _ = self.index.resolve_surface(surface, "entityanchor")
        if not nodes:
            return QAResult(
                "unknown_entity",
                "I could not identify that name in the movie knowledge graph. Please include its exact name or QID.",
            )
        if len(nodes) != 1:
            candidates = [
                {
                    "id": str(n),
                    "label": self.index.name(n),
                    "years": sorted(self.index.years(n)),
                }
                for n in sorted(nodes, key=str)
            ]
            return QAResult(
                "ambiguous_entity",
                "Which person do you mean: "
                + " or ".join(
                    f"{c['label']} ({c['id'].rsplit('/', 1)[-1]})" for c in candidates
                )
                + "? Please repeat the question with a QID and an explicit role.",
                candidates=candidates,
            )
        node = next(iter(nodes))
        if self.index.is_film(node) or not any(self.graph.subjects(WDT.P57, node)):
            return QAResult(
                "unknown_relation",
                "Do you mean films directed by, written by, or featuring "
                + self.index.name(node)
                + "? Please specify the relation.",
            )
        qid = str(node).rsplit("/", 1)[-1]
        result = self.analyze(
            f"Which movie directed by {qid} has the {match['order']} release date?"
        )
        if result.status == "ok":
            result.text = (
                f"For films directed by {self.index.name(node)}, "
                + result.text[0].lower()
                + result.text[1:]
            )
        return result

    def _highest_rating_by_director(self, question):
        normalized = normalize(question)
        asks_for_top_rating = re.search(
            r"\b(?:highest|top|best|maximum|max)\s+(?:user\s+)?rating\b", normalized
        )
        if not asks_for_top_rating or not re.search(
            r"\bdirect(?:ed|or)\s+by\b", normalized
        ):
            return None
        mentions, explicit = self.index.mentions(question, self.matcher)
        nodes = {mention.node for mention in mentions}
        if not explicit or len(nodes) != 1:
            return None
        director = next(iter(nodes))
        if self.index.is_film(director) or not any(
            self.graph.subjects(WDT.P57, director)
        ):
            return None

        query = compile_highest_rating_by_director(director)
        rows = list(self.graph.query(query))
        films = {row.answer for row in rows if row.answer is not None}
        answers = sorted(
            {self.index.name(film) for film in films},
            key=lambda name: (name.casefold(), name),
        )
        if not answers:
            return QAResult(
                "no_answer",
                "I could not find an answer in the movie knowledge graph.",
                query=query,
                entity=str(director),
                relation=str(DDIS.rating),
                direction="head",
            )
        details = [
            {
                "id": str(film),
                "label": self.index.name(film),
                "label_source": self.index.name_source(film),
            }
            for film in sorted(films, key=str)
        ]
        return QAResult(
            "ok",
            "The factual answer is: " + " and ".join(answers),
            answers,
            query,
            str(director),
            str(DDIS.rating),
            "head",
            answer_details=details,
            entity_details={
                "id": str(director),
                "label": self.index.name(director),
                "label_source": self.index.name_source(director),
                "years": sorted(self.index.years(director)),
            },
        )

    def _context_problem(self, text, allow_supported_comparison=False):
        if not allow_supported_comparison and re.search(
            r"\b(?:not|never|except|excluding|without|neither|nor)\b|\b(?:didn|doesn|isn|wasn|don) t\b",
            text,
        ):
            return QAResult(
                "unsupported",
                "Please ask for a positive fact, such as who directed a movie. I cannot infer negative facts from missing graph entries.",
            )
        if re.search(r"\bentityanchor (?:and|or)\b|\b(?:and|or) entityanchor\b", text):
            return QAResult(
                "unsupported", "Please ask about one named movie or person at a time."
            )
        clauses = re.split(r"\b(?:and|or)\b", text)
        requested = {
            rel.uri
            for clause in clauses
            if (rel := self.matcher.match(clause)) is not None
        }
        if len(clauses) > 1 and len(requested) > 1:
            return QAResult(
                "unsupported",
                "Please ask for one relation at a time, for example the director or the screenwriter.",
            )
        orders = ORDER.findall(text)
        if any(o in {"earliest", "first", "oldest"} for o in orders) and any(
            o in {"latest", "newest", "most recent"} for o in orders
        ):
            return QAResult(
                "unsupported",
                "Please choose either the earliest or the latest release.",
            )
        if not allow_supported_comparison and re.search(
            r"\b(?:before|after|between|since|until|older than|newer than)\b.*\b\d{4}\b",
            text,
        ):
            return QAResult(
                "unsupported",
                "Please ask for one exact release year or a movie's release date.",
            )
        if re.match(r"^(?:did|does|is|are|was|were|has|have|can|could)\b", text):
            return QAResult(
                "unsupported",
                "Please ask which movie or person, or what fact, you want me to retrieve.",
            )
        return None

    def _literal_plan(self, question):
        text = repair_context(normalize(QUOTES.sub(" entityanchor ", question)))
        rel = self.matcher.match(text)
        if rel is None or not MOVIE_REQUEST.search(text):
            return None
        if rel.uri == WDT.P577:
            comparison = re.search(
                r"\b(on or before|on or after|before|after)\s+(\d{4}-\d{2}-\d{2})\b",
                question,
                re.I,
            )
            if comparison:
                operation = {
                    "before": "before",
                    "after": "after",
                    "on or before": "on_or_before",
                    "on or after": "on_or_after",
                }[comparison.group(1).casefold()]
                return QueryPlan(
                    None,
                    rel.uri,
                    inverse=True,
                    movies_only=True,
                    date_comparison=operation,
                    date_value=comparison.group(2),
                )
            year = re.search(r"\b(?:18|19|20)\d{2}\b", text)
            if year:
                return QueryPlan(None, rel.uri, True, True, year=year.group())
        if rel.uri == DDIS.rating:
            not_below = re.search(
                r"\b(?:not|never)\b.{0,30}\b(?:below|under|less than)\s+(\d+(?:\.\d+)?)\b",
                question,
                re.I,
            )
            if not_below:
                return QueryPlan(
                    None,
                    rel.uri,
                    inverse=True,
                    movies_only=True,
                    numeric_comparison=">=",
                    numeric_value=not_below.group(1),
                )
        if rel.uri in {DDIS.tag, WDT.P345}:
            quoted = list(QUOTES.finditer(question))
            if len(quoted) == 1:
                value = next(x for x in quoted[0].groups() if x is not None)
                return QueryPlan(Literal(value), rel.uri, True, True)
        return None

    def _execute(self, plan):
        query = compile_query(plan)
        LOG.debug("SPARQL:\n%s", query)
        rows = list(self.graph.query(query))
        details = []
        if plan.count and not plan.order:
            values = [str(rows[0].answerCount)] if rows else ["0"]
        else:
            terms = {row.answer for row in rows if row.answer is not None}
            values = sorted(
                {self.index.name(term) for term in terms},
                key=lambda v: (v.casefold(), v),
            )
            details = [
                {
                    "id": str(term),
                    "label": self.index.name(term),
                    "label_source": self.index.name_source(term),
                }
                for term in sorted(terms, key=str)
            ]
            if plan.count:
                values = [str(len(terms))]
        return QAResult(
            "ok" if values else "no_answer",
            (
                "The factual answer is: " + " and ".join(values)
                if values
                else "I could not find an answer in the movie knowledge graph."
            ),
            values,
            query,
            str(plan.anchor) if plan.anchor is not None else None,
            str(plan.property_uri),
            "head" if plan.inverse else "tail",
            answer_details=details,
            entity_details=(
                {
                    "id": str(plan.anchor),
                    "label": self.index.name(plan.anchor),
                    "label_source": self.index.name_source(plan.anchor),
                    "years": sorted(self.index.years(plan.anchor)),
                }
                if plan.anchor is not None
                else None
            ),
        )

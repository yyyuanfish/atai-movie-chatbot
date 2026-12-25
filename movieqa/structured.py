"""Bounded query forms for remakes, release dates, and user ratings."""

from datetime import date
import re

from .recovery import repair_token
from .schema import DDIS, WDT, QueryPlan
from .sparql import film_filter

REMAKES = re.compile(
    r"(?:(?:what|which) (?:are|were) (?:the )?(?:film |movie )?|"
    r"which (?:films|movies) (?:are|were) )remakes of (?P<name>.+)",
    re.I,
)
TOP_RATING = re.compile(
    r"(?:which|what) (?:movie|film)s? directed by (?P<name>.+?) "
    r"(?:has|have|had) (?:the )?(?P<rank>highest|lowest) (?:user |audience )?rating",
    re.I,
)
RELEASE = re.compile(
    r"(?:which|what) (?:movies|films) (?:were |are )?released "
    r"(?P<comparison>after|before|on or after|on or before) (?P<date>\d{4}-\d{2}-\d{2})",
    re.I,
)
RATING_FLOOR = re.compile(
    r"(?:which|what) (?:movies|films) (?:(?:did not|didn[’\x27]t) have (?:a )?"
    r"(?:user |audience )?rating below|(?:have|had) (?:an? )?(?:user |audience )?rating "
    r"(?:of at least|at least|of no less than)) (?P<rating>\d{1,2}(?:\.\d{1,6})?)",
    re.I,
)
QUESTION_WORDS = frozenset({"what", "which"})
DATE_OPERATORS = {
    "after": ">",
    "before": "<",
    "on or after": ">=",
    "on or before": "<=",
}
XSD_DOUBLE = "<http://www.w3.org/2001/XMLSchema#double>"


def structured_query(question, index):
    """Return a plan and fixed SPARQL for a complete recognized question."""
    text = question.strip().removesuffix("?").strip()
    parts = text.split(maxsplit=1)
    if len(parts) == 2:
        # Only repair the opening question word. Names and values stay intact.
        first, rest = parts
        text = f"{repair_token(first.lower(), QUESTION_WORDS, min_length=3)} {rest}"
    for pattern in (REMAKES, TOP_RATING):
        match = pattern.fullmatch(text)
        if match is None:
            continue
        name = match["name"].strip().strip('"\x27“”‘’')
        nodes, score = index.lookup(name)
        if len(nodes) != 1 or score != 100:
            return None
        anchor = next(iter(nodes))
        if pattern is REMAKES:
            if not index.is_film(anchor):
                return None
            plan = QueryPlan(anchor, WDT.P144, inverse=True, movies_only=True)
            where = f"?answer {WDT.P144.n3()} {anchor.n3()} . {film_filter()}"
        else:
            plan = QueryPlan(anchor, DDIS.rating, inverse=True, movies_only=True)
            comparison = ">" if match["rank"].lower() == "highest" else "<"
            where = (
                f"?answer {WDT.P57.n3()} {anchor.n3()} ; {DDIS.rating.n3()} ?rating . "
                f"{film_filter()} FILTER(isNumeric(?rating)) "
                f"FILTER NOT EXISTS {{ ?other {WDT.P57.n3()} {anchor.n3()} ; "
                f'{DDIS.rating.n3()} ?otherRating . {film_filter("?other")} '
                f"FILTER(isNumeric(?otherRating) && ?otherRating {comparison} ?rating) }}"
            )
        return plan, f"SELECT DISTINCT ?answer WHERE {{ {where} }}"

    match = RELEASE.fullmatch(text)
    if match:
        try:
            cutoff = date.fromisoformat(match["date"]).isoformat()
        except ValueError:
            return None
        operator = DATE_OPERATORS[match["comparison"].lower()]
        plan = QueryPlan(None, WDT.P577, movies_only=True)
        # Both xsd:date and xsd:dateTime occur in the graph.
        where = (
            f"?answer {WDT.P577.n3()} ?release . "
            f'FILTER(SUBSTR(STR(?release), 1, 10) {operator} "{cutoff}") {film_filter()}'
        )
        return plan, f"SELECT DISTINCT ?answer WHERE {{ {where} }}"

    match = RATING_FLOOR.fullmatch(text)
    if match and float(match["rating"]) <= 10:
        plan = QueryPlan(None, DDIS.rating, movies_only=True)
        where = (
            f"?answer {DDIS.rating.n3()} ?rating . "
            f'FILTER({XSD_DOUBLE}(?rating) >= {match["rating"]}) {film_filter()}'
        )
        return plan, f"SELECT DISTINCT ?answer WHERE {{ {where} }}"
    return None

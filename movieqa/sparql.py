from __future__ import annotations

from pathlib import Path

from rdflib import Graph, Literal, URIRef
from rdflib.namespace import RDFS
from rdflib.plugins.sparql.parser import parseQuery
from pyparsing import ParseResults
from rdflib.plugins.sparql.parserutils import CompValue

from .schema import DDIS, WD, WDT, QueryPlan


def load_graph(path: str | Path) -> Graph:
    path = Path(path).expanduser().resolve()
    if not path.is_file():
        raise FileNotFoundError(
            f"Film graph not found: {path}. Use --graph /path/to/graph.nt"
        )
    graph = Graph()
    if path.name.endswith(".nt.gz"):
        import gzip

        with gzip.open(path, "rb") as stream:
            graph.parse(source=stream, format="nt")
    else:
        graph.parse(path, format="nt" if path.suffix == ".nt" else None)
    for prefix, ns in (("wd", WD), ("wdt", WDT), ("ddis", DDIS), ("rdfs", RDFS)):
        graph.bind(prefix, ns)
    return graph


def film_filter(variable="?answer") -> str:
    # Include film subclasses. Only infer an untyped film from an explicit director edge.
    return (
        f"FILTER (EXISTS {{ {variable} {WDT.P31.n3()}/{WDT.P279.n3()}* {WD.Q11424.n3()} }} "
        f"|| (NOT EXISTS {{ {variable} {WDT.P31.n3()} ?knownType }} "
        f"&& EXISTS {{ {variable} {WDT.P57.n3()} ?knownDirector }}))"
    )


def compile_query(plan: QueryPlan) -> str:
    prop = plan.property_uri.n3()
    anchor = plan.anchor.n3() if plan.anchor is not None else "?fixedValue"
    triple = (
        f"?answer {prop} {anchor} ." if plan.inverse else f"{anchor} {prop} ?answer ."
    )
    constraints = film_filter() if plan.movies_only else ""
    if plan.people_only:
        constraints += (
            f" FILTER EXISTS {{ ?answer {WDT.P31.n3()}/{WDT.P279.n3()}* {WD.Q5.n3()} }}"
        )
    if plan.year:
        constraints += (
            f" FILTER(STRSTARTS(STR(?fixedValue), {Literal(plan.year).n3()}))"
        )
    if plan.date_comparison and plan.date_value:
        date_operators = {
            "before": "<",
            "after": ">",
            "on_or_before": "<=",
            "on_or_after": ">=",
        }
        operator = date_operators[plan.date_comparison]
        # RDFLib's SPARQL evaluator does not reliably implement xsd:date casts.
        # ISO 8601 date and dateTime lexical forms sort chronologically by their
        # first ten characters, so compare the calendar date directly.
        date_value = Literal(plan.date_value).n3()
        constraints += (
            f" FILTER(SUBSTR(STR(?fixedValue), 1, 10) {operator} {date_value})"
        )
    if plan.numeric_comparison and plan.numeric_value is not None:
        numeric_operators = {"<": "<", "<=": "<=", ">": ">", ">=": ">="}
        operator = numeric_operators[plan.numeric_comparison]
        numeric_value = Literal(
            plan.numeric_value,
            datatype=URIRef("http://www.w3.org/2001/XMLSchema#decimal"),
        ).n3()
        constraints += f" FILTER(xsd:decimal(?fixedValue) {operator} {numeric_value})"
    body = triple + "\n" + constraints
    if plan.order:
        # The release of a film is its earliest recorded release, including when
        # choosing the latest film. A late re-release must not change its rank.
        dated = body + f"\n?answer {WDT.P577.n3()} ?release .\n"
        dated += 'FILTER(REGEX(STR(?release), "^[0-9]{4}(-[0-9]{2}-[0-9]{2})?"))'
        grouped = (
            "SELECT ?answer (MIN(SUBSTR(STR(?release), 1, 10)) AS ?firstRelease) WHERE {\n"
            + dated
            + "\n} GROUP BY ?answer"
        )
        extremum = "MAX" if plan.order == "latest" else "MIN"
        # Use separate variables in the global-extremum subquery. Reusing ?answer
        # can accidentally correlate nested aggregates in RDFLib's evaluator.
        global_group = (
            grouped.replace("?answer", "?candidate")
            .replace("?release", "?candidateRelease")
            .replace("?firstRelease", "?candidateFirst")
        )
        # Keep every tie; LIMIT 1 would silently drop valid answers.
        return (
            "SELECT DISTINCT ?answer WHERE {\n{ "
            + grouped
            + " }\n"
            + "{ SELECT ("
            + extremum
            + "(?candidateFirst) AS ?target) WHERE { { "
            + global_group
            + " } } }\nFILTER(?firstRelease = ?target)\n}"
        )
    projection = (
        "(COUNT(DISTINCT ?answer) AS ?answerCount)"
        if plan.count
        else "DISTINCT ?answer"
    )
    prefix = (
        "PREFIX xsd: <http://www.w3.org/2001/XMLSchema#>\n"
        if plan.date_comparison or plan.numeric_comparison
        else ""
    )
    return prefix + f"SELECT {projection} WHERE {{\n{body}\n}}"


def compile_highest_rating_by_director(director: URIRef) -> str:
    """Return every film tied for the highest graph rating for one director."""
    director_term = director.n3()
    rating = DDIS.rating.n3()
    directed = WDT.P57.n3()
    answer_filter = film_filter("?answer")
    candidate_filter = film_filter("?candidate")
    return (
        "PREFIX xsd: <http://www.w3.org/2001/XMLSchema#>\n"
        "SELECT DISTINCT ?answer WHERE {\n"
        f"  ?answer {directed} {director_term} ; {rating} ?score .\n"
        f"  {answer_filter}\n"
        "  { SELECT (MAX(xsd:decimal(?candidateScore)) AS ?target) WHERE {\n"
        f"      ?candidate {directed} {director_term} ; {rating} ?candidateScore .\n"
        f"      {candidate_filter}\n"
        "  } }\n"
        "  FILTER(xsd:decimal(?score) = ?target)\n"
        "}"
    )


def raw_sparql(graph: Graph, query: str, name) -> str:
    """Retain Evaluation 1 locally, without allowing SERVICE/FROM network access."""
    parsed = parseQuery(query)

    def check(value):
        if isinstance(value, CompValue):
            if value.name in {"ServiceGraphPattern", "DatasetClause"}:
                raise ValueError(
                    "Only queries against the local film graph are supported."
                )
            for child in value.values():
                check(child)
        elif isinstance(value, (list, tuple, ParseResults)):
            for child in value:
                check(child)

    check(parsed)
    result = graph.query(
        query, initNs={"wd": WD, "wdt": WDT, "ddis": DDIS, "rdfs": RDFS}
    )
    if result.type == "ASK":
        return "true" if result.askAnswer else "false"
    if result.type in {"CONSTRUCT", "DESCRIBE"}:
        return result.graph.serialize(format="turtle").strip() or "No results found."
    rows = [
        ", ".join(name(value) for value in row if value is not None) for row in result
    ]
    return "\n".join(rows) if rows else "No results found."

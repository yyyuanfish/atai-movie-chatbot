"""Small, typed graph compositions; no film names or answers are stored here.

Absence queries describe missing records in this graph, not real-world proof
that an event never happened. Every name must resolve before a query executes.
"""

import re
from .schema import WDT, QAResult
from .sparql import film_filter

ROLES = {
    "directed": WDT.P57,
    "written": WDT.P58,
    "produced": WDT.P162,
    "scored": WDT.P86,
    "composed": WDT.P86,
}
MISSING = re.compile(
    r"(?:which|what|list|name)\s+(?:the\s+)?(?:movies|films)\s+"
    r"(?P<role>directed|written|produced|scored|composed)\s+by\s+(?P<name>.+?)\s+"
    r"(?:(?:did\s+not|didn[’\']t|have\s+not|haven[’\']t|never)\s+(?:receive|win|won|received)|"
    r"(?:have|has|with)\s+no|without(?:\s+(?:winning|receiving))?)\s+"
    r"(?:(?:an?|any|recorded)\s+)*(?P<record>awards?|prizes?|nominations?)[?.!]*",
    re.I,
)
REMAKE = re.compile(
    r"(?:who\s+(?P<verb>produced|directed|wrote|composed)|"
    r"(?:who|what)\s+(?:is|are|was|were)\s+(?:the\s+)?"
    r"(?P<role>producer|director|screenwriter|composer|cast|runtime|release date))\s+"
    r"(?:of\s+)?(?:the\s+)?(?P<count>remake|remakes)\s+of\s+"
    r"(?:(?:the\s+)?(?:movie|film)\s+)?(?P<name>.+?)[?.!]*",
    re.I,
)
REMAKE_ROLES = {
    "produced": WDT.P162,
    "producer": WDT.P162,
    "directed": WDT.P57,
    "director": WDT.P57,
    "wrote": WDT.P58,
    "screenwriter": WDT.P58,
    "composed": WDT.P86,
    "composer": WDT.P86,
    "cast": WDT.P161,
    "runtime": WDT.P2047,
    "release date": WDT.P577,
}


def resolve(qa, name, film):
    surface = name.strip().strip('"“”‘’')
    # Surrounding single quotes are optional; internal apostrophes stay intact.
    if surface.startswith("'") and surface.endswith("'"):
        surface = surface[1:-1]
    nodes, _, masked = qa.index.resolve_surface(surface, "entityanchor")
    years = set(re.findall(r"\b(?:18|19|20)\d{2}\b", masked))
    nodes = {
        n
        for n in nodes
        if qa.index.is_film(n) == film and (not years or years <= qa.index.years(n))
    }
    if len(nodes) == 1:
        return next(iter(nodes)), None
    if not nodes:
        return None, QAResult(
            "unknown_entity",
            "I could not identify that name in the movie knowledge graph. Please give its exact name or QID.",
        )
    options = [
        {"id": str(n), "label": qa.index.name(n), "years": sorted(qa.index.years(n))}
        for n in sorted(nodes, key=str)
    ]
    return None, QAResult(
        "ambiguous_entity",
        "Which one do you mean: "
        + " or ".join(
            x["label"]
            + " ("
            + ("/".join(x["years"]) + "; " if x["years"] else "")
            + x["id"].rsplit("/", 1)[-1]
            + ")"
            for x in options
        )
        + "?",
        candidates=options,
    )


def run(qa, question):
    text = question.strip()
    m = MISSING.fullmatch(text)
    if m:
        anchor, error = resolve(qa, m["name"], False)
        if error:
            return error
        role = ROLES[m["role"].lower()]
        record = WDT.P1411 if m["record"].lower().startswith("nomination") else WDT.P166
        query = (
            f"SELECT DISTINCT ?answer WHERE {{ ?answer {role.n3()} {anchor.n3()} . "
            f"{film_filter()} FILTER NOT EXISTS {{ ?answer {record.n3()} ?record }} }}"
        )
        terms = {row.answer for row in qa.graph.query(query)}
        values = sorted({qa.index.name(n) for n in terms}, key=str.casefold)
        noun = "nomination" if record == WDT.P1411 else "award"
        answer = (
            f"In the provided graph, these films have no {noun} recorded: "
            + ", ".join(values)
            + "."
            if values
            else f"I found no matching films without a recorded {noun} in the provided graph."
        )
        return QAResult(
            "ok" if values else "no_answer",
            answer,
            values,
            query,
            str(anchor),
            str(record),
            "compound_missing",
            answer_details=[
                {
                    "id": str(n),
                    "label": qa.index.name(n),
                    "label_source": qa.index.name_source(n),
                }
                for n in sorted(terms, key=str)
            ],
        )
    m = REMAKE.fullmatch(text)
    if not m:
        return None
    anchor, error = resolve(qa, m["name"], True)
    if error:
        return error
    prop = REMAKE_ROLES[(m["verb"] or m["role"]).lower()]
    # P144 also represents adaptations of books. The original and intermediate
    # entity are both required to be films; no guessed remake metadata is used.
    remakes = {n for n in qa.graph.subjects(WDT.P144, anchor) if qa.index.is_film(n)}
    if len(remakes) > 1 and m["count"].lower() == "remake":
        options = [
            {
                "id": str(n),
                "label": qa.index.name(n),
                "years": sorted(qa.index.years(n)),
            }
            for n in sorted(remakes, key=str)
        ]
        return QAResult(
            "ambiguous_entity",
            "I found more than one remake: "
            + ", ".join(
                x["label"]
                + " ("
                + ("/".join(x["years"]) + "; " if x["years"] else "")
                + x["id"].rsplit("/", 1)[-1]
                + ")"
                for x in options
            )
            + ". Which remake do you mean?",
            candidates=options,
        )
    query = (
        f"SELECT DISTINCT ?answer ?remake WHERE {{ ?remake {WDT.P144.n3()} {anchor.n3()} ; "
        f'{prop.n3()} ?answer . {film_filter("?remake")} }}'
    )
    rows = list(qa.graph.query(query))
    terms = {r.answer for r in rows}
    values = sorted({qa.index.name(n) for n in terms}, key=str.casefold)
    details = [
        {
            "id": str(n),
            "label": qa.index.name(n),
            "label_source": qa.index.name_source(n),
        }
        for n in sorted(terms, key=str)
    ]
    if len(remakes) == 1 and values:
        target = next(iter(remakes))
        years = "/".join(sorted(qa.index.years(target)))
        reply = (
            f"For {qa.index.name(target)}"
            + (f" ({years})" if years else "")
            + ", the answer is "
            + ", ".join(values)
            + "."
        )
    elif values:
        reply = (
            "; ".join(
                qa.index.name(n)
                + ": "
                + ", ".join(
                    sorted({qa.index.name(r.answer) for r in rows if r.remake == n})
                )
                for n in sorted(remakes, key=str)
            )
            + "."
        )
    else:
        reply = "I could not find that remake relation and requested fact in the movie knowledge graph."
    return QAResult(
        "ok" if values else "no_answer",
        reply,
        values,
        query,
        str(anchor),
        str(prop),
        "compound_remake",
        answer_details=details,
    )

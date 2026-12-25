"""Graph-derived constraints and short, evidence-based dialogue wording.

No evaluation titles, people or expected answers belong in this module.
"""

import re
from .schema import normalize
from .schema import WDT

CREW = (
    "director",
    "writer",
    "composer",
    "cinematographer",
    "costume",
    "producer",
    "studio",
)
RELAX_KEY = {
    "genre": "genres",
    "country": "countries",
    "language": "languages",
    "award": "awards",
    "nomination": "awards",
}
CORE_GENRES = {
    "action",
    "adventure",
    "animation",
    "animated",
    "comedy",
    "crime",
    "drama",
    "fantasy",
    "horror",
    "mystery",
    "romance",
    "romantic comedy",
    "science fiction",
    "thriller",
    "western",
    "documentary",
    "musical",
    "war",
    "biographical",
}


def person_role(before, after, default):
    patterns = {
        "composer": r"\b(?:scored|score|composed|composer|music|soundtrack)\b",
        "cinematographer": r"\b(?:cinematograph\w*|photograph\w*|shot|filmed)\b",
        "costume": r"\bcostume\w*\b",
        "writer": r"\b(?:writ\w*|written|screenplay)\b",
        "cast": r"\b(?:actor|actress|starring|featuring|with)\b",
        "studio": r"\b(?:studio|production company)\b",
        "producer": r"\bproduc(?:er|ed|ing)\b",
        "director": r"\bdirect\w*\b",
    }
    for context in (before, after):
        hits = [
            (m.end(), role)
            for role, pattern in patterns.items()
            for m in re.finditer(pattern, context)
        ]
        if hits:
            return max(hits)[1]
    return default


def shared_constraints(engine, state):
    """All-seed intersections. Explicit choices override inferred preferences.

    Shared cast is a possible pivot, not a mandatory incidental cameo. Awards
    are relevant to a shared costume connection, including award existence.
    """
    if len(state.liked) < 2:
        return {}
    features = [engine.catalog[n]["features"] for n in state.liked]
    result = {}
    for role in CREW + ("genre", "country", "language"):
        key = RELAX_KEY.get(role, role)
        if key in state.relaxed:
            continue
        if role in state.people and state.people[role]:
            continue
        if role == "genre" and state.genres:
            continue
        if role == "country" and state.countries:
            continue
        if role == "language" and state.languages:
            continue
        values = set.intersection(*(set(f[role]) for f in features))
        if role == "genre":
            # Inferred taste follows directly shared genre annotations first.
            # Ancestors are useful for explicit "action" queries, but turning
            # every inherited tag into a separate preference overconstrains the
            # request (e.g. a mixed subgenre can inherit crime as well as action).
            direct = set.intersection(
                *(set(engine.graph.objects(n, WDT.P136)) for n in state.liked)
            )
            direct = {
                v
                for v in direct
                if re.sub(r" (?:film|movie)$", "", normalize(engine._name(v)))
                in CORE_GENRES
            }
            if direct:
                values = direct
            values = {
                v
                for v in values
                if re.sub(r" (?:film|movie)$", "", normalize(engine._name(v)))
                in CORE_GENRES
            }
        if values:
            result[role] = values
    if "awards" not in state.relaxed and (
        "costume" in result or state.people.get("costume")
    ):
        awards = set.intersection(*(f["award"] | f["nomination"] for f in features))
        costume_awards = {a for a in awards if "costume" in normalize(engine._name(a))}
        if costume_awards:
            result["award_or_nomination"] = costume_awards
        elif all(f["award"] for f in features):
            result["award_exists"] = True
    return result


def matches_shared(engine, node, constraints):
    features = engine.catalog[node]["features"]
    for role, values in constraints.items():
        if role == "award_exists":
            if not features["award"]:
                return False
        elif role == "award_or_nomination":
            if not values.intersection(features["award"] | features["nomination"]):
                return False
        elif not values.issubset(features[role]):
            return False
    return True


def inferred_relaxation(engine, state, constraints):
    """Find a small, viable change to inferred taste before explicit choices.

    A plan is only proposed; the caller must wait for user agreement. Deriving
    missing facets from candidates avoids an exponential series of full ranks.
    """
    plans = set()
    for node in engine.catalog:
        if not engine._fits(node, state):
            continue
        missing = tuple(
            sorted(
                {
                    RELAX_KEY.get(role, "awards" if role.startswith("award") else role)
                    for role, value in constraints.items()
                    if not matches_shared(engine, node, {role: value})
                }
            )
        )
        if not 1 <= len(missing) <= 3:
            continue
        if missing in state.declined_relaxations or any(
            k in state.declined_relaxations for k in missing
        ):
            continue
        plans.add(missing)
    costs = {"studio": 1, "producer": 2, "languages": 3, "countries": 4, "genres": 5}
    from copy import deepcopy

    for plan in sorted(
        plans, key=lambda p: (len(p), sum(costs.get(k, 8) for k in p), p)
    ):
        trial = deepcopy(state)
        for key in plan:
            engine._clear(trial, key)
        if engine._rank(trial):
            labels = {
                "genres": "genre",
                "countries": "country",
                "languages": "language",
                "studio": "production company",
                "cast": "actor",
                "awards": "award",
            }
            label = join_words(labels.get(k, k) for k in plan)
            return (plan[0] if len(plan) == 1 else plan), label + " restriction" + (
                "s" if len(plan) > 1 else ""
            )
    return None


def join_words(values):
    values = list(values)
    if len(values) < 2:
        return "".join(values)
    return ", ".join(values[:-1]) + " and " + values[-1]


def connection_sentence(engine, state, constraints):
    """Describe verified shared credits, grouping roles before writing prose.

    This is a short introduction, not the full constraint set. In particular,
    omitting an incidental credit here never removes it from matches_shared.
    """
    count = len(state.liked)
    group = (
        "both"
        if count == 2
        else "all " + {3: "three", 4: "four", 5: "five"}.get(count, str(count))
    )
    names = lambda nodes: join_words(
        engine._name(v) for v in sorted(nodes, key=lambda v: engine._name(v))
    )
    directors = constraints.get("director", set())
    writers = constraints.get("writer", set())
    if directors:
        # Co-writing is a distinct case: don't repeat the director's name in a
        # second writer clause or claim sole authorship.
        if directors.issubset(writers) and writers - directors:
            return (
                names(directors)
                + " directed "
                + group
                + " and co-wrote them with "
                + names(writers - directors)
                + "."
            )
        roles = [
            r
            for r in ("writer", "director", "producer")
            if directors.issubset(constraints.get(r, set()))
        ]
        actions = {"writer": "wrote", "director": "directed", "producer": "produced"}
        lead = (
            names(directors) + " " + join_words(actions[r] for r in roles) + " " + group
        )
        # A composer/cinematographer carries more useful information than
        # repeating a production company in every first reply.
        for role, phrase in [
            ("composer", "with music by "),
            ("cinematographer", "with cinematography by "),
            ("writer", "with screenplays by "),
            ("costume", "with costumes by "),
        ]:
            others = constraints.get(role, set()) - directors
            if others:
                return lead + ", " + phrase + names(others) + "."
        return lead + "."
    phrases = {
        "writer": "wrote the screenplays for ",
        "composer": "composed the music for ",
        "cinematographer": "shot ",
        "costume": "designed the costumes for ",
        "producer": "produced ",
        "studio": "produced ",
    }
    for role in CREW:
        if constraints.get(role):
            return names(constraints[role]) + " " + phrases[role] + group + "."
    if constraints.get("genre"):
        genres = [
            re.sub(r" (?:film|movie)$", "", engine._name(v))
            for v in sorted(constraints["genre"], key=lambda v: engine._name(v))
        ]
        return "Your picks all fall into " + join_words(genres) + "."
    return ""


def clarification_question(engine, state, constraints, ranked):
    """Choose a useful conversational move, then a short contextual question.

    Do not ask about runtime just because the slot is empty: it must actually
    distinguish available candidates. When there is only one match, confirm the
    inferred taste instead. Track question topics across new requests, so
    rewording a decade question doesn't count as a different question.
    """
    candidates = [engine.catalog[row[4]] for row in ranked]
    years = {f["year"] // 10 for f in candidates if f["year"] is not None}
    runtimes = [max(f["runtimes"]) for f in candidates if f.get("runtimes")]
    options = []
    introduction = connection_sentence(engine, state, constraints)
    crew = {
        v
        for role in CREW
        if role != "studio"
        for v in constraints.get(role, set())
        if engine._name(v) in introduction
    }
    if len(crew) > 1:
        confirm = [
            "Would you like another film they worked on together?",
            "Shall I look for more films with the same people behind them?",
        ]
    elif constraints.get("director") or constraints.get("writer"):
        confirm = [
            "Would you like to explore more from the same filmmaker?",
            "Shall I choose another film by the same filmmaker?",
        ]
    elif constraints.get("composer"):
        confirm = [
            "Would you like another film with music by the same composer?",
            "Shall I keep the same composer for your next film?",
        ]
    elif constraints.get("costume"):
        confirm = [
            "Would you like to see more work by the same costume designer?",
            "Shall I find another film with the same costume designer?",
        ]
    elif constraints.get("cinematographer"):
        confirm = [
            "Would you like another film shot by the same cinematographer?",
            "Shall I keep the same cinematographer for your next film?",
        ]
    elif constraints.get("studio") or constraints.get("producer"):
        confirm = [
            "Would you like me to look for another film from the same production team?",
            "Shall I follow that production connection for your next film?",
        ]
    elif constraints.get("genre"):
        confirm = [
            "Would you like to stay with those genres for your next film?",
            "Shall I use those genres to choose something else for you?",
        ]
    else:
        confirm = [
            "Shall I use these similarities to choose your next film?",
            "Would you like me to find something with those similarities?",
        ]
    if state.year_min is None and state.year_max is None and len(years) > 1:
        options.append(
            (
                "year",
                [
                    "Is there a decade you would like to explore?",
                    "Any particular era for your next film, or shall I choose?",
                ],
            )
        )
    genre_sets = {frozenset(f["features"]["genre"]) for f in candidates}
    if not state.genres and not constraints.get("genre") and len(genre_sets) > 1:
        options.append(
            (
                "genre",
                [
                    "What genre are you in the mood for this time?",
                    "Is there a kind of film you would especially like to watch?",
                ],
            )
        )
    if (
        state.runtime_max is None
        and state.runtime_min is None
        and len(runtimes) > 1
        and max(runtimes) - min(runtimes) >= 20
    ):
        options.append(
            (
                "runtime",
                [
                    "How long a film do you have time for?",
                    "Do you have a running-time limit for tonight?",
                ],
            )
        )
    options.append(("confirm", confirm))
    patterns = {
        "year": r"\b(?:decade|era|release year)\b",
        "genre": r"\b(?:what genre|what kind|kind of film)\b",
        "runtime": r"\b(?:how long|how much time|running.time|length fine)\b",
        "confirm": r"\b(?:same filmmaker|same people|worked on together|same composer|same costume designer|same cinematographer|those genres|these similarities|those similarities)\b",
    }
    # The intro can mention a genre or composer too; classify only the question.
    history = [old.rsplit(". ", 1)[-1] for old in state.question_history]

    def last_used(kind):
        return max(
            (i for i, q in enumerate(history) if re.search(patterns[kind], q, re.I)),
            default=-1,
        )

    kind, wordings = min(options, key=lambda option: last_used(option[0]))
    counts = [sum(q in old for old in state.question_history) for q in wordings]
    return wordings[min(range(len(wordings)), key=lambda i: counts[i])]


def natural_reason(detail):
    detail = re.sub(
        r"^(directed by|written by|featuring|produced by|music by|cinematography by|costume design by): ",
        r"\1 ",
        detail,
    )
    detail = re.sub(r"^genre: (.*)", r"a \1 film", detail)
    detail = detail.replace(" film film", " film")
    detail = detail.replace("a animation film", "an animated film").replace(
        "a animated film", "an animated film"
    )
    detail = re.sub(r"^music by ", "with music by ", detail)
    detail = re.sub(r"^cinematography by ", "with cinematography by ", detail)
    detail = re.sub(r"^costume design by ", "with costumes by ", detail)
    detail = re.sub(r"^country: ", "from ", detail)
    detail = re.sub(
        r"^from (United States(?: of America)?|United Kingdom)$", r"from the \1", detail
    )
    detail = re.sub(r"^language: ", "in ", detail)
    detail = re.sub(r"^runtime \([^)]*\): ", "", detail)
    return detail


def render_recommendations(items, state):
    lines = []
    for item in items:
        title = item["title"] + (f" ({item['year']})" if item["year"] else "")
        reasons = [natural_reason(x) for x in item["reasons"]]
        # Keep runtime visible when requested, while avoiding long property lists.
        director = next(
            (x[len("directed by ") :] for x in reasons if x.startswith("directed by ")),
            None,
        )
        if director and "written by " + director in reasons:
            reasons = [
                x
                for x in reasons
                if x not in ("directed by " + director, "written by " + director)
            ]
            reasons.insert(0, "written and directed by " + director)
        useful = reasons[:2]
        runtime = next(
            (x for x in reasons if re.fullmatch(r"[\d./ ]+ minutes", x)), None
        )
        if runtime and runtime not in useful:
            useful.append(runtime)
        lines.append(title + (" — " + join_words(useful) if useful else ""))
    if len(lines) == 1:
        return "Try " + lines[0] + "."
    return "You might enjoy:\n" + "\n".join("- " + line + "." for line in lines)

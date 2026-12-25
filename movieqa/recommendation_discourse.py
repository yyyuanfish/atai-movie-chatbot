"""Resolve feedback scope and references before applying preference changes."""

import re
from .schema import normalize
from .preference_rules import unseen_feedback

ROLE_NAMES = {
    "cast": "actor",
    "director": "director",
    "writer": "writer",
    "composer": "composer",
    "cinematographer": "cinematographer",
    "costume": "costume designer",
    "producer": "producer",
    "studio": "studio",
}
PRAISE = re.compile(
    r"\b(?:he|she|they) (?:is|are|sounds?) (?:really |very |pretty )?(?:good|great|fine|excellent)\b|\bi (?:really )?(?:like|love) (?:him|her)\b"
)
YES = re.compile(
    r"(?:yes|yeah|yep|sure|correct|right|exactly|that s right|that is right)(?: please| all(?: of them)?| i (?:have )?(?:seen|watched) (?:them )?all)*"
)


def person_context(s, update=None):
    pairs = [(r, n) for r, ns in (update or {}).get("people", {}).items() for n in ns]
    if not pairs:
        pairs = [(r, n) for r, ns in s.people.items() for n in ns]
    if len({n for _, n in pairs}) == 1:
        return pairs[0]
    if not pairs:
        return s.referent
    return None


def _title_question(engine, s, films):
    titles = ", ".join(engine._title(n) for n in sorted(films, key=str))
    return engine._ask(
        s,
        f"For {titles}, did you enjoy it, have you already seen it, or mean someone who worked on it?",
        dialogue={"kind": "title_intent", "films": set(films)},
    )


def resolve_feedback(engine, s, message, u):
    """Return a clarification, or update only explicitly resolved feedback slots."""
    text = normalize(message)
    praise = bool(PRAISE.search(text))
    films = u["liked"] | u["seen"] | u["disliked"]
    feedback_text = text
    for n in sorted(films, key=lambda n: len(engine._title(n)), reverse=True):
        title = normalize(engine._title(n))
        feedback_text = re.sub(
            r"\b" + re.escape(title) + r"\b", "film title", feedback_text
        )
    # "I watched X and Y and liked them" describes the named seeds. Only an
    # explicit universal quantifier establishes an all-watched claim. Ignore
    # such words inside resolved movie titles (e.g. "All That Heaven Allows").
    watched = bool(
        re.search(
            r"\b(?:seen|watched|finished)\b.*\b(?:all|every|entire|whole)\b|\ball (?:of )?(?:these|those|them)\b.*\b(?:seen|watched)\b",
            feedback_text,
        )
    )
    # A model boolean alone cannot turn praise or ordinary confirmation into
    # a claim that a filmography has been watched.
    u["watched_all"] = (
        watched
        and not unseen_feedback(text)
        and not bool(
            re.search(
                r"\b(?:not all|only some|just some|except|but (?:the|one|first|second|third))\b",
                text,
            )
        )
    )
    d = s.dialogue or {}
    kind = d.get("kind")
    explicit_sentiment = bool(
        re.search(
            r"\b(?:like|liked|love|loved|enjoy|enjoyed|seen|watched|saw|dislike|disliked|hated)\b",
            text,
        )
    )

    if kind == "title_version":
        if films:
            return _title_question(engine, s, films)
        if u["ambiguous"]:
            return None
    elif kind == "title_intent":
        target = d["films"]
        role = next(
            (
                r
                for word, r in [
                    ("actor", "cast"),
                    ("actress", "cast"),
                    ("cast", "cast"),
                    ("director", "director"),
                    ("composer", "composer"),
                    ("cinematographer", "cinematographer"),
                    ("writer", "writer"),
                    ("costume", "costume"),
                ]
                if re.search(r"\b" + word + r"\b", text)
            ),
            None,
        )
        if role:
            people = set().union(*(engine.catalog[n]["features"][role] for n in target))
            if not people:
                return engine._ask(
                    s,
                    f"I do not have a verified {ROLE_NAMES[role]} credit for that title. Could you give the person’s name?",
                    dialogue={"kind": "person"},
                )
            names = ", ".join(engine._name(n) for n in sorted(people, key=engine._name))
            if len(people) == 1:
                person = (role, next(iter(people)))
                return engine._ask(
                    s,
                    f"Do you mean {names}, the {ROLE_NAMES[role]}?",
                    dialogue={"kind": "person", "person": person},
                )
            return engine._ask(
                s,
                f"The recorded {ROLE_NAMES[role]} credits include {names}. Which person do you mean?",
                dialogue={"kind": "person", "role": role},
            )
        if explicit_sentiment and not u["people"]:
            sentiment = (
                "unseen"
                if unseen_feedback(text)
                else (
                    "disliked"
                    if re.search(
                        r"\b(?:dislike|disliked|hate|hated|didn t like|did not like|don t like|do not like)\b",
                        text,
                    )
                    else (
                        "liked"
                        if re.search(
                            r"\b(?:like|liked|love|loved|enjoy|enjoyed)\b", text
                        )
                        else "seen"
                    )
                )
            )
            for key in ("liked", "seen", "disliked", "unseen"):
                u[key].difference_update(target)
            u[sentiment].update(target)
            s.dialogue = None
        elif u["people"]:
            s.dialogue = None
        else:
            return _title_question(engine, s, target)

    elif kind == "person":
        if u["ambiguous"] and not explicit_sentiment:
            s.dialogue = {"kind": "title_version"}
            return None
        if films and not explicit_sentiment and not u["people"]:
            return _title_question(engine, s, films)
        if u["people"]:
            role = d.get("role")
            if role:
                named = set().union(*u["people"].values())
                supported = {n for n in named if engine.inverse[(role, n)]}
                if supported:
                    u["people"] = {role: supported}
            s.dialogue = None
        elif d.get("person") and (YES.fullmatch(text) or praise):
            role, node = d["person"]
            u["people"][role] = {node}
            s.referent = (role, node)
            u["accept_focus"] = False
            s.dialogue = None
        elif re.search(r"^(?:no|not|someone else|another)\b", text):
            return engine._ask(
                s,
                "Which actor or filmmaker would you like to explore? You can give their name.",
                dialogue={"kind": "person"},
            )
        elif not films and not explicit_sentiment:
            name = engine._name(d["person"][1]) if d.get("person") else None
            return engine._ask(
                s,
                (
                    f"Did you mean {name}? Please confirm or give another name."
                    if name
                    else "Which actor or filmmaker do you mean? Please give their name."
                ),
                dialogue=d,
            )

    elif kind == "watched_scope":
        if praise:
            return engine._ask(
                s,
                f'For {d["label"]}, have you seen all of them, or only some?',
                dialogue=d,
            )
        confirmed = bool(
            YES.fullmatch(text)
            or re.fullmatch(
                r"(?:i (?:mean|have seen|have watched) )?all(?: of them)?", text
            )
            or (
                u["watched_all"]
                and not films
                and not u["people"]
                and not any(k in u for k in ("year_min", "year_max"))
            )
        )
        if confirmed:
            u["seen"].update(d["films"])
            u["watched_all"] = True
            u["watched_films"] = set(d["films"])
            u["accept_focus"] = False
            s.dialogue = None
        elif films:
            if not explicit_sentiment:
                u["seen"].update(u["liked"])
                u["liked"].clear()
            u["watched_all"] = False
            s.dialogue = None
        elif re.search(
            r"^(?:no|nope|not|only some|just some)\b|\b(?:not all|only some|just some)\b",
            text,
        ):
            return engine._ask(
                s,
                "Which films have you already seen? Name a few so I can avoid them.",
                dialogue={"kind": "watched_titles"},
            )
        elif not (
            u["people"]
            or u["genres"]
            or u["relax"]
            or any(
                k in u for k in ("year_min", "year_max", "runtime_min", "runtime_max")
            )
        ):
            return engine._ask(
                s, f'Do you mean you have seen all {d["label"]}?', dialogue=d
            )
        else:
            s.dialogue = None

    elif kind == "watched_titles":
        if films:
            if not explicit_sentiment:
                u["seen"].update(u["liked"])
                u["liked"].clear()
            u["watched_all"] = False
            s.dialogue = None
        elif watched:
            return engine._ask(
                s,
                "Could you name a film you have already seen, so I know which titles to avoid?",
                dialogue=d,
            )
        else:
            s.dialogue = None

    # An explicit whole-filmography claim is broader than the last displayed
    # batch, and applies equally to any graph-supported filmmaking role.
    whole = bool(
        watched
        and (
            re.search(
                r"\b(?:entire|whole) (?:filmography|body of work)|\b(?:all|every)\b.*\b(?:his|her|their)\b.*\b(?:films?|movies?|work)\b|\bevery (?:film|movie)\b.*\b(?:he|she|they)\b|\b(?:all|every) (?:films?|movies?) by (?:that|this|the) (?:director|composer|filmmaker|writer)\b",
                text,
            )
            or (
                u["people"]
                and re.search(r"\b(?:all|every)\b.*\b(?:films?|movies?|work)\b", text)
            )
        )
    )
    person = person_context(s, u)
    if whole and u["watched_all"]:
        if not person:
            return engine._ask(
                s,
                "Whose films have you seen? Please give the actor or filmmaker’s name.",
                dialogue={"kind": "person"},
            )
        role, node = person
        scope = set(engine.inverse[(role, node)])
        # Only an explicitly stated interval narrows a whole-filmography claim.
        for key, compare in [
            ("year_min", lambda y, b: y >= b),
            ("year_max", lambda y, b: y <= b),
        ]:
            if key in u:
                scope = {
                    n
                    for n in scope
                    if engine.catalog[n]["year"] is not None
                    and compare(engine.catalog[n]["year"], u[key])
                }
        u["seen"].update(scope)
        u["watched_films"] = scope

    if u["watched_all"] and not s.last and "watched_films" not in u and not films:
        if person or s.liked:
            label = (
                ("films involving " + engine._name(person[1]))
                if person
                else "films matching those shared connections"
            )
            if s.year_min is not None and s.year_max is not None:
                label += f" from {s.year_min}–{s.year_max}"
            elif s.year_min is not None:
                label += f" from {s.year_min} onward"
            elif s.year_max is not None:
                label += f" released by {s.year_max}"
            label += " that match your current preferences"
            scope = {row[4] for row in engine._rank(s)}
            return engine._ask(
                s,
                f"Do you mean you have seen all {label}?",
                dialogue={"kind": "watched_scope", "films": scope, "label": label},
            )
        return engine._ask(
            s,
            "Which films have you already seen? Name a few so I can avoid them.",
            dialogue={"kind": "watched_titles"},
        )

    if (
        praise
        and not (s.focus and s.focus[0] in ROLE_NAMES)
        and not (kind == "person" and s.dialogue is None)
    ):
        if person:
            role, node = person
            return engine._ask(
                s,
                f"Do you mean {engine._name(node)}, the {ROLE_NAMES[role]}?",
                dialogue={"kind": "person", "person": person},
            )
        return engine._ask(
            s,
            "Which actor or filmmaker do you mean? Please give their name so I can keep the right connection.",
            dialogue={"kind": "person"},
        )
    return None

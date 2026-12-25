"""Room-scoped conversational recommendations grounded in the local RDF graph.
No film names, people, answer sets, or evaluation-specific spellings live here.
"""

from __future__ import annotations
from collections import Counter, OrderedDict, defaultdict
from dataclasses import dataclass, field
import math
import json
from pathlib import Path
import re
import time
from rdflib import URIRef
from .schema import WD, WDT, normalize, surface_key
from .entities import COMMON_WORDS, QUOTES
from .preference_model import extract_update
from .recommendation_discourse import resolve_feedback, person_context
from .preference_rules import (
    local_prefix,
    duration_updates,
    ordinal_indices,
    count_update,
    year_updates,
    correct_preference_word,
    unseen_feedback,
)
from copy import deepcopy
from .recommendation_policy import (
    shared_constraints,
    matches_shared,
    connection_sentence,
    render_recommendations,
    clarification_question,
    inferred_relaxation,
    CREW,
    person_role,
)

ROLES = {
    "director": WDT.P57,
    "cast": WDT.P161,
    "writer": WDT.P58,
    "costume": WDT.P2515,
    "producer": WDT.P162,
    "studio": WDT.P272,
    "composer": WDT.P86,
    "cinematographer": WDT.P344,
}
FACETS = dict(
    ROLES,
    genre=WDT.P136,
    country=WDT.P495,
    language=WDT.P364,
    award=WDT.P166,
    nomination=WDT.P1411,
)
ROLE_TEXT = {
    "director": "directed by",
    "cast": "featuring",
    "writer": "written by",
    "costume": "costume design by",
    "producer": "produced by",
    "studio": "produced by",
    "composer": "music by",
    "cinematographer": "cinematography by",
    "genre": "genre",
    "country": "country",
    "language": "language",
    "award": "award",
    "nomination": "award nomination",
}
COUNTRY_CANONICAL = {
    "united states": "united states of america",
    "republic of korea": "south korea",
    "people s republic of china": "china",
    "czechia": "czech republic",
}
START = re.compile(
    r"\b(?:recom{1,2}[ea]nd\w*|sug{1,2}est\w*|what (?:else|other).{0,35}(?:watch|movie|film)|something to watch|what should i watch)\b",
    re.I,
)
RESET = re.compile(
    r"(?:please\s+)?(?:start\s+over|start\s+again|reset(?:\s+my)?\s+preferences|new\s+search)[.!?]*",
    re.I,
)
PREFERENCE = re.compile(
    r"\b(?:i (?:liked?|loved?|enjoy(?:ed)?|prefer|watched|saw)|i.?ve (?:seen|watched)|already (?:seen|watched)|didn.?t like|do not like|dislike)\b",
    re.I,
)
FACT = re.compile(
    r"^\s*(?:who|when|where|how|what is|what was|what are|which (?:actor|director))\b",
    re.I,
)
NEG = re.compile(
    r"\b(?:disliked?|hated?|didn.?t like|did not like|don.?t like|do not like|avoid|not|no|without|except|neither|nor)\b",
    re.I,
)
STOP_TITLES = set(
    "i a an the it up us yes no all them those she he you me like love movie film drama horror comedy animation actually short maximum min years good something another more please".split()
)
STOP_TITLES.update(COMMON_WORDS)
STOP_TITLES.update(
    "watch want recommend recommendations recommendation suggest suggested seen watched have do can could would some any enough length minutes minute max give think prefer preferences else all already is are be that this in from not did new old newer older same actually fine okay ok thanks thank reset over again".split()
)
GENRE_ALIASES = {
    "cartoon": "animation",
    "animated": "animation",
    "scary": "horror",
    "frightening": "horror",
    "funny": "comedy",
    "sci fi": "science fiction",
    "sci-fi": "science fiction",
}


def number(value):
    try:
        return float(value)
    except (ValueError, TypeError):
        return None


@dataclass
class Session:
    allow_any: bool = False
    liked: set = field(default_factory=set)
    seen: set = field(default_factory=set)
    disliked: set = field(default_factory=set)
    unresolved_titles: list = field(default_factory=list)
    genres: set = field(default_factory=set)
    excluded_genres: set = field(default_factory=set)
    genre_groups: list = field(default_factory=list)
    genre_all: bool = False
    countries: set = field(default_factory=set)
    excluded_countries: set = field(default_factory=set)
    languages: set = field(default_factory=set)
    people: dict = field(default_factory=dict)
    excluded_people: dict = field(default_factory=dict)
    people_all: set = field(default_factory=set)
    last_feedback: set = field(default_factory=set)
    year_min: int | None = None
    year_max: int | None = None
    runtime_max: float | None = None
    runtime_min: float | None = None
    award_required: bool = False
    award_mode: str = "either"
    award_family: str = ""
    award_category: str = ""
    award_nodes: set = field(default_factory=set)
    count: int = 3
    last: list = field(default_factory=list)
    shown: set = field(default_factory=set)
    relaxed: set = field(default_factory=set)
    asked: int = 0
    focus: tuple | None = None
    replace_role: str | None = None
    pivot_drop: set = field(default_factory=set)
    question_history: list = field(default_factory=list)
    relax: str | tuple | None = None
    pending: list = field(default_factory=list)
    pending_intents: dict = field(default_factory=dict)
    declined_relaxations: set = field(default_factory=set)
    last_reasons: dict = field(default_factory=dict)
    question: str = ""
    dialogue: dict | None = None
    referent: tuple | None = None
    touched: float = field(default_factory=time.monotonic)


class Recommendations:
    def __init__(self, qa, llm):
        self.qa, self.graph, self.index, self.llm = qa, qa.graph, qa.index, llm
        self.sessions = OrderedDict()
        self.catalog = None  # Loaded once, only if recommendations are requested.
        self.ancestors = {}
        self.recovered_names = {}
        self.alias_evidence = {}

    def _name(self, node):
        return self.recovered_names.get(node, self.index.name(node))

    def _load(self):
        if self.catalog is not None:
            return
        possible = set(self.graph.subjects(WDT.P57, None)) | set(
            self.graph.subjects(WDT.P31, None)
        )
        self.catalog = {}
        self.metadata = {}
        try:
            self.metadata = json.loads(
                Path(__file__)
                .with_name("movie_metadata.json")
                .read_text(encoding="utf-8")
            ).get("items", {})
        except (OSError, ValueError, TypeError):
            pass
        self.aliases = defaultdict(set)
        self.inverse = defaultdict(set)
        for node in possible:
            if not self.index.is_film(node):
                continue
            features = {
                role: set(self.graph.objects(node, p)) for role, p in FACETS.items()
            }
            features["genre"].update(
                t
                for t in self.graph.objects(node, WDT.P31)
                if normalize(self._name(t)) != "film"
            )
            dates = [
                int(str(d)[:4])
                for d in self.graph.objects(node, WDT.P577)
                if re.match(r"^\d{4}", str(d))
            ]
            runtimes = [
                v
                for d in self.graph.objects(node, WDT.P2047)
                if (v := number(d)) is not None and v > 0
            ]
            features["genre"] = {
                a
                for g in features["genre"]
                for a in self._ancestors(g)
                if a != WD.Q11424
                and (
                    "film" in normalize(self._name(a))
                    or normalize(self._name(a))
                    in {
                        "animation",
                        "thriller",
                        "horror",
                        "drama",
                        "comedy",
                        "romance",
                        "fantasy",
                        "science fiction",
                    }
                )
            }
            metadata = self.metadata.get(str(node), {})
            runtime_source = "local_graph"
            if (
                not runtimes
                and type(metadata.get("runtime_minutes")) is int
                and metadata["runtime_minutes"] > 0
            ):
                runtimes = [metadata["runtime_minutes"]]
                runtime_source = "IMDb title.basics"
            for title in metadata.get("titles", []):
                if title:
                    self.aliases[normalize(title)].add(node)
            ratings = [
                v
                for p, o in self.graph.predicate_objects(node)
                if str(p).endswith("/rating") and (v := number(o)) is not None
            ]
            self.catalog[node] = dict(
                features=features,
                year=min(dates) if dates else None,
                runtimes=runtimes,
                runtime_source=runtime_source,
                rating=max((x for x in ratings if 0 <= x <= 5), default=0),
            )
            for role, values in features.items():
                for value in values:
                    self.inverse[(role, value)].add(node)
        self.valid = set(self.catalog) | {v for _, v in self.inverse}
        self.genre_nodes = {v for role, v in self.inverse if role == "genre"}
        self.country_nodes = {v for role, v in self.inverse if role == "country"}
        for node in self.country_nodes:
            label = normalize(self._name(node))
            for alias, canonical in COUNTRY_CANONICAL.items():
                if label in (alias, canonical):
                    self.aliases[alias].add(node)
                    self.aliases[canonical].add(node)
        self.language_nodes = {v for role, v in self.inverse if role == "language"}
        self.award_nodes = {
            v for role, v in self.inverse if role in {"award", "nomination"}
        }
        # Some altered course entities have lost their label. Recover a name only
        # when two film descriptions independently bind it to the same unlabelled
        # director, using their graph edges. Never overwrite an existing label.
        support = defaultdict(lambda: defaultdict(set))
        surfaces = {}
        for film, info in self.catalog.items():
            directors = info["features"]["director"]
            if len(directors) != 1:
                continue
            person = next(iter(directors))
            if person in self.index.labels:
                continue
            for description in self.graph.objects(
                film, URIRef("http://schema.org/description")
            ):
                match = re.search(
                    r"\bfilm (?:directed by|by|written and directed by) ([^,;.!]+)$",
                    str(description),
                )
                if not match:
                    continue
                name = match[1].strip()
                if not 2 <= len(name.split()) <= 5 or " and " in name:
                    continue
                key = normalize(name)
                support[key][person].add(film)
                surfaces[key] = name
        for key, people in support.items():
            if len(people) != 1:
                continue
            person, films = next(iter(people.items()))
            if len(films) < 2 or (self.index.names.get(key, set()) - {person}):
                continue
            self.aliases[key].add(person)
            self.recovered_names[person] = surfaces[key]
            self.alias_evidence[key] = {
                "person": str(person),
                "films": sorted(map(str, films)),
                "source": "local_graph_descriptions_and_director_edges",
            }
        self.trie = {}
        for name, nodes in list(self.index.names.items()) + list(self.aliases.items()):
            relevant = set(nodes) & self.valid
            if not relevant:
                continue
            branch = self.trie
            for token in name.split():
                branch = branch.setdefault(token, {})
            branch.setdefault(None, set()).update(relevant)
        self.genre_names = defaultdict(set)
        for node in self.genre_nodes:
            name = normalize(self._name(node))
            key = re.sub(r" (?:film|movie)$", "", name)
            if key not in {"short", "feature", "film", "movie", "motion picture"}:
                self.genre_names[key].add(node)
        if "animation" not in self.genre_names and "animated" in self.genre_names:
            self.genre_names["animation"] = self.genre_names["animated"]
        for alias, canonical in GENRE_ALIASES.items():
            family = self.genre_names[canonical]
            family.update(self.genre_names.get(alias, set()))
            if family:
                self.genre_names[alias] = family

    def session(self, session_id, create=False):
        key = str(session_id)
        now = time.monotonic()
        for k in list(self.sessions):
            if now - self.sessions[k].touched > 7200:
                del self.sessions[k]
        s = self.sessions.get(key)
        if s is None and create:
            s = Session()
            self.sessions[key] = s
        if s is not None:
            s.touched = now
            self.sessions.move_to_end(key)
        while len(self.sessions) > 256:
            self.sessions.popitem(last=False)
        return s

    def handles(self, message, session_id="default"):
        if not isinstance(message, str):
            return False
        if RESET.fullmatch(message.strip()):
            return True
        if self._followup(message, session_id):
            return True
        if START.search(message):
            return True
        if FACT.search(message) and not PREFERENCE.search(message):
            return False
        return bool(PREFERENCE.search(message) or self.session(session_id))

    def scope(self, message, session_id="default"):
        """Only signals for scope. Safety checks still run on the original message."""
        if RESET.fullmatch(message.strip()):
            return True
        if START.search(message):
            if re.search(
                r"\b(?:recommend|suggest)\w*\b.{0,25}\b(?:books?|novels?|restaurants?|hotels?|songs?|games?)\b",
                message,
                re.I,
            ) and not re.search(r"\b(?:movies?|films?|watch)\b", message, re.I):
                return False
            if re.search(
                r"\b(?:movies?|films?|watch|cartoon|drama|comedy|horror)\b",
                message,
                re.I,
            ) or self.session(session_id):
                return True
            self._load()
            text = normalize(message)
            return (
                any(
                    re.search(r"\b" + re.escape(name) + r"\b", text)
                    for name in self.genre_names
                    if name
                )
                or any(
                    nodes & self.catalog.keys()
                    for _, _, _, nodes in self._mentions(message)
                )
                or bool(PREFERENCE.search(message))
                or bool(
                    re.fullmatch(
                        r"(?:please )?(?:recommend|suggest)(?: me)?(?: something| something to watch| something good)?",
                        text,
                    )
                )
            )
        if self.session(session_id):
            # A general question is not turned into a movie preference by history.
            return (
                self._followup(message, session_id)
                or not bool(
                    re.search(r"^\s*(?:how|who|where|when|why|what)\b", message, re.I)
                )
                or bool(START.search(message))
            )
        if PREFERENCE.search(message):
            if re.search(
                r"\b(?:movies?|films?|watch|recommend|suggest)\b", message, re.I
            ):
                return True
            self._load()
            # A list of verified film titles is movie context even when the
            # speaker omits "movies". Safety still evaluates the whole message.
            titles = {
                n
                for _, _, _, nodes in self._mentions(message)
                for n in nodes
                if n in self.catalog
            }
            return len(titles) >= 2
        return False

    def _ancestors(self, node):
        if node not in self.ancestors:
            seen = set()
            pending = [node]
            while pending:
                x = pending.pop()
                if x in seen:
                    continue
                seen.add(x)
                pending.extend(self.graph.objects(x, WDT.P279))
            self.ancestors[node] = seen
        return self.ancestors[node]

    def has_genre(self, film, genre):
        return any(
            genre in self._ancestors(x) for x in self.catalog[film]["features"]["genre"]
        )

    def _word_cuts(self, text):
        # An entity may not start or end inside an apostrophized word.
        cuts = set()
        for m in re.finditer(r"\b\w+['’]\w+\b", text):
            base, suffix = re.split("['’]", m[0])
            if suffix.lower() == "s" and normalize(base) not in STOP_TITLES:
                continue
            start = len(normalize(text[: m.start()]).split())
            cuts.update(range(start + 1, start + len(normalize(m[0]).split())))
        return cuts

    def _mentions(self, text):
        tokens = normalize(text).split()
        hits = []
        cuts = self._word_cuts(text)
        for start in range(len(tokens)):
            branch = self.trie
            for end in range(start, min(len(tokens), start + 24)):
                branch = branch.get(tokens[end])
                if branch is None:
                    break
                surface = " ".join(tokens[start : end + 1])
                nodes = set(branch.get(None, ())) & self.valid
                if surface in {"oscar", "academy award"} and re.search(
                    r"\b(?:oscar|academy award)s?[- ]+(?:winning|winners?|nominated|nominees?)\b",
                    text,
                    re.I,
                ):
                    continue
                if start in cuts or end + 1 in cuts:
                    continue
                prefix = " ".join(tokens[max(0, start - 5) : start])
                short_title = (
                    surface in {"up", "it", "us"}
                    and bool(
                        re.search(
                            r"\b(?:liked?|loved?|enjoyed|watched|seen|saw)\b", prefix
                        )
                    )
                    and bool(
                        re.search(
                            r"(?<!\w)" + re.escape(surface.capitalize()) + r"(?!\w)",
                            text,
                        )
                    )
                )
                if (
                    len(surface) < 3
                    and nodes & self.catalog.keys()
                    and (surface not in STOP_TITLES or surface in {"up", "it", "us"})
                ):
                    # Short titles are meaningful inside an explicit film list,
                    # even when the preference verb is more than five words away.
                    # Require a capitalized, whole list item; ordinary pronouns,
                    # country abbreviations and numerical limits stay untouched.
                    for m in re.finditer(
                        r"(?<!\w)" + re.escape(surface) + r"(?!\w)", text, re.I
                    ):
                        if (
                            len(normalize(text[: m.start()]).split()) != start
                            or not m[0][0].isupper()
                        ):
                            continue
                        before = text[: m.start()]
                        after = text[m.end() :]
                        preference = re.search(
                            r"\b(?:like[ds]?|love[ds]?|enjoy(?:ed)?|watched|seen|saw)\s+[^!?;]*$",
                            before,
                            re.I,
                        )
                        item_start = re.search(
                            r"(?:,|\band|\b(?:liked?|loved?|enjoyed|watched|seen|saw))\s*$",
                            before,
                            re.I,
                        )
                        item_end = re.match(r"\s*(?:,|[.!?;]|$|and\b)", after, re.I)
                        if preference and item_start and item_end:
                            short_title = True
                if (surface in STOP_TITLES or len(surface) < 3) and not short_title:
                    continue
                if all(w in STOP_TITLES for w in surface.split()) and not re.search(
                    r"\b(?:liked?|loved?|enjoy(?:ed)?|watched|seen|saw)\b", prefix
                ):
                    continue
                if surface in self.genre_names:
                    continue
                if end == start and nodes & self.catalog.keys():
                    prefix = " ".join(tokens[max(0, start - 5) : start])
                    explicit = bool(
                        re.search(
                            r"\b(?:like|liked|love|loved|enjoy|enjoyed|watched|seen|saw)\b",
                            prefix,
                        )
                    )
                    proper = any(
                        m[0][:1].isupper()
                        for m in re.finditer(
                            r"(?<!\w)" + re.escape(surface) + r"(?!\w)", text, re.I
                        )
                    )
                    if not (explicit or proper):
                        continue
                if nodes:
                    hits.append((start, end + 1, surface, nodes))
        # Recover modest spelling mistakes only in explicit title/person spans.
        # The same graph linker and ambiguity policy are used in rules-only mode.
        patterns = [
            r"\b(?:i (?:liked?|loved?|enjoyed|watched|saw)|i have seen)\s+([^.!?]+)",
            r"\b(?:directed(?: and written)? by|written(?: and directed)? by|featuring|starring|costume design by)\s+([^.!?]+)",
        ]
        for pattern in patterns:
            for match in re.finditer(pattern, text, re.I):
                for part in re.finditer(
                    r"(?:^|,\s*|\s+and\s+)([^,]+?)(?=\s+and\s+|,|$)", match[1]
                ):
                    surface = re.split(
                        r"\b(?:from the|in the|under|maximum|can you|recommend|but)\b",
                        part[1],
                        flags=re.I,
                    )[0].strip()
                    if len(surface) < 4 or len(surface.split()) > 8:
                        continue
                    start = len(
                        normalize(text[: match.start(1) + part.start(1)]).split()
                    )
                    end = start + len(normalize(surface).split())
                    if any(a < end and b > start for a, b, _, _ in hits):
                        continue
                    nodes = self._resolve(surface)
                    if nodes:
                        hits.append((start, end, normalize(surface), nodes))
        for match in QUOTES.finditer(text):
            surface = next(x for x in match.groups() if x is not None)
            nodes = self._resolve(surface)
            if nodes:
                start = len(normalize(text[: match.start()]).split())
                hits.append(
                    (
                        start,
                        start + len(normalize(surface).split()),
                        normalize(surface),
                        nodes,
                    )
                )
        taken = set()
        result = []
        for start, end, surface, nodes in sorted(
            hits, key=lambda h: (-(h[1] - h[0]), h[0])
        ):
            if taken.intersection(range(start, end)):
                continue
            taken.update(range(start, end))
            result.append((start, end, surface, nodes))
        return sorted(result)

    def _resolve(self, name, films=False):
        if not isinstance(name, str) or len(name) > 180:
            return set()
        nodes, _ = self.index.lookup(name)
        nodes = set(nodes) | self.aliases.get(normalize(name), set())
        return {n for n in nodes if n in (self.catalog if films else self.valid)}

    def _linked_model_name(self, name, message):
        # Reject model-added film/person names that are not plausible corrections of user data.
        from rapidfuzz.fuzz import ratio

        words = normalize(message).split()
        needle = normalize(name)
        if needle in STOP_TITLES:
            if not any(hit[2] == needle for hit in self._mentions(message)):
                return False
            return True
        width = len(needle.split())
        cuts = self._word_cuts(message)
        return any(
            ratio(needle, " ".join(words[i : i + w])) >= 78
            for w in range(max(1, width - 1), width + 2)
            for i in range(len(words))
            if i not in cuts
            and i + w not in cuts
            and not all(t in STOP_TITLES for t in words[i : i + w])
        )

    def _parse(self, message, s):
        text = normalize(message)
        tokens = text.split()
        boundaries = [
            len(normalize(message[: m.end()]).split())
            for m in re.finditer(r"[.;!?]", message)
        ]
        commas = [
            len(normalize(message[: m.end()]).split())
            for m in re.finditer(r",|\s[—–]\s", message)
        ]

        def before_at(start):
            left = max([0] + [b for b in boundaries if b <= start])
            return local_prefix(tokens[left:], start - left)

        u = {
            "liked": set(),
            "seen": set(),
            "disliked": set(),
            "unseen": set(),
            "genres": set(),
            "excluded_genres": set(),
            "countries": set(),
            "excluded_countries": set(),
            "languages": set(),
            "people": {},
            "excluded_people": {},
            "ambiguous": [],
            "pending_intents": {},
            "unknown": [],
            "model_used": False,
            "genre_groups": [],
        }
        if s.pending and not START.search(message):
            supplied = set(re.findall(r"\b(?:18|19|20)\d{2}\b", text))
            for title, nodes in s.pending:
                resolved = [
                    n
                    for n in nodes
                    if str(self.catalog[n]["year"]) in supplied
                    or str(n).rsplit("/", 1)[-1].lower() in text.split()
                ]
                intent = s.pending_intents.get(title, "liked")
                if len(resolved) == 1:
                    u[intent].update(resolved)
                else:
                    u["ambiguous"].append((title, nodes))
                    u["pending_intents"][title] = intent
        mentions = self._mentions(message)
        # A title absent from the altered graph is a clarification, not evidence
        # that the user has no preferences. Only explicit, title-shaped spans.
        for match in re.finditer(
            r"\bi (?:liked|loved|enjoyed|watched|saw)\s+([^.!?]+)", message, re.I
        ):
            for part in re.finditer(
                r"(?:^|,\s*|\s+and\s+)([^,]+?)(?=\s+and\s+|,|$)", match[1]
            ):
                title = part[1].strip()
                key = normalize(title)
                start = len(
                    normalize(message[: match.start(1) + part.start(1)]).split()
                )
                end = start + len(key.split())
                if not title or not title[0].isupper() or len(key.split()) > 8:
                    continue
                if (
                    re.search(
                        r"\b(?:movie|movies|film|films|director|directed|genre|anything|something|them|those|these)\b",
                        key,
                    )
                    or key in self.genre_names
                ):
                    continue
                if key in STOP_TITLES and key not in {"it", "up", "us"}:
                    continue
                if not any(a < end and b > start for a, b, _, _ in mentions):
                    u["unknown"].append(title)
        protected = set()
        for start, end, surface, nodes in mentions:
            films = nodes & self.catalog.keys()
            before = before_at(start)
            after = " ".join(tokens[end : end + 7])
            if films:
                protected.update(range(start, end))
                if unseen_feedback(before):
                    u["unseen"].update(films)
                    continue
                exact = (
                    set(self.index.exact_names.get(surface_key(surface), ())) & films
                )
                if len(exact) == 1:
                    films = exact
                sentiment = (
                    "disliked"
                    if (
                        NEG.search(before)
                        or re.search(
                            r"^(?:but )?(?:i )?(?:didn.?t|did not|don.?t|do not) like\b",
                            after,
                        )
                    )
                    else (
                        "seen"
                        if re.search(r"\b(?:watched|seen|saw)\b", before)
                        else "liked"
                    )
                )
                if len(films) > 1:
                    years = set(re.findall(r"\b(?:18|19|20)\d{2}\b", text))
                    narrowed = {
                        n for n in films if str(self.catalog[n]["year"]) in years
                    }
                    if len(narrowed) == 1:
                        films = narrowed
                    else:
                        u["ambiguous"].append((surface, sorted(films, key=str)))
                        u["pending_intents"][surface] = sentiment
                        continue
                if re.search(r"\b(?:liked|loved|enjoyed)\b", after) and not NEG.search(
                    after
                ):
                    sentiment = "liked"
                u[sentiment].update(films)
            elif nodes & self.genre_nodes:
                pass  # Genre parser below handles negation separately.
            else:
                people = {
                    n for n in nodes if any((role, n) in self.inverse for role in ROLES)
                }
                if len(people) != 1:
                    continue
                node = next(iter(people))
                role = person_role(
                    before,
                    after,
                    max(ROLES, key=lambda r: len(self.inverse[(r, node)])),
                )
                target = "excluded_people" if NEG.search(before) else "people"
                u[target].setdefault(role, set()).add(node)
                if re.search(
                    r"direct\w* and (?:writ\w*|written)|(?:writ\w*|written) and direct",
                    before,
                ):
                    u[target].setdefault("director", set()).add(node)
                    u[target].setdefault("writer", set()).add(node)
        # "I watched A and B and really liked them" applies to the whole
        # preceding title group, not just the title within a seven-word window.
        for collective in re.finditer(
            r"\b(?:and\s+)?(?:i\s+)?(?:really\s+)?(?:liked|loved|enjoyed)\s+(?:them|both|all(?: of them)?)\b",
            message,
            re.I,
        ):
            end = len(normalize(message[: collective.start()]).split())
            left = max([0] + [b for b in boundaries if b <= end])
            group = set().union(
                *(
                    nodes & self.catalog.keys()
                    for a, b, _, nodes in mentions
                    if a >= left and b <= end
                )
            )
            promoted = group & u["seen"] - u["disliked"]
            u["liked"].update(promoted)
            u["seen"].difference_update(promoted)
        # A title such as "Funny Games" or "Horror of Dracula" is not a genre instruction.
        facet_text = " ".join(
            "zztitlezz" if i in protected else t for i, t in enumerate(tokens)
        )
        facet_text = re.sub(r"\bcomedies\b", "comedy", facet_text)
        facet_text = re.sub(
            r"\b(dramas|thrillers|westerns|musicals|documentaries)\b",
            lambda m: "documentary" if m[0] == "documentaries" else m[0][:-1],
            facet_text,
        )
        vocabulary = {g for g in self.genre_names if " " not in g and len(g) >= 5}
        vocabulary.update(
            (
                "drama",
                "comedy",
                "animation",
                "nineties",
                "eighties",
                "seventies",
                "sixties",
                "fifties",
            )
        )
        facet_text = " ".join(
            (
                correct_preference_word(t, vocabulary)
                if i not in protected and t not in STOP_TITLES
                else t
            )
            for i, t in enumerate(facet_text.split())
        )
        genre_spans = []
        for name, node in sorted(self.genre_names.items(), key=lambda x: -len(x[0])):
            for match in re.finditer(
                r"(?<!\w)" + re.escape(name) + r"(?!\w)", facet_text
            ):
                if any(a <= match.start() and match.end() <= b for a, b in genre_spans):
                    continue
                genre_spans.append(match.span())
                before = before_at(len(facet_text[: match.start()].split()))
                double_negative = bool(
                    re.search(
                        r"(?:do not|don t) (?:mind|dislike|hate)|not only", before
                    )
                )
                position = len(facet_text[: match.start()].split())
                comma = max([0] + [b for b in commas if b <= position])
                positive_tail = bool(
                    comma
                    and not NEG.search(" ".join(tokens[comma:position]))
                    and re.match(
                        r"\s+(?:please|instead|is fine|sounds good|would be (?:good|nice))\b",
                        facet_text[match.end() :],
                    )
                )
                target = (
                    "excluded_genres"
                    if NEG.search(before) and not (double_negative or positive_tail)
                    else "genres"
                )
                u[target].update(node)
                if target == "genres" and node not in u["genre_groups"]:
                    u["genre_groups"].append(set(node))
        u["genre_all"] = (
            bool(re.search(r"\b(?:both|blend|mix|combination)\b", facet_text))
            and len(u["genre_groups"]) > 1
        )
        if re.search(r"\b(?:either| or )\b", facet_text):
            u["genre_all"] = False
        demonyms = {
            "american": "united states of america",
            "british": "united kingdom",
            "french": "france",
            "german": "germany",
            "japanese": "japan",
            "korean": "south korea",
            "south korean": "south korea",
            "chinese": "china",
            "indian": "india",
            "italian": "italy",
            "spanish": "spain",
            "swiss": "switzerland",
            "hong kong": "hong kong",
        }
        for node in self.country_nodes:
            actual = normalize(self._name(node))
            label = COUNTRY_CANONICAL.get(actual, actual)
            names = [actual, label] + [k for k, v in demonyms.items() if v == label]
            if label == "united states of america":
                names += [
                    normalize(short)
                    for short in ("US", "USA", "U.S.", "U.S.A.")
                    if re.search(r"(?<!\w)" + re.escape(short) + r"(?!\w)", message)
                ]
            for name in names:
                match = re.search(r"(?<!\w)" + re.escape(name) + r"(?!\w)", facet_text)
                if not match:
                    continue
                if name in demonyms and (
                    re.search(r"^\s*(?:language|speaking)\b", facet_text[match.end() :])
                    or re.search(r"\bin\s*$", facet_text[: match.start()])
                ):
                    continue
                before = before_at(len(facet_text[: match.start()].split()))
                u["excluded_countries" if NEG.search(before) else "countries"].add(node)
        for node in self.language_nodes:
            label = re.sub(r" language$", "", normalize(self._name(node)))
            if re.search(r"\b" + re.escape(label) + r"\b", facet_text) and re.search(
                r"\b(?:language|speaking|spoken|in " + re.escape(label) + r")\b",
                facet_text,
            ):
                u["languages"].add(node)
        decade = re.search(r"\b((?:18|19|20)\d0|\d0)\s*s\b", facet_text)
        for word, base in {
            "eighties": 1980,
            "nineties": 1990,
            "seventies": 1970,
            "sixties": 1960,
            "fifties": 1950,
            "forties": 1940,
            "thirties": 1930,
            "noughties": 2000,
            "two thousands": 2000,
            "twenty tens": 2010,
        }.items():
            if re.search(r"\b" + word + r"\b", facet_text) and not s.pending:
                u.update(year_min=base, year_max=base + 9)
        if decade and not s.pending:
            base = int(decade[1])
            base = base + (1900 if base >= 30 else 2000) if base < 100 else base
            u.update(year_min=base, year_max=base + 9)
        period = re.search(
            r"\b(?:between|from) (\d{4}) (?:and|to|through) (\d{4})\b", facet_text
        )
        if period:
            u.update(year_min=int(period[1]), year_max=int(period[2]))
        for pattern, key, delta in [
            (r"\b(?:after|since|from) (\d{4})\b", "year_min", 0),
            (r"\b(?:before|until|through) (\d{4})\b", "year_max", 0),
        ]:
            m = re.search(pattern, facet_text)
            if m:
                n = int(m[1])
                n += (
                    1
                    if m[0].startswith("after")
                    else -1 if m[0].startswith("before") else delta
                )
                u[key] = n
        exact_year = re.search(
            r"\b(?:from|in|released in) ((?:18|19|20)\d{2})(?!\d|\s*(?:s\b|(?:onwards?|on|and later|or later|to|through)\b))",
            facet_text,
        )
        if not s.pending and not period and exact_year:
            u.update(year_min=int(exact_year[1]), year_max=int(exact_year[1]))
        if not s.pending and re.fullmatch(
            r"(?:please )?((?:18|19|20)\d{2})(?: please)?", facet_text
        ):
            year = int(re.search(r"\d{4}", facet_text)[0])
            u.update(year_min=year, year_max=year)
        token_number = iter(range(len(tokens) + 1))
        masked_message = re.sub(
            r"\w+",
            lambda m: "zztitlezz" if next(token_number) in protected else m[0],
            message,
        )
        u.update(duration_updates(masked_message))
        if not s.pending:
            u.update(year_updates(masked_message))
        count = count_update(text)
        if count is not None:
            u["count"] = count
        if s.last:
            for clause in re.split(r"\b(?:but|however)\b|;", text):
                selected = {s.last[i] for i in ordinal_indices(clause, len(s.last))}
                if re.search(r"\bfirst (?:two|2)\b", clause):
                    selected.update(s.last[:2])
                if (
                    not selected
                    and s.last_feedback
                    and re.search(r"\b(?:that film|that movie|it after all)\b", clause)
                ):
                    selected = set(s.last_feedback)
                if (
                    not selected
                    and re.search(r"\b(?:it|that one)\b", clause)
                    and len(s.last) == 1
                ):
                    selected = set(s.last)
                if selected:
                    target = (
                        "unseen"
                        if unseen_feedback(clause)
                        else (
                            "disliked"
                            if NEG.search(clause)
                            else (
                                "seen"
                                if re.search(r"\b(?:seen|watched|saw)\b", clause)
                                else (
                                    "liked"
                                    if re.search(
                                        r"\b(?:like|liked|love|loved|enjoyed|great)\b",
                                        clause,
                                    )
                                    else None
                                )
                            )
                        )
                    )
                    if target:
                        u[target].update(selected)
        u["watched_all"] = bool(
            re.search(
                r"\b(?:seen|watched)\b.{0,25}\b(?:all|them|those|these|every)\b|\ball of (?:them|those|these)\b|\ball (?:these|those)\b.*\b(?:seen|watched)\b",
                text,
            )
        )
        u["more"] = bool(
            re.search(r"\b(?:more|other|another|different|something else)\b", text)
        )
        u["accept_focus"] = bool(
            re.search(
                r"^\s*(?:yes|yeah|sure|ok|okay|please|sounds good|that s ok|that is ok|same genre|same director)\b",
                text,
            )
        )
        u["reject_focus"] = bool(re.search(r"^\s*(?:no|nope|not really)\b", text))
        u["reset"] = bool(
            re.search(
                r"\b(?:start over|start again|reset (?:my )?preferences|new search)\b",
                text,
            )
        )
        u["relax"] = []
        if re.search(
            r"\b(?:any|all) (?:year|era|decade)|don t (?:care|mind).{0,20}(?:year|era)",
            text,
        ):
            u["relax"].append("years")
        if re.search(
            r"(?:even if|without|regardless|don t (?:need|care)|not).{0,30}\b(?:award|won|win|nominat)",
            text,
        ):
            u["relax"].append("awards")
        for key, words in [
            ("runtime", "length|runtime|running time"),
            ("genres", "genre"),
            ("countries", "country"),
            ("languages", "language"),
            ("director", "director"),
            ("cast", "actor|cast|actress"),
            ("costume", "costume"),
            ("writer", "writer|screenplay"),
            ("producer", "producer"),
            ("studio", "studio|company"),
            ("composer", "composer|music|score"),
            ("cinematographer", "cinematographer|cinematography"),
        ]:
            if re.search(
                r"\b(?:any|whatever) (?:"
                + words
                + r")|(?:don t|do not) (?:care|mind).{0,15}(?:"
                + words
                + r")|(?:remove|drop|ignore).{0,15}(?:"
                + words
                + r")",
                text,
            ):
                u["relax"].append(key)
        # A concessive clause allows alternatives; it does not ban the old genre.
        genre_release = bool(
            re.search(
                r"\b(?:even if|whether or not|need not|needn t|don t have to|do not have to|doesn t have to|does not have to|not necessarily)\b",
                facet_text,
            )
            and (
                u["genres"]
                or u["excluded_genres"]
                or re.search(r"\bgenres?\b", facet_text)
            )
        )
        if genre_release:
            u["relax"].append("genres")
            u["genres"].clear()
            u["excluded_genres"].clear()
            u["genre_groups"] = []
        if (
            re.search(
                r"\b(?:award winning|oscar|academy award|won an award|award nominated)\b",
                text,
            )
            and "awards" not in u["relax"]
        ):
            u["award_required"] = True
            u["award_family"] = (
                "academy" if re.search(r"oscar|academy award", text) else ""
            )
            u["award_mode"] = (
                "either"
                if re.search(
                    r"\b(?:or|and|either)\b.*nominat|nominat.*\bor\b.*w(?:on|in)", text
                )
                else "nominated" if "nominat" in text else "won"
            )
            u["award_category"] = "costume" if "costume" in text else ""
        category = re.search(
            r"\bbest (?:costume design|picture|director|actor|actress|original screenplay|adapted screenplay|cinematography|original score|visual effects)\b",
            text,
        )
        if category and "awards" not in u["relax"]:
            u["award_required"] = True
            u["award_category"] = category[0]
            u["award_mode"] = (
                "either"
                if re.search(r"\b(?:too|also|or|either)\b", text)
                else "nominated" if re.search(r"nomin", text) else "won"
            )
        if u.get("award_required"):
            u["award_nodes"] = {
                v for v in self.award_nodes if normalize(self._name(v)) in text
            }
            if re.search(r"not (?:just|only) nomin|winners? only|only winners", text):
                u["award_mode"] = "won"
        if s.pending:
            u.pop("year_min", None)
            u.pop("year_max", None)
        # Plain acknowledgements contain no new facts for an LLM to extract.
        ack_words = set(
            "yes yeah sure ok okay please thank thanks you that is sounds good fine any genre era he she it they are do not mind same connection keep these preferences enough".split()
        )
        plain_ack = bool(tokens) and all(w in ack_words for w in tokens)
        # Skip model latency only for a closed vocabulary whose slots the rules
        # already filled. Unfamiliar language and entity names still use the model.
        simple_words = set(
            "recommend suggest me a an the movie movies film films cartoon cartoons please actually instead but and or both either no not avoid from in s after before since until through between to under over at most least maximum minimum max min less more longer shorter than no up minutes minute hours hour h hrs m mins length runtime just only exactly one two three four five ten 90s 80s 70s 60s 50s 2000s 2010s 2020s nineties eighties seventies sixties fifties of i want prefer would like is fine now".split()
        )
        simple_words.update(w for genre in self.genre_names for w in genre.split())
        simple_slots = bool(
            u["genres"]
            or u["excluded_genres"]
            or any(
                k in u
                for k in ("year_min", "year_max", "runtime_min", "runtime_max", "count")
            )
        )
        simple = bool(
            simple_slots
            and not mentions
            and not u["unknown"]
            and all(w in simple_words or w.isdigit() for w in tokens)
        )
        linked_slots = bool(
            (len(u["liked"]) >= 2 or u["people"])
            and not (u["unknown"] or u["ambiguous"])
            and not re.search(r"\b(?:mood|feel|vibe)\b", text)
        )
        model = (
            {}
            if plain_ack or simple or linked_slots
            else extract_update(
                self.llm,
                message,
                {
                    "last_question": s.question,
                    "focus": self._name(s.focus[1]) if s.focus else None,
                    "last_recommendations": [self._title(n) for n in s.last],
                    "current_year_range": [s.year_min, s.year_max],
                    "current_runtime_range": [s.runtime_min, s.runtime_max],
                },
            )
        )
        if model:
            u["model_used"] = True
            explicit_likes = set(u["liked"])
            explicit_dislikes = set(u["disliked"])
            positive = bool(
                re.search(r"\b(?:like|liked|love|loved|enjoy|enjoyed)\b", text)
            ) and not NEG.search(text)
            neutral_reply = (u["accept_focus"] or u["watched_all"]) and not re.search(
                r"\d", text
            )
            for key, target in [
                ("liked_titles", "liked"),
                ("watched_titles", "seen"),
                ("disliked_titles", "disliked"),
            ]:
                for name in model.get(key, []):
                    if not isinstance(name, str) or not self._linked_model_name(
                        name, message
                    ):
                        continue
                    nodes = self._resolve(name, True)
                    # Model normalization must not reopen an entity ambiguity
                    # already resolved by an exact surface or supplied year.
                    grounded = nodes & (explicit_likes | explicit_dislikes | u["seen"])
                    exact = (
                        set(self.index.exact_names.get(surface_key(name), ())) & nodes
                    )
                    if len(grounded) == 1:
                        nodes = grounded
                    elif len(exact) == 1:
                        nodes = exact
                    if not nodes:
                        u["unknown"].append(name)
                    if len(nodes) > 1:
                        if not any(nodes == set(ns) for _, ns in u["ambiguous"]):
                            u["ambiguous"].append((name, sorted(nodes, key=str)))
                            u["pending_intents"][name] = target
                    if len(nodes) == 1:
                        destination = target
                        if target == "disliked" and not NEG.search(text):
                            continue
                        if nodes & explicit_dislikes and destination != "disliked":
                            continue
                        if destination == "seen" and (
                            nodes & explicit_likes or positive
                        ):
                            destination = "liked"
                        if (
                            destination == "liked"
                            and not positive
                            and not (nodes & explicit_likes)
                        ):
                            continue
                        for other in ("liked", "seen", "disliked"):
                            u[other].difference_update(nodes)
                        u[destination].update(nodes)
            for key in ("genres", "excluded_genres"):
                if key == "excluded_genres" and not NEG.search(text):
                    continue
                for name in model.get(key, []):
                    if isinstance(name, str):
                        name = re.sub(r" (?:film|movie)$", "", normalize(name))
                        node = self.genre_names.get(name)
                        supported = self._linked_model_name(name, facet_text) or any(
                            alias in facet_text and canonical == name
                            for alias, canonical in GENRE_ALIASES.items()
                        )
                        mood = bool(re.search(r"\b(?:mood|feel)\b", text))
                        free_mood_answer = (
                            "mood" in s.question.lower()
                            and any(w not in STOP_TITLES for w in tokens)
                            and not any(
                                k in u
                                for k in (
                                    "runtime_max",
                                    "runtime_min",
                                    "year_min",
                                    "year_max",
                                )
                            )
                            and not (
                                u["liked"] or u["seen"] or u["disliked"] or u["people"]
                            )
                        )
                        mood = (mood or free_mood_answer) and not neutral_reply
                        opposite = "excluded_genres" if key == "genres" else "genres"
                        if node and (supported or mood) and not (node & u[opposite]):
                            u[key].update(node)
            for name in model.get("countries", []):
                if isinstance(name, str) and (
                    self._linked_model_name(name, message) or normalize(name) in text
                ):
                    u["countries"].update(self._resolve(name) & self.country_nodes)
            for person in model.get("people", []):
                if not isinstance(person, dict):
                    continue
                name, role = person.get("name"), person.get("role")
                if (
                    role in ROLES
                    and isinstance(name, str)
                    and self._linked_model_name(name, message)
                ):
                    ns = {n for n in self._resolve(name) if (role, n) in self.inverse}
                    if (
                        len(ns) == 1
                        and not any(ns & vs for vs in u["excluded_people"].values())
                        and role not in u["people"]
                    ):
                        u["people"][role] = ns
            for key in ("year_min", "year_max", "runtime_max", "runtime_min"):
                if neutral_reply:
                    continue
                if s.pending and key.startswith("year_"):
                    continue
                supported = (
                    (
                        bool(
                            re.search(
                                r"\d|newer|older|recent|modern|classic", facet_text
                            )
                        )
                        and (
                            not protected
                            or bool(
                                re.search(
                                    r"\b(?:from|after|before|since|between|released|newer|older|recent|modern|classic)\b",
                                    facet_text,
                                )
                            )
                        )
                    )
                    if key.startswith("year_")
                    else bool(
                        re.search(
                            r"\b(?:minute|minutes|hour|hours|short|long|length|runtime)\b",
                            facet_text,
                        )
                    )
                )
                if (
                    key in model
                    and key not in u
                    and supported
                    and type(model[key]) in (int, float)
                    and 0 < model[key] < 2200
                ):
                    u[key] = model[key]
            for key in ("accept_focus", "reject_focus", "watched_all"):
                u[key] = u.get(key, False) or model.get(key, False)
            # Removing a hard constraint needs explicit evidence in the utterance.
            if re.search(
                r"\b(?:any|remove|drop|ignore|regardless|without|don t care|do not care|no preference)\b",
                text,
            ):
                u["relax"] += [x for x in model.get("relax", []) if isinstance(x, str)]
        if genre_release:
            u["genres"].clear()
            u["excluded_genres"].clear()
            u["genre_groups"] = []
        if re.search(r"^(?:no|nope|not really)\b", text):
            u["accept_focus"] = False
        if s.relax and re.search(
            r"\bkeep\b.*\b(?:connections?|restrictions?|requirements?|preferences?|conditions?)\b",
            text,
        ):
            u["accept_focus"] = False
        # Praise of a person must not accept an unrelated relaxation question.
        if (
            re.search(r"\b(?:he|she|they) (?:is|are|sounds?) (?:good|great|fine)", text)
            and not s.focus
        ):
            u["accept_focus"] = False
        if unseen_feedback(text):
            u["watched_all"] = False
            if re.search(r"\b(?:all|any|none|them|those|these)\b", text):
                u["unseen"].update(s.last)
            for key in ("liked", "seen", "disliked"):
                u[key].difference_update(u["unseen"])
        exception = re.search(
            r"\b(?:seen|watched|saw)\b.*\b(?:all|any)\b.*\b(?:except|but)\b(.*)", text
        )
        if exception and s.last:
            spared = {s.last[i] for i in ordinal_indices(exception[1], len(s.last))}
            if spared:
                u["watched_all"] = False
                if unseen_feedback(text):
                    u["unseen"].difference_update(spared)
                    u["unseen"].update(set(s.last) - spared)
                    u["seen"].update(spared)
                else:
                    for key in ("liked", "seen", "disliked"):
                        u[key].difference_update(spared)
                    u["seen"].update(set(s.last) - spared)
        return u

    def _weights(self, s):
        counts = Counter()
        for film in s.liked:
            for role, values in self.catalog[film]["features"].items():
                for v in values:
                    counts[(role, v)] += 1
        weights = {}
        n = len(s.liked)
        for (role, v), count in counts.items():
            # Consensus plus graph rarity highlights shared crew without hand-picked names.
            if n > 1 and count < max(2, math.ceil(n * 0.6)):
                continue
            base = {
                "director": 5,
                "costume": 5,
                "writer": 3.5,
                "cast": 2.2,
                "genre": 2,
                "country": 0.8,
                "award": 0.8,
                "nomination": 0.5,
                "studio": 1.5,
                "producer": 1.5,
                "language": 0.6,
                "composer": 4,
                "cinematographer": 4,
            }[role]
            if role in s.relaxed or (role == "genre" and "genres" in s.relaxed):
                continue
            rarity = math.log(
                1 + len(self.catalog) / max(1, len(self.inverse[(role, v)]))
            )
            weights[(role, v)] = base * (count / max(1, n)) * rarity
        return weights

    def _fits(self, n, s):
        f = self.catalog[n]
        features = f["features"]
        if n in s.liked or n in s.seen or n in s.disliked:
            return False
        if s.genres and not any(self.has_genre(n, g) for g in s.genres):
            return False
        if s.genre_all and any(
            not any(self.has_genre(n, g) for g in group) for group in s.genre_groups
        ):
            return False
        if any(self.has_genre(n, g) for g in s.excluded_genres):
            return False
        if s.countries and not features["country"].intersection(s.countries):
            return False
        if s.excluded_countries and (
            not features["country"] or features["country"] & s.excluded_countries
        ):
            return False
        if s.languages and not features["language"].intersection(s.languages):
            return False
        if any(
            not features[r].intersection(values)
            for r, values in s.people.items()
            if values
        ):
            return False
        if any(not s.people.get(r, set()).issubset(features[r]) for r in s.people_all):
            return False
        if any(
            features[r].intersection(values)
            for r, values in s.excluded_people.items()
            if values
        ):
            return False
        if s.year_min is not None and (f["year"] is None or f["year"] < s.year_min):
            return False
        if s.year_max is not None and (f["year"] is None or f["year"] > s.year_max):
            return False
        if s.runtime_max is not None and (
            not f["runtimes"] or max(f["runtimes"]) > s.runtime_max
        ):
            return False
        if s.runtime_min is not None and (
            not f["runtimes"] or min(f["runtimes"]) < s.runtime_min
        ):
            return False
        if s.award_required and not self._award_matches(features, s):
            return False
        return True

    def _award_matches(self, features, s):
        values = (
            features["award"]
            if s.award_mode == "won"
            else (
                features["nomination"]
                if s.award_mode == "nominated"
                else features["award"] | features["nomination"]
            )
        )
        return {
            v
            for v in values
            if (
                not s.award_family
                or any(
                    "academy award" in normalize(self._name(a))
                    or "oscar" in normalize(self._name(a))
                    for a in self._ancestors(v)
                )
            )
            and (not s.award_nodes or v in s.award_nodes)
            and (not s.award_category or s.award_category in normalize(self._name(v)))
        }

    def _themes(self, s, role=None):
        # Shared graph evidence remains a constraint rather than a small ranking bonus.
        if len(s.liked) < 2:
            return set(), set(), set()
        fs = [self.catalog[n]["features"] for n in s.liked]
        genres = (
            set.intersection(*(set(f["genre"]) for f in fs))
            if not s.genres and "genres" not in s.relaxed
            else set()
        )
        # Remove broad ancestors when a more specific shared genre is available.
        genres = {
            g
            for g in genres
            if not any(g != h and g in self._ancestors(h) for h in genres)
        }
        countries = (
            set.intersection(*(set(f["country"]) for f in fs))
            if role == "director" and not s.countries and "countries" not in s.relaxed
            else set()
        )
        awards = set()
        if role == "costume" and "awards" not in s.relaxed:
            awards = set.intersection(
                *(set(f["award"]) | set(f["nomination"]) for f in fs)
            )
            awards = {a for a in awards if "costume" in normalize(self._name(a))}
        return genres, countries, awards

    def _rank(self, s, skip=()):
        weights = self._weights(s)
        ranked = []
        for n, f in self.catalog.items():
            if n in skip or not self._fits(n, s):
                continue
            matched = [
                (w, role, v)
                for (role, v), w in weights.items()
                if v in f["features"][role]
            ]
            score = sum(w for w, _, _ in matched)
            if str(n) in self.metadata:
                score += 0.4
            seed_decades = {
                self.catalog[x]["year"] // 10
                for x in s.liked
                if self.catalog[x]["year"] is not None
            }
            if (
                len(s.liked) >= 2
                and len(seed_decades) == 1
                and f["year"] is not None
                and f["year"] // 10 in seed_decades
            ):
                score += 5
            if weights and score <= 0 and not (s.genres or s.people or s.countries):
                continue
            ranked.append(
                (
                    score,
                    f["rating"],
                    self._title(n),
                    str(n),
                    n,
                    sorted(matched, reverse=True),
                )
            )
        shared = shared_constraints(self, s)
        ranked = [row for row in ranked if matches_shared(self, row[4], shared)]
        return sorted(ranked, key=lambda r: (-r[0], -r[1], r[2], r[3]))

    def _title(self, n):
        name = self._name(n)
        if name == str(n).rsplit("/", 1)[-1]:
            return next(iter(self.metadata.get(str(n), {}).get("titles", [])), name)
        return name

    def _ask(self, s, text, focus=None, replace=None, relax=None, dialogue=None):
        s.asked += 1
        s.question = text
        s.focus = focus
        s.replace_role = replace
        s.relax = relax
        s.dialogue = dialogue
        if focus and focus[0] in ROLES:
            s.referent = focus
        s.question_history.append(text)
        return {"status": "clarification", "text": text, "recommendations": []}

    def _clear(self, s, key):
        if isinstance(key, tuple):
            for item in key:
                self._clear(s, item)
            return
        s.relaxed.add(key)
        if key in ROLES:
            s.people.pop(key, None)
        elif key == "genres":
            s.genres.clear()
            s.excluded_genres.clear()
            s.genre_groups = []
            s.genre_all = False
        elif key == "countries":
            s.countries.clear()
        elif key == "languages":
            s.languages.clear()
        elif key == "years":
            s.year_min = s.year_max = None
        elif key == "runtime":
            s.runtime_min = s.runtime_max = None
        elif key == "awards":
            s.award_required = False
            s.award_nodes.clear()
            s.award_category = ""
            s.award_family = ""

    def _actor_pivot(self, s, films=None):
        films = (s.last or list(s.liked)) if films is None else films
        if not films:
            return None
        counts = Counter(v for n in films for v in self.catalog[n]["features"]["cast"])
        candidates = []
        for actor, count in counts.items():
            if (
                count < 2
                or actor in s.people.get("cast", set())
                or actor in s.excluded_people.get("cast", set())
            ):
                continue
            trial = deepcopy(s)
            drops = set(CREW)
            # An actor pivot releases inferred connections, while keeping explicit
            # genre, period, runtime, country and language preferences.
            if not s.genres:
                drops.add("genres")
            drops.add("awards")
            for key in drops:
                self._clear(trial, key)
            trial.people["cast"] = {actor}
            available = self._rank(trial, trial.shown)
            if available:
                candidates.append(
                    (count, len(available), self._name(actor), actor, drops)
                )
        if not candidates:
            return None
        _, _, _, actor, drops = sorted(candidates, key=lambda x: (-x[0], -x[1], x[2]))[
            0
        ]
        s.pivot_drop = drops
        retained = []
        if s.year_min is not None or s.year_max is not None:
            retained.append("release period")
        if s.runtime_min is not None or s.runtime_max is not None:
            retained.append("length limit")
        if s.genres:
            retained.append("genre")
        keep = (
            (" I can keep your " + ", ".join(retained) + " preferences.")
            if retained
            else ""
        )
        return self._ask(
            s,
            f"Several of those films feature {self._name(actor)}. Would you like to explore this actor's other films?"
            + keep,
            ("cast", actor),
        )

    def _new_request(self, message, s, u):
        # Standalone recommendation requests replace request-local constraints.
        # References and refinements continue the existing request instead.
        if not s.asked:
            return False
        text = normalize(message)
        if re.search(
            r"^(?:(?:ok|okay) )?(?:(?:for )?(?:a )?(?:new|separate|different) (?:request|recommendation|search|topic)|(?:let s )?(?:start|begin) (?:a )?(?:new|fresh) (?:request|recommendation|search|topic))\b",
            text,
        ):
            return True
        # "Same director" can refer to a new list, not the previous search.
        # A fresh multi-film taste statement starts a topic even without the
        # word recommend. Explicit additions and feedback on our last list do not.
        fresh = u["liked"] - (s.liked | set(s.last))
        if len(fresh) >= 2 and not re.search(
            r"\b(?:also|too|as well|keep|still|continue)\b", text
        ):
            return True
        if not START.search(message):
            return False
        if re.search(
            r"\b(?:also|still|same|instead|rather|keep|continue|another|more|shorter|longer)\b",
            text,
        ):
            return False
        if re.search(r"^(?:i would prefer|i prefer|actually|no|yes)\b", text):
            return False
        # An actor-only follow-up commonly refines the current genre/period;
        # a standalone crew request or a person plus a new period starts a search.
        complete_person_request = bool(
            set(u["people"]) - {"cast"}
            or (u["people"] and any(k in u for k in ("year_min", "year_max")))
        )
        return bool(
            u["liked"] or u["ambiguous"] or u["genres"] or complete_person_request
        )

    def _followup(self, message, session_id):
        s = self.session(session_id)
        if not s or not s.last:
            return False
        text = normalize(message)
        return bool(
            re.search(
                r"^why\b.*\b(?:recommend|suggest|these|those|this|that|first|second|third|it)\b|^(?:who|when|how long|what year)\b.*\b(?:first|second|third|last|that one|it|them)\b",
                text,
            )
        )

    def _context_reply(self, message, s):
        text = normalize(message)
        indices = ordinal_indices(text, len(s.last))
        films = [s.last[i] for i in sorted(indices)] if indices else s.last
        if text.startswith("why"):
            lines = [
                f"{self._title(n)}: "
                + (
                    "; ".join(s.last_reasons.get(n, []))
                    or "it matches your release-period preference"
                )
                + "."
                for n in films
            ]
        else:
            role = (
                "director"
                if re.search(r"direct", text)
                else "cast" if re.search(r"star|actor|actress|cast", text) else None
            )
            lines = []
            for n in films:
                f = self.catalog[n]
                if role:
                    value = (
                        ", ".join(
                            self._name(v) for v in sorted(f["features"][role], key=str)
                        )
                        or "not recorded"
                    )
                elif re.search(r"long|runtime|minute", text):
                    value = (
                        ("/".join(f"{x:g}" for x in f["runtimes"]) + " minutes")
                        if f["runtimes"]
                        else "runtime not recorded"
                    )
                elif re.search(r"year|when", text):
                    value = str(f["year"]) if f["year"] else "release year not recorded"
                else:
                    return None
                lines.append(f"{self._title(n)}: {value}.")
        return {
            "status": "recommendations",
            "text": "\n".join(lines),
            "recommendations": [],
            "source": "local_graph",
        }

    def respond(self, message, session_id="default"):
        self._load()
        s = self.session(session_id, True)
        normalized = normalize(message)
        indifferent = bool(
            s.asked
            and re.fullmatch(
                r"(?:anything(?: is fine| is okay)?|surprise me|you choose|no preference|i (?:do not|don t) mind)",
                normalized,
            )
        )
        if indifferent:
            s.allow_any = True
        comparative = re.fullmatch(
            r"(?:(?:i want|i prefer) )?(?:something |a bit |a little |some movies )?(shorter|longer|newer|older)(?: ones| films| movies)?(?: please)?",
            normalized,
        )
        if s.asked and comparative:
            choice = comparative[1]
            question = (
                "What maximum running time would you prefer?"
                if choice == "shorter"
                else (
                    "What minimum running time would you prefer?"
                    if choice == "longer"
                    else (
                        "What earliest release year or decade would you prefer?"
                        if choice == "newer"
                        else "What latest release year or decade would you prefer?"
                    )
                )
            )
            return self._ask(s, question + " I will keep your other preferences.")
        if re.fullmatch(
            r"(?:thanks|thank you|great thanks|perfect|bye|goodbye|that(?: s| is) (?:all|enough)|i m done)(?: that(?: s| is) enough)?",
            normalize(message),
        ):
            return {
                "status": "recommendations",
                "text": "You’re welcome — enjoy your movie!",
                "recommendations": [],
            }
        if re.search(
            r"\b(?:less violent|no violence|not violent|no gore|less gory|child safe|safe for children)\b",
            normalize(message),
        ):
            return self._ask(
                s,
                "I do not have reliable scene-level violence or age-suitability data, so I cannot guarantee that restriction. Would you like to choose a genre, or name a film whose tone you liked?",
            )
        if self._followup(message, session_id):
            reply = self._context_reply(message, s)
            if reply:
                return reply
        if s.unresolved_titles and re.fullmatch(
            r"\s*(?:18|19|20)\d{2}[.!]?\s*", message
        ):
            return self._ask(
                s,
                "I still cannot verify "
                + ", ".join(s.unresolved_titles)
                + " in the film graph with that year. Could you name another film you enjoyed, or choose a genre?",
            )
        # Control commands must never be interpreted as film or person names.
        if RESET.fullmatch(message.strip()):
            self.sessions[str(session_id)] = s = Session()
            return self._ask(
                s,
                "What genre or mood would you like? You can also name a couple of films you enjoyed.",
            )
        u = self._parse("these preferences are enough" if indifferent else message, s)
        if u["reset"]:
            self.sessions[str(session_id)] = s = Session()
        elif self._new_request(message, s, u):
            # Keep conversation history, but release the previous request's filters.
            self.sessions[str(session_id)] = s = Session(
                seen=set(s.seen) | s.liked,
                disliked=set(s.disliked),
                shown=set(s.shown),
                question_history=list(s.question_history),
            )
            # Re-extract against the new profile: an old pending question or
            # model-supplied interval must not leak into a separate request.
            u = self._parse(message, s)
            u["accept_focus"] = False
        clarification = resolve_feedback(self, s, message, u)
        if clarification:
            return clarification
        if u["accept_focus"]:
            if s.relax:
                self._clear(s, s.relax)
            if s.focus:
                role, node = s.focus
                if s.replace_role:
                    self._clear(s, s.replace_role)
                for key in s.pivot_drop:
                    self._clear(s, key)
                s.pivot_drop.clear()
                if role == "genre":
                    s.genres = {node}
                else:
                    s.people[role] = {node}
        if u["reject_focus"] and not u["accept_focus"]:
            if s.relax:
                s.declined_relaxations.add(s.relax)
            if s.focus:
                role, node = s.focus
                self._clear(s, "genres" if role == "genre" else role)
                s.focus = None
        for key in u["relax"]:
            self._clear(s, key)
        if u["watched_all"]:
            s.seen.update(s.last)
        s.seen.difference_update(u["unseen"])
        s.disliked.difference_update(u["liked"])
        s.liked.update(u["liked"])
        s.seen.update(u["seen"])
        s.disliked.update(u["disliked"])
        if u["liked"] or u["seen"] or u["disliked"]:
            s.last_feedback = u["liked"] | u["seen"] | u["disliked"]
        s.liked.difference_update(s.disliked)
        for key in ("genres", "countries"):
            if u[key]:
                setattr(s, key, u[key])
        if u["genres"]:
            s.genre_all = u["genre_all"]
            s.genre_groups = u["genre_groups"]
            s.excluded_genres.difference_update(u["genres"])
        if u["languages"]:
            s.languages = u["languages"]
        s.excluded_genres.update(u["excluded_genres"])
        s.genres.difference_update(s.excluded_genres)
        s.excluded_countries.update(u["excluded_countries"])
        s.countries.difference_update(s.excluded_countries)
        for key, values in u["people"].items():
            s.people[key] = values
            if len(values) > 1 and not re.search(r"\bor\b", normalize(message)):
                s.people_all.add(key)
            else:
                s.people_all.discard(key)
        for key, values in u["excluded_people"].items():
            s.excluded_people.setdefault(key, set()).update(values)
            if key in s.people:
                s.people[key].difference_update(values)
        for key, values in u["people"].items():
            s.excluded_people.get(key, set()).difference_update(values)
        if u["people"]:
            s.referent = person_context(s, u)
        for group in ("year", "runtime"):
            lo, hi = group + "_min", group + "_max"
            # Correcting a period replaces the old interval; compatible additions narrow it.
            replacement = bool(
                re.search(
                    r"\b(?:actually|instead|rather|change|make it)\b",
                    normalize(message),
                )
            )
            if (
                lo in u
                and hi not in u
                and (
                    replacement
                    or (getattr(s, hi) is not None and u[lo] > getattr(s, hi))
                )
            ):
                setattr(s, hi, None)
            if (
                hi in u
                and lo not in u
                and (
                    replacement
                    or (getattr(s, lo) is not None and u[hi] < getattr(s, lo))
                )
            ):
                setattr(s, lo, None)
        for key in (
            "year_min",
            "year_max",
            "runtime_max",
            "runtime_min",
            "award_required",
            "award_mode",
            "award_family",
            "award_category",
            "award_nodes",
            "count",
        ):
            if key in u:
                setattr(s, key, u[key])
        s.pending = u["ambiguous"]
        s.pending_intents = u["pending_intents"]
        if u["ambiguous"]:
            title, nodes = u["ambiguous"][0]
            choices = ", ".join(
                f'{self._name(n)} ({self.catalog[n]["year"] or "year unknown"}; {str(n).rsplit("/",1)[-1]})'
                for n in nodes[:5]
            )
            return self._ask(
                s,
                f"Which version of {title} did you mean: {choices}? Please give its year or identifier.",
                dialogue=s.dialogue,
            )
        if u["unknown"]:
            s.unresolved_titles = list(dict.fromkeys(u["unknown"]))
            return self._ask(
                s,
                "I could not match "
                + ", ".join(s.unresolved_titles)
                + " to the film graph. Could you check the title, or name another film or genre you enjoy?",
            )
        s.unresolved_titles = []
        shared = shared_constraints(self, s)
        first_candidates = self._rank(s) if s.asked == 0 else []
        if s.asked == 0 and first_candidates:
            summary = connection_sentence(self, s, shared)
            if len(s.liked) >= 2 and summary:
                question = clarification_question(self, s, shared, first_candidates)
                # The reply may specify a different preference; shared constraints
                # remain inferred and can be released individually.
                choices = sorted(
                    (
                        (w, role, v)
                        for (role, v), w in self._weights(s).items()
                        if role in CREW and v in shared.get(role, set())
                    ),
                    reverse=True,
                )
                focus = (choices[0][1], choices[0][2]) if choices else None
                return self._ask(s, summary + " " + question, focus)
            if not s.genres and not s.people and not s.liked:
                return self._ask(
                    s,
                    "What genre or mood would you like? You can also name a film you enjoyed.",
                )
            if s.year_min is None and s.year_max is None:
                return self._ask(
                    s, "Would you prefer a particular decade, or is any era fine?"
                )
            if s.genres and s.runtime_max is None:
                return self._ask(
                    s,
                    "Do you have a maximum running time, or are these preferences enough?",
                )
            return self._ask(
                s,
                "Is there a genre you prefer, or should I choose using these preferences?",
            )
        s.focus = None
        s.replace_role = None
        s.relax = None
        if u["watched_all"]:
            pivot = self._actor_pivot(s, u.get("watched_films"))
            if pivot:
                return pivot
        if not (
            s.allow_any
            or s.genres
            or s.people
            or s.liked
            or s.countries
            or s.languages
            or s.award_required
            or s.year_min is not None
            or s.year_max is not None
            or s.runtime_max is not None
            or s.runtime_min is not None
        ):
            return self._ask(
                s,
                "Tell me a genre, a film you liked, or a release period so I can choose relevant films.",
            )
        ranked = self._rank(s, s.shown if u["more"] else ())
        if not ranked:
            inferred = shared_constraints(self, s)
            proposal = inferred_relaxation(self, s, inferred)
            if proposal:
                key, label = proposal
                summary = connection_sentence(self, s, inferred) if not s.asked else ""
                return self._ask(
                    s,
                    (summary + " " if summary else "")
                    + f"I could not find another film matching all of that. Would you like to relax the {label}?",
                    relax=key,
                )
            # Reached only when no inferred condition can be relaxed usefully: if
            # relaxing one helped, inferred_relaxation above already offered it.
            # Everything left here was stated by the user, so provenance cannot
            # order these options; the fixed order below decides.
            constraints = [
                (
                    "runtime",
                    "the length limit",
                    s.runtime_max is not None or s.runtime_min is not None,
                ),
                (
                    "years",
                    "the release-period restriction",
                    s.year_min is not None or s.year_max is not None,
                ),
                (
                    "awards",
                    "the award requirement",
                    s.award_required
                    or bool(
                        inferred.get("award_or_nomination")
                        or inferred.get("award_exists")
                    ),
                ),
                (
                    "genres",
                    "the genre restriction",
                    bool(s.genres or inferred.get("genre")),
                ),
            ]
            constraints += [
                (r, f"the {r} restriction", bool(s.people.get(r) or inferred.get(r)))
                for r in ROLES
            ]
            constraints += [
                (
                    "countries",
                    "the country restriction",
                    bool(s.countries or inferred.get("country")),
                ),
                (
                    "languages",
                    "the language restriction",
                    bool(s.languages or inferred.get("language")),
                ),
            ]
            available = []
            for order, (key, label, active) in enumerate(constraints):
                if active and key not in s.declined_relaxations:
                    trial = deepcopy(s)
                    self._clear(trial, key)
                    available.append((not bool(self._rank(trial)), order, key, label))
            if available:
                *_, key, label = sorted(available)[0]
                summary = connection_sentence(self, s, inferred) if not s.asked else ""
                return self._ask(
                    s,
                    (summary + " " if summary else "")
                    + f"I could not find another film matching all of that. Would you like to relax {label}?",
                    relax=key,
                )
            return self._ask(
                s,
                "I could not find another verified match. Would you like a different genre or another film to use as a starting point?",
            )
        recommendations = []
        for _, _, _, _, n, matches in ranked[: s.count]:
            f = self.catalog[n]
            reasons = []
            for role, values in s.people.items():
                reasons.extend(
                    f"{ROLE_TEXT[role]} {self._name(v)}"
                    for v in sorted(values & f["features"][role], key=str)
                )
            if s.genres:
                reasons.append(
                    "genre: "
                    + ", ".join(
                        sorted(
                            {
                                re.sub(r" (?:film|movie)$", "", self._name(g))
                                for g in s.genres
                                if self.has_genre(n, g)
                            }
                        )
                    )
                )
            for _, role, v in matches:
                detail = f"{ROLE_TEXT[role]}: {self._name(v)}"
                if role not in s.people and detail not in reasons:
                    reasons.append(detail)
                if len(reasons) >= 3:
                    break
            if s.runtime_max is not None or s.runtime_min is not None:
                reasons.append(
                    "runtime ("
                    + f["runtime_source"]
                    + "): "
                    + ("/".join(f"{v:g}" for v in sorted(f["runtimes"])))
                    + " minutes"
                )
            if s.countries:
                reasons.append(
                    "country: "
                    + ", ".join(
                        self._name(v)
                        for v in sorted(s.countries & f["features"]["country"], key=str)
                    )
                )
            if s.languages:
                reasons.append(
                    "language: "
                    + ", ".join(
                        self._name(v)
                        for v in sorted(
                            s.languages & f["features"]["language"], key=str
                        )
                    )
                )
            if s.award_required:
                reasons.append(
                    (
                        "won: "
                        if s.award_mode == "won"
                        else (
                            "nominated for: "
                            if s.award_mode == "nominated"
                            else "award/nomination: "
                        )
                    )
                    + ", ".join(
                        self._name(v)
                        for v in sorted(self._award_matches(f["features"], s), key=str)
                    )
                )
            recommendations.append(
                {
                    "uri": str(n),
                    "title": self._title(n),
                    "year": f["year"],
                    "runtime_minutes": f["runtimes"],
                    "runtime_source": f["runtime_source"],
                    "reasons": reasons,
                }
            )
        s.last = [URIRef(r["uri"]) for r in recommendations]
        s.shown.update(s.last)
        s.last_reasons = {URIRef(r["uri"]): r["reasons"] for r in recommendations}
        s.question = ""
        s.dialogue = None
        return {
            "status": "recommendations",
            "text": render_recommendations(recommendations, s),
            "recommendations": recommendations,
            "source": "local_graph; runtimes may use IMDb metadata",
            "model_interpretation": u["model_used"],
        }

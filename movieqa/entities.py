from __future__ import annotations

import re
from collections import defaultdict

from rdflib import Graph, Literal, URIRef
from rdflib.namespace import RDFS, SKOS

from .schema import Mention, WD, WDT, normalize, surface_key
from .recovery import anchor_hint

# Apostrophes within names (Schindler's List) are not quote boundaries.
QUOTES = re.compile(
    r'["“„](.+?)["”“]|(?<!\w)[\x27‘’‚](.+?)[\x27’‘](?!\w)'
    r"|«(.+?)»|‹(.+?)›|「(.+?)」|『(.+?)』|`([^`]+)`",
    re.S,
)
COMMON_WORDS = frozenset(
    "who what which when where how movie film director actor country countries release date awards screenplay composer genre language name list show give tell please answer factual question the a an is was are were it in of to for and by on".split()
)


def relaxed_key(key):
    # A leading article, apostrophe or space can be omitted; content words cannot.
    return re.sub(r"^(?:the|a|an) ", "", key).replace(" ", "")


def number_signature(key):
    return tuple(re.findall(r"\d+|\b(?:ii|iii|iv|v|vi|vii|viii|ix|x)\b", key))


class EntityIndex:
    def __init__(self, graph: Graph, backend="rules", spacy_model="en_core_web_md"):
        if backend not in {"rules", "ruler", "hybrid"}:
            raise ValueError(f"Unknown entity backend: {backend}")
        self.backend = backend
        self.graph = graph
        self.labels: dict[URIRef, str] = {}
        self.label_sources: dict[URIRef, str] = {}
        self.names: dict[str, set[URIRef]] = defaultdict(set)
        self.exact_names: dict[str, set[URIRef]] = defaultdict(set)
        self.relaxed_names: dict[str, set[URIRef]] = defaultdict(set)
        self.spaceless_names: dict[str, set[URIRef]] = defaultdict(set)
        self.signatures: dict[str, set[tuple]] = defaultdict(set)
        self.trie: dict = {}
        self._film_cache: dict[URIRef, bool] = {}
        preferred = {}
        for predicate in (RDFS.label, SKOS.prefLabel, WDT.P1476, SKOS.altLabel):
            for subject, label in graph.subject_objects(predicate):
                if not isinstance(subject, URIRef) or not isinstance(label, Literal):
                    continue
                # Properties are relation vocabulary, not question anchors.
                if not str(subject).startswith(str(WD)) or not re.fullmatch(
                    r"Q\d+", str(subject).rsplit("/", 1)[-1]
                ):
                    continue
                name = str(label)
                key = normalize(name)
                if not key:
                    continue
                self.names[key].add(subject)
                self.exact_names[surface_key(name)].add(subject)
                lang = (label.language or "").lower()
                rank = (
                    0 if predicate == RDFS.label else 1,
                    (
                        0
                        if lang == "en" or lang.startswith("en-")
                        else 1 if not lang else 2
                    ),
                    name.casefold(),
                    name,
                )
                if subject not in preferred or rank < preferred[subject]:
                    preferred[subject] = rank
                    self.labels[subject] = name
                    self.label_sources[subject] = str(predicate)
        for name, nodes in self.names.items():
            full = name.replace(" ", "")
            self.spaceless_names[full].update(nodes)
            self.signatures[full].add(number_signature(name))
            compact = relaxed_key(name)
            self.relaxed_names[compact].update(nodes)
            self.signatures[compact].add(number_signature(name))
            branch = self.trie
            for token in name.split():
                branch = branch.setdefault(token, {})
            branch[None] = tuple(sorted(nodes, key=str))

        self.extractor = None
        if backend != "rules":
            from .spacy_entities import SpacyEntities

            self.extractor = SpacyEntities(self, backend, spacy_model)

    def is_film(self, node: URIRef) -> bool:
        if node not in self._film_cache:
            types = set(self.graph.objects(node, WDT.P31))
            seen = set()
            pending = list(types)
            film = False
            while pending:
                item = pending.pop()
                if item in seen:
                    continue
                seen.add(item)
                if item == WD.Q11424:
                    film = True
                    break
                pending.extend(self.graph.objects(item, WDT.P279))
            # Some course nodes omit instance-of. Explicit non-film types take priority.
            if not types and (node, WDT.P57, None) in self.graph:
                film = True
            self._film_cache[node] = film
        return self._film_cache[node]

    def name(self, node) -> str:
        if isinstance(node, URIRef):
            return self.labels.get(node, str(node).rsplit("/", 1)[-1])
        text = str(node)
        if re.match(r"^\d{4}-\d{2}-\d{2}(?:T|$)", text):
            return text[:10]
        return text

    def years(self, node) -> set[str]:
        return {str(date)[:4] for date in self.graph.objects(node, WDT.P577)}

    def name_source(self, node) -> str:
        if isinstance(node, URIRef):
            return self.label_sources.get(node, "identifier_fallback")
        return "graph_literal"

    def lookup(self, surface):
        # Identifiers shown in clarification prompts remain usable without a label.
        if re.fullmatch(r"Q\d+", surface, re.I):
            node = WD[surface.upper()]
            if (node, None, None) in self.graph or (None, None, node) in self.graph:
                return {node}, 100.0
            return set(), 0.0
        key = normalize(surface)
        names = self.exact_names.get(surface_key(surface)) or self.names.get(key)
        if names:
            return names, 100.0
        compact = relaxed_key(key)
        full = key.replace(" ", "")
        if len(compact) < 5:
            return set(), 0.0  # Don't turn short names like It, Up or M into guesses.
        signature = number_signature(key)
        joined = self.spaceless_names.get(full, set())
        if joined and signature in self.signatures[full]:
            return joined, 98.0
        relaxed = self.relaxed_names.get(compact, set())
        if relaxed and signature in self.signatures[compact]:
            return relaxed, 96.0
        from rapidfuzz import process, fuzz
        from rapidfuzz.distance import DamerauLevenshtein

        for pool, needle in [
            (self.spaceless_names, full),
            (self.relaxed_names, compact),
        ]:
            choices = process.extract(
                needle, pool.keys(), scorer=fuzz.ratio, limit=8, score_cutoff=75
            )
            viable = [
                (candidate, score)
                for candidate, score, _ in choices
                if signature in self.signatures[candidate]
                and DamerauLevenshtein.distance(needle, candidate, score_cutoff=1) <= 1
            ]
            if not viable:
                continue
            top, score = viable[0]
            near_keys = {c for c, s in viable if score - s < 6}
            near_nodes = set().union(*(pool[c] for c in near_keys))
            if len(near_keys) > 1 and len(near_nodes) > 1:
                return set(), 0.0  # Don't disambiguate DIFFERENT spellings using facts.
            # A single recovered spelling may still refer to multiple remakes;
            # keep them all for the same year/type/relation checks as an exact name.
            return pool[top], 90.0
        return set(), 0.0

    def resolve_surface(self, surface, masked):
        # Prefer an actual graph title containing a year over interpreting a suffix.
        if surface_key(surface) in self.exact_names or normalize(surface) in self.names:
            names, quality = self.lookup(surface)
            return names, quality, masked
        year = re.fullmatch(
            r"(.+?)\s*\(((?:18|19|20)\d{2})(?:\s+(?:film|movie))?\)", surface, re.I
        )
        prefix = re.fullmatch(
            r"(?:the\s+)?((?:18|19|20)\d{2})\s+(?:film|movie)\s+(.+)", surface, re.I
        )
        if year or prefix:
            title, value = (year[1], year[2]) if year else (prefix[2], prefix[1])
            names, quality = self.lookup(title.strip())
            return names, quality, masked + " " + value
        names, quality = self.lookup(surface)
        return names, quality, masked

    def mentions(self, question: str, matcher=None) -> tuple[list[Mention], bool]:
        quoted = list(QUOTES.finditer(question))
        candidates = []
        if quoted:
            # A named but unknown quoted anchor must not become a different entity
            # merely because a word elsewhere in the question has a KG label.
            for match in quoted:
                surface = next(x for x in match.groups() if x is not None)
                masked = normalize(
                    question[: match.start()]
                    + " entityanchor "
                    + question[match.end() :]
                )
                names, quality, masked = self.resolve_surface(surface, masked)
                for node in names:
                    candidates.append(Mention(node, surface, masked, quality, True))
            return candidates, True

        hint = anchor_hint(question, matcher, normalize) if matcher else None
        if hint:
            surface, masked = hint
            names, quality, masked = self.resolve_surface(surface, masked)
            return [
                Mention(node, surface, masked, quality, True) for node in names
            ], True

        if self.extractor is not None:
            for start, end, surface, source in self.extractor.spans(question):
                masked = normalize(question[:start] + " entityanchor " + question[end:])
                names, quality, masked = self.resolve_surface(surface, masked)
                key = normalize(surface)
                if key == "it":
                    continue  # Unbounded pronouns are not evidence for the movie It.
                score = 40 + 3 * len(key.split()) + min(len(key), 60) / 100
                if key in COMMON_WORDS:
                    score -= 18
                if quality < 100:
                    score -= (
                        5  # Exact graph matches retain priority over model-led repairs.
                    )
                for node in names:
                    candidates.append(Mention(node, surface, masked, score))

        tokens = normalize(question).split()
        for start in range(len(tokens)):
            branch = self.trie
            for end in range(start, len(tokens)):
                branch = branch.get(tokens[end])
                if branch is None:
                    break
                for node in branch.get(None, ()):
                    surface = " ".join(tokens[start : end + 1])
                    if surface == "it":
                        continue  # Explicit/title-bounded uses were resolved above.
                    # Short names remain possible (Up, It, M), with conservative scoring.
                    quality = 40 + 3 * (end - start + 1) + min(len(surface), 60) / 100
                    if surface in COMMON_WORDS:
                        quality -= 18
                    masked = " ".join(
                        tokens[:start] + ["entityanchor"] + tokens[end + 1 :]
                    )
                    candidates.append(Mention(node, surface, masked, quality))
        return candidates, False

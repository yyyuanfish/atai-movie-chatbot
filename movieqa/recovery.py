"""Bounded typo recovery and complete anchor spans for common question forms.

No facts live here. Repair context only AFTER the title has been masked.
"""

from __future__ import annotations
import re
from functools import lru_cache
from rapidfuzz.distance import DamerauLevenshtein

WORDS = frozenset(
    "director directors directed directing screenwriter screenplay writer written composer composed composing music soundtrack score scored scoring country countries origin originated producer produced production company studio actor actress starred starring featuring cinematographer photography editor edited language genre genres distributor distributed release released earliest latest oldest newest first recent awards prizes nominated nomination duration runtime costume citizenship birthplace occupation sequel prequel movie movies films".split()
)


@lru_cache(maxsize=2048)
def repair_token(token):
    if token in WORDS or len(token) < 5:
        return token
    choices = [
        word
        for word in WORDS
        if abs(len(word) - len(token)) <= 1
        and DamerauLevenshtein.distance(token, word, score_cutoff=1) == 1
    ]
    return choices[0] if len(choices) == 1 else token


def repair_context(text):
    text = re.sub(r"\b(come|came|comes)out\b", r"\1 out", text)
    text = re.sub(r"\breleasedate\b", "release date", text)
    return " ".join(repair_token(t) if t != "entityanchor" else t for t in text.split())


# Each pattern bounds the WHOLE name. Never fuzzy-match arbitrary question ngrams.
# Generic verb/property patterns are accepted only if the remaining context names
# a supported relation. Unknown names cannot fall back to a shorter title inside it.
ANCHOR_PATTERNS = [
    r"^(?P<prefix>(?:name|list|give me|tell me|who (?:are|were))\s+(?:the\s+)?(?:performers|cast(?: members)?|actors|actresses)\s+(?:in|of|for)\s+)(?P<name>.+?)(?P<suffix>)[?!.]*$",
    r"^(?P<prefix>who\s+(?:directed|composed|wrote|produced|edited|distributed)\s+(?:and|or)\s+(?:directed|composed|wrote|produced|edited|distributed)\s+)(?P<name>.+?)(?P<suffix>)[?!.]*$",
    r"^(?P<prefix>(?:what|which)\s+(?:production\s+compan(?:y|ies)|compan(?:y|ies)|studios?)\s+(?:made|produced)\s+)(?P<name>.+?)(?P<suffix>)[?!.]*$",
    r"^(?P<prefix>where\s+(?:was|is|were)\s+)(?P<name>.+?)(?P<suffix>\s+(?:filmed|shot|set|from))[?!.]*$",
    r"^(?P<prefix>how\s+long\s+(?:is|was)\s+)(?P<name>.+?)(?P<suffix>)[?!.]*$",
    r"^(?P<prefix>(?:what|which)\s+(?:genre|language)\s+(?:is|was)\s+)(?P<name>.+?)(?P<suffix>\s+in)?[?!.]*$",
    r"^(?P<prefix>(?:when|what year)\s+(?:did|does|was|is)\s+(?:(?:the\s+)?(?:movie|film)\s+)?)(?P<name>.+?)(?P<suffix>\s+(?:(?:come|came|comes)\s*out|(?:get )?released|premiere\w*))[?!.]*$",
    r"^(?P<prefix>(?:which|what)\s+(?:awards?|prizes?|nominations?)\s+(?:did|has|was)\s+(?:(?:the\s+)?(?:movie|film)\s+)?)(?P<name>.+?)(?P<suffix>\s+(?:receive|win|won|received|nominated for))[?!.]*$",
    r"^(?P<prefix>(?:what|which)\s+countr(?:y|ies)\s+(?:is|was|are|were)\s+)(?P<name>.+?)(?P<suffix>\s+(?:from|produced in|made in))[?!.]*$",
    r"^(?P<prefix>(?:what|which|how many)\s+(?:movies?|films?)\s+did\s+)(?P<name>.+?)(?P<suffix>\s+(?:direct|write|produce|compose|star in|act in|edit))[?!.]*$",
    r"^(?P<prefix>(?:which|what)\s+movies?\s+directed\s+by\s+)(?P<name>.+?)(?P<suffix>\s+(?:has|with)\s+(?:the\s+)?(?:most\s+recent|\w+)\s+release date)[?!.]*$",
    r"^(?P<prefix>(?:what|which)\s+(?:is|was)\s+)(?P<name>.+?)(?P<suffix>\s+(?:based on|adapted from))[?!.]*$",
    r"^(?P<prefix>who\s+(?:starred|stars|acted|appeared)\s+in\s+)(?P<name>.+?)(?P<suffix>)[?!.]*$",
    r"^(?P<prefix>(?:who|which person)\s+\w+\s+(?:(?:the\s+)?(?:screenplay|script|music|score|soundtrack)\s+(?:for|of)\s+)?(?:(?:the\s+)?(?:movie|film)\s+)?)(?P<name>.+?)(?P<suffix>)[?!.]*$",
]
ANCHOR_PATTERNS = [re.compile(p, re.I) for p in ANCHOR_PATTERNS]
EDGE_QUOTES = "\"'‘’“”„‚«»‹›「」『』`"


def discourse_hint(question, matcher, normalize):
    """Bound an explicit topic before interpreting pronouns or internal of/by.

    Only supported question clauses qualify. Unknown whole topics stay unknown;
    their suffixes and the pronoun 'it' must not become substitute movie names.
    """
    starts = r"(?:who|what|which|when|where|how|please|name|list|give|tell|show)\b"
    patterns = [
        rf"^(?P<name>.+)\s*[:—]\s*(?P<question>{starts}.+)$",
        rf"^(?:regarding|concerning|as for|speaking of)\s+(?P<name>.+),\s*(?P<question>{starts}.+)$",
        rf"^(?:I|we)\s+(?:watched|saw|viewed)\s+(?P<name>.+?)(?:\s+(?:yesterday|last night|last week|recently))?\s*[;—]\s*(?P<question>{starts}.+)$",
    ]
    for pattern in patterns:
        match = re.fullmatch(pattern, question, re.I)
        if not match:
            continue
        context = repair_context(normalize("entityanchor " + match["question"]))
        if (
            matcher.match(
                context,
                ordered=bool(
                    re.search(r"\b(?:earliest|latest|oldest|newest|first)\b", context)
                ),
            )
            is not None
        ):
            return match["name"].strip(), context
    return None


def anchor_hint(question, matcher, normalize):
    topic = discourse_hint(question, matcher, normalize)
    if topic:
        return topic
    candidates = []
    for pattern in ANCHOR_PATTERNS:
        match = pattern.fullmatch(question)
        if match:
            candidates.append((match["prefix"], match["name"], match["suffix"] or ""))
    # Relation noun phrases and passive verbs: director of X, written by X, etc.
    for boundary in re.finditer(r"\b(?:of|for|by)\s+", question, re.I):
        prefix = question[: boundary.end()]
        if len(prefix.split()) <= 14:
            candidates.append((prefix, question[boundary.end() :].rstrip("?!."), ""))
    for prefix, surface, suffix in candidates:
        modifier = re.match(r"(?:the\s+)?(\w+)\s+(?:of|for)\s+", surface, re.I)
        if modifier and repair_token(modifier[1].lower()) in {
            "screenplay",
            "script",
            "music",
            "score",
            "soundtrack",
            "photography",
        }:
            prefix += surface[: modifier.end()]
            surface = surface[modifier.end() :]
        # Only explicit parenthesized years are stripped from a name; 1984 and
        # Blade Runner 2049 remain titles, not missing digits to be repaired.
        year = re.search(r"\s+(\((?:18|19|20)\d{2}(?:\D+\d{4})?\))$", surface)
        if year:
            suffix = " " + year[1] + suffix
            surface = surface[: year.start()]
        context = repair_context(normalize(prefix + " entityanchor " + suffix))
        if (
            matcher.match(
                context,
                ordered=bool(
                    re.search(r"\b(?:earliest|latest|oldest|newest|first)\b", context)
                ),
            )
            is None
        ):
            continue
        # An auxiliary alone isn't a relation, even if its apparent name contains
        # one. This check uses only the masked context, never words inside a title.
        surface = surface.strip().strip(EDGE_QUOTES).strip()
        if surface:
            return surface, context
    return None

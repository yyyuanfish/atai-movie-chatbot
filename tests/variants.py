"""Deterministic, meaning-preserving input mutations shared by both test suites.

Only use these on questions with one ASCII single-quoted name. They exercise
presentation noise, not arbitrary edits that could change a movie's identity.
"""

from __future__ import annotations

import html
import re


def punctuation_variants(question: str) -> dict[str, str]:
    match = re.search(r"'([^']+)'", question)
    if match is None:
        raise ValueError("A single-quoted anchor is required for these test variants")
    start, end = match.span()
    name = match[1]

    def quote(left, right):
        return question[:start] + left + name + right + question[end:]

    variants = {
        "double_quotes": quote('"', '"'),
        "curly_double": quote("“", "”"),
        "curly_single": quote("‘", "’"),
        "mixed_double": quote("“", '"'),
        "mixed_single": quote("‘", "'"),
        "guillemets": quote("«", "»"),
        "german_quotes": quote("„", "“"),
        "corner_quotes": quote("「", "」"),
        "double_corner_quotes": quote("『", "』"),
        "backtick_title": quote("`", "`"),
        "markdown_title": quote("**'", "'**"),
        "markdown_question": "**" + question + "**",
        "italic_question": "_" + question + "_",
        "inline_code_question": "`" + question + "`",
        "code_fence_question": "```text\n" + question + "\n```",
        "outer_question_quotes": '"' + question + '"',
        "blockquote_question": "> " + question,
        "nbsp": question.replace(" ", "\u00a0"),
        "narrow_nbsp": question.replace(" ", "\u202f"),
        "tabs_and_newlines": question.replace(" ", "\t\n"),
        "fullwidth": "".join(
            chr(ord(c) + 0xFEE0) if "!" <= c <= "~" else c for c in question
        ),
        "html_entities": html.escape(question, quote=True).replace(" ", "&nbsp;"),
        "escaped_quotes": quote('\\"', '\\"'),
        "repeated_punctuation": "?! " + question.rstrip("?") + "?!?...",
        "dash_separators": question[:start]
        + "— "
        + question[start:end]
        + " – "
        + question[end:],
    }
    for label, char in [
        ("zero_width_space", "\u200b"),
        ("zero_width_nonjoiner", "\u200c"),
        ("zero_width_joiner", "\u200d"),
        ("word_joiner", "\u2060"),
        ("bom", "\ufeff"),
        ("soft_hyphen", "\u00ad"),
    ]:
        # Split every alphabetic word, including relation and entity tokens.
        variants[label] = re.sub(r"(?<=\w)(?=\w)", lambda _: char, question)
    variants["combined"] = (
        "**\ufeff"
        + quote("“", "”").replace(" ", "\u00a0").replace("a", "a\u200b")
        + "?!**"
    )
    return variants


def omission_variants(question: str) -> dict[str, str]:
    """Incomplete typing probes; exact-title collisions must never be forced.

    Check these against the graph as well as the fictional unit-test graph.
    Unlike formatting mutations, spelling edits can become another real name.
    """
    match = re.search(r"'([^']+)'", question)
    if match is None:
        raise ValueError("A single-quoted anchor is required")
    before, name, after = question[: match.start()], match[1], question[match.end() :]
    without_quotes = before + name + after
    words = list(re.finditer(r"[A-Za-z]{4,}", name))
    word = max(words, key=lambda m: len(m[0]))
    pos = word.start() + 1
    missing = name[:pos] + name[pos + 1 :]
    swapped = name[:pos] + name[pos + 1] + name[pos] + name[pos + 2 :]
    variants = {
        "no_question_mark": question.rstrip("?"),
        "no_entity_quotes": without_quotes,
        "no_quotes_or_question_mark": without_quotes.rstrip("?"),
        "missing_open_quote": before + name + "'" + after,
        "missing_close_quote": before + "'" + name + after,
        "missing_close_quote_and_mark": before + "'" + name + after.rstrip("?"),
        "missing_wrapper_colon": question.replace(":", "", 1),
        "lowercase": question.lower(),
        "uppercase": question.upper(),
        "omitted_context_article": re.sub(r"\bthe\s+", "", before, flags=re.I)
        + "'"
        + name
        + "'"
        + re.sub(r"\bthe\s+", "", after, flags=re.I),
        "omitted_auxiliary": re.sub(
            r"\b(?:is|are|did|was|were)\s+", "", before, flags=re.I
        )
        + "'"
        + name
        + "'"
        + after,
        "title_missing_character": before + "'" + missing + "'" + after,
        "unquoted_title_missing_character": before + missing + after,
        "title_swapped_characters": before + "'" + swapped + "'" + after,
        "title_missing_spaces": before + "'" + name.replace(" ", "") + "'" + after,
    }
    typos = [
        ("earliest", "earlest"),
        ("screenplay", "screenply"),
        ("countries", "countris"),
        ("come out", "comeout"),
        ("awards", "awars"),
        ("composer", "compsoser"),
    ]
    for original, typo in typos:
        if original in before + after:
            variants["relation_typo"] = (
                before.replace(original, typo)
                + "'"
                + name
                + "'"
                + after.replace(original, typo)
            )
            variants["unquoted_relation_typo"] = (
                before.replace(original, typo) + name + after.replace(original, typo)
            )
            break
    return variants

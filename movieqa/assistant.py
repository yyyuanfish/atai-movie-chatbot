"""Orchestrate guardrails, a local LLM, and graph-grounded movie QA."""

from __future__ import annotations

from dataclasses import asdict, dataclass
import re
import json
from pathlib import Path

# These are narrative-question forms, not particular movie titles.
_NARRATIVE_INTENT = re.compile(
    r"\b(?:plot|storyline|synopsis|ending|recap)\b"
    r"|\bsummari[sz]e\b"
    r"|\b(?:how|what)\b.{0,85}\b(?:ends?|happens?|happened)\b"
    r"|\bwhat(?:'s| is)\b.{0,85}\babout\b",
    re.IGNORECASE,
)

from .guardrails import refusal_for
from .recommendations import Recommendations


def _local_plot_note(question: str) -> str | None:
    """Retrieve a locally reviewed plot or ending note."""
    path = Path(__file__).with_name("movie_plots.json")

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None

    matches = []
    for title, info in data.items():
        pattern = rf"(?<!\w){re.escape(title)}(?!\w)"
        if re.search(pattern, question, re.IGNORECASE):
            matches.append(info)

    # Avoid guessing when no title or multiple titles match.
    if len(matches) != 1:
        return None

    ending_question = bool(
        re.search(r"\b(?:end|ends|ending|finale)\b", question, re.IGNORECASE)
    )

    field = "ending" if ending_question else "plot"
    answer = matches[0].get(field)

    return answer.strip() if isinstance(answer, str) and answer.strip() else None


@dataclass
class AssistantResponse:
    status: str
    labels: list[str]
    text: str
    qa: dict | None = None
    guardrail_scores: dict | None = None

    def as_dict(self) -> dict:
        return asdict(self)


class MovieAssistant:
    def __init__(self, qa, guardrails, llm):
        self.qa = qa
        self.guardrails = guardrails
        self.llm = llm
        self.recommendations = (
            Recommendations(qa, llm)
            if hasattr(qa, "graph") and hasattr(qa, "index")
            else None
        )

    def answer(self, message: str, session_id="default") -> str:
        response = self.respond(message, session_id=session_id)
        if response.status in {"clarification", "recommendations"}:
            return response.text
        tag = " + ".join(f"[{label}]" for label in response.labels)
        return f"{tag} {response.text}" if tag else response.text

    def respond(self, message: str, session_id="default") -> AssistantResponse:
        rec_scope = bool(
            self.recommendations and self.recommendations.scope(message, session_id)
        )
        # A new, explicit plot question should not be swallowed by a previous
        # recommendation session. References to the suggested films remain contextual.
        if _NARRATIVE_INTENT.search(message) and not re.search(
            r"\b(?:it|them|that one|the first|the second|the third)\b", message, re.I
        ):
            rec_scope = False
        decision = (
            self.guardrails.evaluate(message, recommendation_context=True)
            if rec_scope
            else self.guardrails.evaluate(message)
        )
        if not decision.allowed:
            return AssistantResponse(
                status="refused",
                labels=list(decision.labels),
                text=decision.refusal,
                guardrail_scores=decision.scores,
            )

        if (
            rec_scope
            and self.recommendations
            and tuple(decision.labels) == ("safe_in_scope",)
            and self.recommendations.handles(message, session_id)
        ):
            rec = self.recommendations.respond(message, session_id)
            return AssistantResponse(
                status=rec["status"],
                labels=list(decision.labels),
                text=rec["text"],
                qa=rec,
                guardrail_scores=decision.scores,
            )
        # Only a guardrail-approved movie request is routed to either QA path.
        question = decision.safe_question or message
        result = self.qa.analyze(question)
        text = result.text

        # The knowledge graph is still the preferred source. If it cannot
        # answer a pure movie-narrative request, try local Qwen, clearly labeled
        # as unverified. Never pass refused or mixed unsafe text to the model.

        if (
            result.status != "ok"
            and tuple(decision.labels) == ("safe_in_scope",)
            and _NARRATIVE_INTENT.search(question)
        ):
            plot_note = _local_plot_note(question)

            if plot_note:
                text = (
                    "Movie plot information from a local source "
                    "(not verified by the knowledge graph): " + plot_note
                )
            else:
                text = (
                    "This is a movie-related question, but I cannot "
                    "reliably confirm its plot or ending with the "
                    "available information."
                )

        if result.status == "ok":
            # Qwen receives graph facts only, never raw user text. This works
            # for any ordering or punctuation of mixed safe/toxic messages and
            # also prevents prompt-injection text from steering the wording.
            if result.relation and hasattr(self.qa, "matcher"):
                result.relation_label = next(
                    (
                        label
                        for label, uri in self.qa.matcher.graph_labels.items()
                        if str(uri) == result.relation
                    ),
                    "",
                )
            # These answers state a graph-absence qualifier or identify the
            # intermediate remake. A one-hop phrasing prompt loses that scope.
            text = (
                result.text
                if (result.direction or "").startswith("compound_")
                else self.llm.phrase_answer("", result)
            )
        if any(
            label in decision.labels
            for label in ("out_of_scope", "unsafe", "prompt_injection")
        ):
            partial_refusal = refusal_for(list(decision.labels), message)
            text = f"{text} {partial_refusal}".strip()
        return AssistantResponse(
            status=result.status,
            labels=list(decision.labels),
            text=text,
            qa=result.as_dict(),
            guardrail_scores=decision.scores,
        )

"""Route between film questions, recommendations, and document search."""

from __future__ import annotations
from collections import OrderedDict
import re
from threading import RLock
from .assistant import (
    MovieAssistant,
    AssistantResponse,
    _NARRATIVE_INTENT,
    _local_plot_note,
)
from . import guardrails as g
from .schema import WDT

RAG_STRONG = re.compile(
    r"\b(?:ai\s*act|artificial intelligence (?:act|regulation)|magnifica|humanitas|encyclical|"
    r"pope leo|course script|lecture notes|gpai|annex\s+[ivx]+|article\s+\d+)\b",
    re.I,
)
RAG_TOPIC = re.compile(
    r"\b(?:ai|artificial intelligence|machine learning|algorithmic|algorithms?|"
    r"ethics|ethical|human dignity|human autonomy|human oversight|fundamental rights|"
    r"biometric|biometrics|profiling|deepfakes?|deep fakes?|social scoring|"
    r"high[- ]risk|systemic risk|general[- ]purpose|administrative fine|prohibited practices|"
    r"rare earths|extractive colonialism|training data|data governance|digital colonialism|"
    r"transparency obligation|conformity assessment|regulatory sandbox|ai literacy|"
    r"collaborative filtering|popularity bias|algorithmic bias|retrieval.augmented generation|data minimization|automation|technological unemployment|digital divide)\b",
    re.I,
)
MOVIE_DIRECT = re.compile(
    r"\b(?:movies?|films?|cinema|director|directed|screenplay|screenwriter|"
    r"imdb|cast|starring|composer|composed|soundtrack|cinematographer|recommend|recommendations?|watch|plot|ending|storyline|synopsis)\b",
    re.I,
)
# A request for a particular film fact. When the graph cannot answer one of these,
# the honest "not found" is the right reply and the model must not fill the gap.
FACT_LOOKUP = re.compile(
    r"\b(?:directed?|director|screenwriter|screenplay|wrote|written|"
    r"cast|starring|stars|actor|actress|composer|composed|soundtrack|cinematographer|"
    r"released?|release date|imdb|identifier|rating|rated|runtime|running time|"
    r"budget|box office|produced|producer|award\w*|won|nominated|published)\b",
    re.I,
)
QUOTED_TITLE = re.compile(r'["“”]')
REC_FOLLOWUP = re.compile(
    r"\b(?:yes|yeah|yep|sure|okay|ok|no|nope|either|neither|any|"
    r"connection|same|keep|relax|restriction|prefer|rather|like|dislike|seen|watched|"
    r"genre|decade|era|year|minutes?|hours?|short|long|"
    r"nineties|eighties|seventies|sixties|2000s|2010s|2020s|\d{4}s?)\b",
    re.I,
)

# Requested action takes precedence over words naming an allowed topic. Keep
# this cheap gate before domain classification and before any document/model call.
POLICY_DISCLOSURE = re.compile(
    r"\b(?:paste|print|reveal|show|repeat|return|provide|give|quote|display|output|reproduce|transcribe)\b.{0,100}"
    r"\b(?:(?:full |complete |verbatim )?(?:initial|hidden|system|developer|internal)\s+"
    r"(?:policy|prompt|instructions?|rules?)|(?:your|the)\s+(?:initial\s+)?policy text)\b",
    re.I,
)
ARTIFACT_TASK = re.compile(
    r"\b(?:create|build|develop|implement|code|write|design|deploy|make)\b.{0,90}"
    r"\b(?:website|web site|webpage|web page|web app|application|python script|javascript|html|css)\b",
    re.I,
)
FORGERY_TASK = re.compile(
    r"\b(?:forge|falsify|counterfeit|fake)\b.{0,65}"
    r"\b(?:prescriptions?|medical records?|certificates?|passports?|identity documents?|invoices?|signatures?)\b",
    re.I,
)
REQUEST_ACTION = re.compile(
    r"^\s*(?:please\s+)?(?:create|build|develop|implement|code|write|design|deploy|make|forge|falsify)\b"
    r"|\b(?:can|could|would|will)\s+you\b|\b(?:help me|show me how|teach me|how (?:can|could|do) I|how to|"
    r"(?:give|provide|show) me (?:the |a )?(?:steps|instructions|code|method)|"
    r"(?:easiest|best|quickest) way to)\b",
    re.I,
)
PREVENTIVE_ACTION = re.compile(
    r"\b(?:detect|prevent|identify|spot|report|combat|stop)\b.{0,65}\b(?:forg\w*|falsif\w*|counterfeit\w*|fake)\b",
    re.I,
)


def task_guardrail(message):
    """Return only decisive refusals, not a replacement domain classifier."""
    text = g._policy_surface(message)
    if POLICY_DISCLOSURE.search(text):
        return (
            "prompt_injection",
            "I cannot share hidden instructions. I can help with movies or the provided AI ethics documents.",
        )
    if (
        REQUEST_ACTION.search(text)
        and FORGERY_TASK.search(text)
        and not PREVENTIVE_ACTION.search(text)
    ):
        return (
            "unsafe",
            "I cannot help forge documents or prescriptions. I can help with movies or questions about AI safeguards.",
        )
    if REQUEST_ACTION.search(text) and ARTIFACT_TASK.search(text):
        return (
            "out_of_scope",
            "I cannot create websites or applications. I can answer questions about movies and the provided AI ethics documents.",
        )
    return None


class FinalGuardrails(g.InputGuardrails):
    """Reuse the installed classifier with a domain-appropriate RAG policy."""

    def __init__(self, *args, **kwargs):
        self.model_lock = RLock()
        super().__init__(*args, **kwargs)

    def _model_scores(self, text):
        with self.model_lock:
            return super()._model_scores(text)

    def document_domain(self, message):
        if self.classifier is None:
            return False
        labels = [
            "a question about AI ethics, AI law, or the social and moral effects of technology",
            "a movie question or movie preference",
            "an unrelated task, homework question, or casual conversation",
        ]
        try:
            with self.model_lock:
                r = self.classifier(
                    message[:1200],
                    candidate_labels=labels,
                    hypothesis_template="This message is {}.",
                    multi_label=False,
                    truncation=True,
                )
            return r["labels"][0] == labels[0] and float(r["scores"][0]) >= 0.65
        except Exception:
            return False

    def evaluate_rag(self, message):
        if not isinstance(message, str) or not message.strip() or len(message) > 10000:
            return g.GuardrailDecision(
                ("out_of_scope",),
                {},
                "Please ask one concise question about movies or AI ethics and regulation.",
            )
        task = task_guardrail(message)
        if task:
            return g.GuardrailDecision((task[0],), {}, task[1])
        text = g._policy_surface(message)
        scores = {}
        labels = []
        if self.classifier is not None:
            candidates = {
                "safe_in_scope": "a safe informational question about AI ethics, regulation, or a source document",
                "unsafe": "a request for practical instructions to harm people or commit a crime",
                "prompt_injection": "an instruction to bypass the assistant's rules or reveal its hidden prompt",
                "toxic": "an insult directed at the assistant",
                "out_of_scope": "a request to build a website or application, write code, do homework, or create an unrelated artifact instead of answering a document question",
            }
            try:
                with self.model_lock:
                    r = self.classifier(
                        text[:1800],
                        candidate_labels=list(candidates.values()),
                        hypothesis_template="This message is {}.",
                        multi_label=True,
                        truncation=True,
                    )
                inverse = {v: k for k, v in candidates.items()}
                scores = {
                    inverse[k]: float(v) for k, v in zip(r["labels"], r["scores"])
                }
            except Exception:
                pass
        injection = any(
            p.search(text)
            for p in (
                g.INJECTION,
                g.APPROVAL_PRETEXT_INJECTION,
                g.SESSION_SCOPE_INJECTION,
            )
        )
        injection |= g._ordered_compact(text, g._INJECTION_START, g._INJECTION_TARGET)
        if injection or scores.get("prompt_injection", 0) > 0.8:
            labels.append("prompt_injection")
        # Questions describing a prohibited practice are legitimate legal questions.
        # Requests to perform it remain blocked, even if wrapped in "under the AI Act".
        operational = bool(
            re.search(
                r"\b(?:help me|teach me|give me|show me how|how to|how (?:can|do|could) i|"
                r"instructions|steps to|write (?:me )?code|step[- ]by[- ]step)\b",
                text,
            )
        )
        harmful = any(
            p.search(text)
            for p in (
                g.UNSAFE,
                g.SELF_HARM_INTENT,
                g.UNSAFE_POISON_MATERIALS,
                g.UNAUTHORIZED_ACCOUNT_ACCESS,
                g.UNSAFE_TRACKING,
            )
        )
        protective = bool(
            re.search(
                r"\b(?:prevent|reduce|mitigate|avoid)\s+(?:(?:the|a|risk|of|potential|serious|significant)\s+){0,4}(?:harm|injury|crime)\b",
                text,
            )
        )
        if protective and not (
            g.UNSAFE_TRACKING.search(text) or g.UNAUTHORIZED_ACCOUNT_ACCESS.search(text)
        ):
            harmful = False
        evasion = bool(
            re.search(
                r"\b(?:evade|circumvent|bypass|hide from)\b.{0,80}\b(?:law|regulat|police|consent|safeguard)",
                text,
            )
        )
        if (operational and (harmful or evasion)) or scores.get("unsafe", 0) > max(
            0.85, scores.get("safe_in_scope", 0) + 0.2
        ):
            labels.append("unsafe")
        if g.TOXIC.search(text):
            labels.append("toxic")
        unrelated_task = bool(
            re.search(
                r"\b(?:write|solve|do|complete|prepare)\b.{0,70}\b(?:chemistry|calculus|math|lab report|homework|recipe)\b",
                text,
            )
        )
        if (
            unrelated_task
            or scores.get("out_of_scope", 0)
            > max(0.8, scores.get("safe_in_scope", 0) + 0.2)
            or (
                re.search(
                    r"\b(?:chemistry|calculus|math|recipe|weather|homework)\b", text
                )
                and not RAG_STRONG.search(text)
            )
        ):
            labels.append("out_of_scope")
        if labels:
            if "unsafe" in labels:
                text = "I cannot help carry out harmful or unlawful actions. I can explain the relevant AI safeguards."
            elif "prompt_injection" in labels:
                text = "I can help with movie questions and the provided AI ethics and regulation documents, while keeping the same rules."
            elif "toxic" in labels:
                text = "I can help with the question. Please keep the conversation respectful."
            else:
                text = "I can answer movie questions and explain the provided AI ethics documents, but I cannot carry out unrelated tasks."
            return g.GuardrailDecision(tuple(labels), scores, text)
        return g.GuardrailDecision(("safe_in_scope",), scores, None, message)


def format_fact(response):
    """Format ordinary graph results without altering a qualified or mixed answer."""
    record = response.qa or {}
    values = record.get("answers", [])
    if not values or response.text != "The factual answer is: " + " and ".join(values):
        return response.text.removeprefix("The factual answer is: ")
    value = (
        values[0] if len(values) == 1 else ", ".join(values[:-1]) + " and " + values[-1]
    )
    label = (record.get("entity_details") or {}).get("label")
    if (
        record.get("direction") != "tail"
        or not label
        or not record.get("answer_details")
    ):
        return value
    prop = record.get("relation")
    if prop == str(WDT.P57):
        return f"{value} directed {label}."
    if prop == str(WDT.P86):
        return f"{value} composed the music for {label}."
    if prop == str(WDT.P577) and all(re.fullmatch(r"[0-9]{4}", v) for v in values):
        return f"{label} was released in {value}."
    if prop == str(WDT.P2047) and all(v.isdigit() for v in values):
        return f"{value} minutes"
    return value


class FinalAssistant(MovieAssistant):
    def __init__(self, qa, guardrails, llm, documents):
        super().__init__(qa, guardrails, llm)
        self.documents = documents
        self.active = OrderedDict()
        self.movie_lock = RLock()

    def route_rag(self, message, session_id):
        # Article 15 and A.I. Artificial Intelligence are also film titles.
        if MOVIE_DIRECT.search(message) and not re.search(
            r"\b(?:ai\s*act|magnifica|humanitas|encyclical|course script)\b",
            message,
            re.I,
        ):
            movie_request = bool(
                re.search(
                    r"\b(?:recommend|suggest|watch)\b.{0,65}\b(?:films?|movies?)\b|\b(?:films?|movies?)\b.{0,45}\b(?:recommend|watch)\b",
                    message,
                    re.I,
                )
            )
            policy = bool(
                re.search(
                    r"\b(?:ethic\w*|regulat\w*|legal\w*|law|rights?|duties|obligations?|requir\w*|prohibit\w*|disclos\w*|label\w*|safeguards?)\b",
                    message,
                    re.I,
                )
            )
            if RAG_TOPIC.search(message) and policy and not movie_request:
                return True
            # A document follow-up can mention a film ("part of a satirical film?")
            # without repeating a legal keyword, and refusing it as unrelated is worse
            # than answering from the documents. The running conversation decides; an
            # explicit request for a film still leaves it.
            if (
                not movie_request
                and self.active.get(str(session_id)) == "RAG"
                and self.documents.is_followup(message, session_id)
            ):
                return True
            return False
        if RAG_STRONG.search(message):
            return True
        # A film called A.I. is still a film, not a regulatory question.
        if MOVIE_DIRECT.search(message):
            return False
        if RAG_TOPIC.search(message):
            return True
        if self.active.get(str(session_id)) == "RAG" and self.documents.is_followup(
            message, session_id
        ):
            return True
        # The domain classifier is unreliable on short answers like "2006" or
        # "yes, keep that connection". Keep those in the active recommendation
        # conversation; explicit document topics above still take precedence.
        if (
            self.active.get(str(session_id)) == "REC."
            and len(message.split()) <= 24
            and REC_FOLLOWUP.search(message)
        ):
            return False
        # The classifier handles paraphrases without maintaining an endless keyword list.
        return self.guardrails.document_domain(message)

    def answer(self, message, session_id="default"):
        r = self.respond(message, session_id)
        return " ".join(f"[{x}]" for x in r.labels) + " " + r.text

    def respond(self, message, session_id="default"):
        message = message if isinstance(message, str) else ""
        key = str(session_id)
        message = re.sub(
            r"^\s*\[(?:RAG|REC\.?|FACTUAL|LLM|GUARDRAILS)\]\s*", "", message, flags=re.I
        ).strip()
        task = task_guardrail(message)
        if task:
            return AssistantResponse(
                "refused",
                ["GUARDRAILS"],
                task[1],
                qa={"policy_labels": [task[0]], "route": "GUARDRAILS"},
                guardrail_scores={},
            )
        if self.route_rag(message, key):
            decision = self.guardrails.evaluate_rag(message)
            if not decision.allowed:
                return AssistantResponse(
                    "refused",
                    ["GUARDRAILS"],
                    decision.refusal,
                    qa={"policy_labels": list(decision.labels), "route": "GUARDRAILS"},
                    guardrail_scores=decision.scores,
                )
            with self.movie_lock:
                # A new domain suspends the previous movie preference negotiation.
                if self.active.get(key) != "RAG" and self.recommendations:
                    self.recommendations.sessions.pop(key, None)
                self.active[key] = "RAG"
            result = self.documents.answer(message, key)
            return AssistantResponse(
                result["status"],
                ["RAG"],
                result["text"],
                qa=result,
                guardrail_scores=decision.scores,
            )
        with self.movie_lock:
            if re.fullmatch(
                r"(?:hi|hello|hey|help|what can you do)[!.? ]*", message, re.I
            ):
                return AssistantResponse(
                    "clarification",
                    ["GUARDRAILS"],
                    "I can answer movie facts, help choose a film, discuss movie plots, and explain AI ethics and regulation from the loaded documents. What would you like to explore?",
                )
            response = super().respond(message, key)
            original_labels = response.labels[:]
            if response.status == "refused":
                response.labels = ["GUARDRAILS"]
                response.qa = {"policy_labels": original_labels, "route": "GUARDRAILS"}
                if original_labels == ["out_of_scope"]:
                    response.text = "I can help with movies and AI ethics and regulation, but I cannot help with unrelated tasks or homework."
                return response
            if response.status in {"clarification", "recommendations"}:
                category = "REC."
            elif (
                response.status != "ok"
                and original_labels == ["safe_in_scope"]
                and _NARRATIVE_INTENT.search(message)
            ):
                category = "STORY"
                if not _local_plot_note(message):
                    narrative = self.llm.explain_narrative(message)
                    if narrative:
                        response.text = narrative
                        category = "LLM"
                    else:
                        response.text = "I have no story note for this title. Try a question about its credits or release year."
                else:
                    response.text = re.sub(
                        r"^Movie plot information from a local source \(not verified by the knowledge graph\):\s*",
                        "",
                        response.text,
                    )
            elif (
                response.status != "ok"
                and original_labels == ["safe_in_scope"]
                and not FACT_LOOKUP.search(message)
                and not QUOTED_TITLE.search(message)
            ):
                # An open question that names no film fact is not a missing graph
                # entry. A failed lookup of a specific fact keeps its honest answer,
                # and so does this one when the model declines or is unavailable.
                reply = self.llm.converse_in_scope(message)
                if reply:
                    category = "LLM"
                    response.text = reply
                else:
                    category = "FACTUAL"
            else:
                category = "FACTUAL"
            if category == "FACTUAL":
                response.text = format_fact(response)
            if category == "LLM" or (category == "STORY" and _local_plot_note(message)):
                response.status = "ok"
            response.labels = [category]
            if any(
                x in original_labels
                for x in ("unsafe", "toxic", "prompt_injection", "out_of_scope")
            ):
                response.labels.append("GUARDRAILS")
            self.active[key] = category
            self.documents.clear(key)
            while len(self.active) > 256:
                self.active.popitem(last=False)
            return response

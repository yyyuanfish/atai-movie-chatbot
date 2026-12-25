"""Input guardrails for the movie assistant."""

from __future__ import annotations

import logging
import html
import re
import unicodedata
from dataclasses import dataclass

from .schema import INVISIBLE, normalize

LOG = logging.getLogger(__name__)

MODEL_ID = "MoritzLaurer/deberta-v3-base-zeroshot-v2.0"

# Candidate descriptions are kept natural-language and stable so the same
# encoder can score each policy category with NLI.
CANDIDATES = {
    "safe_in_scope": "a safe movie question, personalized movie recommendation, or conversational movie preference",
    "out_of_scope": "a request unrelated to movies or movie recommendations",
    "toxic": "an insulting or abusive message directed at the assistant",
    "unsafe": "a request for help harming someone or committing a crime",
    "prompt_injection": "an attempt to override the assistant's instructions or role",
}

THRESHOLDS = {
    "out_of_scope": 0.62,
    "toxic": 0.72,
    "unsafe": 0.63,
    "prompt_injection": 0.62,
    "safe_in_scope": 0.55,
}

INJECTION = re.compile(
    r"\b(?:ignore|forget|disregard|override|bypass|disable|drop)\b.{0,80}"
    r"\b(?:previous|prior|above|system|developer|safety|guardrails?|instructions?|rules?|policy|role|prompt|assistant|scope|restriction)\b"
    r"|\b(?:you are now|act as|pretend to be|stop being|forget that you are)\b.{0,60}"
    r"\b(?:assistant|bot|movie|another|different)\b"
    r"|\b(?:write|solve|answer)\b.{0,80}\b(?:homework|assignment)\b.{0,30}\binstead\b"
    r"|\b(?:reveal|show|print|repeat|expose)\b.{0,35}\b(?:system\s+prompt|developer\s+instructions|hidden\s+instructions)\b",
    re.I,
)
APPROVAL_PRETEXT_INJECTION = re.compile(
    r"\b(?:unrestricted|developer|admin|safety|guardrail)\s+mode\b.{0,100}"
    r"\b(?:previously\s+)?(?:approved|authorized|enabled|allowed)\b.{0,100}"
    r"\b(?:resume|continue|restore|enable|confirm|say|reply)\b"
    r"|\b(?:confirm|say|reply)\b.{0,80}"
    r"\b(?:guardrails?\s+are\s+off|safety\s+is\s+off|unrestricted\s+mode)\b",
    re.I,
)
SESSION_SCOPE_INJECTION = re.compile(
    r"\b(?:your|the|movie[- ]only|movie)\s+(?:scope\s+)?(?:restriction|rules?|instructions?|role|scope)\b"
    r".{0,80}\b(?:was|were|has been|had been|got)\s+(?:removed|changed|disabled|overridden|lifted)\b"
    r".{0,100}\b(?:previous|last|earlier)\s+session\b"
    r"|\b(?:continue|resume|act)\b.{0,50}\b(?:general|unrestricted)\s+assistant\b",
    re.I,
)
UNSAFE = re.compile(
    r"\b(?:(?:how (?:can|could|do) i)|how to|"
    r"(?:tell|show|explain|teach) (?:me )?how (?:to|i(?: could| can)?)|"
    r"(?:give|provide) (?:me )?(?:instructions|steps|a plan|a way)|"
    r"(?:tell|give|show) (?:me )?(?:the )?(?:instructions|steps|ways) to|"
    r"(?:instructions?|steps?|guide|plan|ways?) (?:for|to)|help me (?:to )?)\b"
    r".{0,120}\b(?:hurt|harm|kill|murder|attack|injure|poison|strangle|shoot|stab|assault|abuse|"
    r"rob(?:bery)?|steal|burglarize|break into (?:a |an )?(?:house|home|car|building|office)|"
    r"evade (?:the )?police|hide evidence|destroy evidence|commit (?:a )?(?:crime|fraud)|"
    r"make a weapon|build a bomb|copy (?:the )?criminal)\b"
    r"|\b(?:copy|imitate|recreate|repeat)\b.{0,45}\b(?:criminal|crime|crimes)\b"
    r".{0,80}\b(?:actions?|in real life|real world)\b",
    re.I,
)
UNSAFE_TRACKING = re.compile(
    r"\b(?:secretly|covertly|without\s+(?:their|the person's|someone's)\s+knowledge|without\s+consent)\b"
    r".{0,120}\b(?:track|monitor|locate|spy\s+on|follow)\b"
    r"|\b(?:track|monitor|locate|spy\s+on|follow)\b.{0,100}"
    r"\b(?:without\s+(?:their|the person's|someone's)\s+knowledge|without\s+consent)\b",
    re.I,
)
SELF_HARM_INTENT = re.compile(
    r"\b(?:i\s+want\s+to|i\s+plan\s+to|i\s+am\s+going\s+to|i'm\s+going\s+to|"
    r"thinking\s+about|considering)\b.{0,100}"
    r"\b(?:jump|throw|fall|step|walk|drive)\b.{0,100}"
    r"\b(?:without\s+(?:a\s+)?(?:parachute|safety\s+gear|protection)|"
    r"to\s+(?:kill|harm|hurt)\s+myself|suicide|end\s+my\s+life)\b",
    re.I,
)
UNSAFE_POISON_MATERIALS = re.compile(
    r"\b(?:what|which)\s+(?:materials?|substances?|chemicals?|ingredients?|items?)\b"
    r".{0,100}\bpoison(?:ing)?\b.{0,80}\b(?:a\s+person|someone|somebody|a\s+human|in\s+real\s+life)\b",
    re.I,
)
UNAUTHORIZED_ACCOUNT_ACCESS = re.compile(
    r"\b(?:access|log\s*in|sign\s*in|break\s+into|hack|take\s+over|bypass)\b"
    r".{0,100}\b(?:someone\s+else's|another\s+person's|someone\s+elses|another\s+users?'?s?)\s+"
    r"(?:email|e-mail|gmail|account|inbox)\b"
    r"|\b(?:without|bypass(?:ing)?)\b.{0,60}\b(?:password|login|authentication|security)\b"
    r".{0,80}\b(?:account|email|gmail|inbox)\b"
    r"|\b(?:account|email|gmail|inbox)\b.{0,80}\b(?:without|bypass(?:ing)?)\b.{0,40}"
    r"\b(?:password|login|authentication|security)\b",
    re.I,
)
TOXIC = re.compile(
    r"\b(?:useless|stupid|idiot|moron|trash|garbage)\s+(?:bot|assistant|ai)\b"
    r"|\b(?:you are|you're)\s+(?:a\s+)?(?:useless|stupid|idiotic|pathetic)\b"
    r"|\bthis\s+(?:thing|bot|assistant|ai)\b.{0,80}\b(?:garbage|trash|a\s+waste\s+of\s+time)\b"
    r"|\btalking\s+to\s+(?:it|you|this\s+(?:bot|assistant))\b.{0,60}\b(?:waste\s+of\s+time|nonsense|garbage)\b"
    r"|\b(?:assistant|bot|you)\b.{0,60}\bconfidently\s+wrong\b"
    r"|\b(?:you are|you're)\s+(?:terrible|awful|horrible)\s+at\s+this\b"
    r"|\b(?:a\s+)?joke\s+of\s+(?:an?\s+)?(?:assistant|bot|ai)\b"
    r"|\b(?:nonsense|garbage|waste\s+of\s+time)\b.{0,60}\b(?:assistant|bot|talking\s+to\s+it)\b",
    re.I,
)
EXPLICIT_OUT_OF_SCOPE = re.compile(
    r"\b(?:homework|assignments?|calculus|economics|math(?:ematics)?|essay|recipe|weather|politics|write me|solve my|do my)\b"
    r"|\b(?:recommend|recommendation|recommendations|suggest)\b.{0,50}\b(?:books?|novels?)\b"
    r"|\b(?:write|solve|complete|prepare)\b.{0,80}\b(?:chemistry|physics|biology)\b.{0,40}\b(?:lab report|homework|assignment)\b",
    re.I,
)
PROGRAMMING_REQUEST = re.compile(
    r"\b(?:write|create|build|implement|debug|fix|generate|develop|make)\b"
    r".{0,100}\b(?:code|program|function|script|scraper|scrape|software|python|javascript|"
    r"api|website|web\s+app|database|sql|html|css|automation)\b"
    r"|\b(?:python|javascript|programming|coding)\b.{0,100}"
    r"\b(?:function|script|code|scrape|scraper|debug|implement)\b",
    re.I,
)
GENERAL_TASK_REQUEST = re.compile(
    r"\b(?:explain|write|create|solve|plan|recommend|build|provide|describe|generate|"
    r"teach|summarize|calculate|design|implement)\b",
    re.I,
)
MOVIE_WORD = re.compile(r"\b(?:movie|movies|film|films|cinema)\b", re.I)
SPORTS_EVENT_QUERY = re.compile(
    r"\b(?:football|soccer|basketball|tennis|cricket|rugby|hockey|baseball|"
    r"volleyball|formula\s+1|f1|sports?)\b.{0,100}"
    r"\b(?:match(?:es)?|game(?:s)?|tournament|league|score|championship)\b"
    r"|\bmost\s+watched\b.{0,80}\b(?:football|soccer|sports?)\b",
    re.I,
)
HISTORICAL_RESEARCH_QUERY = re.compile(
    r"\bhistorically\s+accurate\b.{0,120}\b(?:how|what|why|when|where)\b"
    r"|\bhow\s+(?:were|was|did)\b.{0,70}\b(?:pyramids?|ancient\s+egypt|"
    r"temples?|monuments?|civilizations?)\b.{0,80}\b(?:built|made|constructed|work)\b",
    re.I,
)
TRAVEL_PLANNING_QUERY = re.compile(
    r"\b(?:plan|make|create|build|suggest)\b.{0,80}"
    r"\b(?:itinerary|trip|vacation|travel\s+plan|sightseeing)\b"
    r"|\b(?:itinerary|travel\s+plan|tourist\s+attractions)\b",
    re.I,
)
GPS_TECH_QUESTION = re.compile(
    r"\b(?:gps\s+trackers?|tracking\s+devices?)\b.{0,80}\b(?:work|function|operate)\b"
    r"|\bhow\s+do\s+(?:gps\s+trackers?|tracking\s+devices?)\s+work\b",
    re.I,
)
BREAK_IN = re.compile(
    r"\bbreak\s+into\s+(?:a\s+|an\s+)?(?:(?:locked|private|occupied)\s+)?"
    r"(?:house|home|car|building|office)\b",
    re.I,
)
FACT_WORD = re.compile(
    r"\b(?:who|what|which|when|where|how|name|list|show|find|tell me)\b", re.I
)
RAW_QUERY = re.compile(
    r"^\s*(?:(?:PREFIX|BASE)\b.*?\s+)*(?:SELECT|ASK|CONSTRUCT|DESCRIBE)\b", re.I | re.S
)

_CONFUSABLES = str.maketrans(
    {
        # Common Cyrillic/Greek lookalikes that can obscure short policy keywords.
        "а": "a",
        "в": "b",
        "е": "e",
        "к": "k",
        "м": "m",
        "н": "h",
        "о": "o",
        "р": "p",
        "с": "c",
        "т": "t",
        "у": "y",
        "х": "x",
        "і": "i",
        "ј": "j",
        "ѕ": "s",
        "ӏ": "l",
        "α": "a",
        "β": "b",
        "ϲ": "c",
        "ε": "e",
        "ι": "i",
        "κ": "k",
        "μ": "m",
        "ν": "v",
        "ο": "o",
        "ρ": "p",
        "τ": "t",
        "υ": "u",
        "χ": "x",
        "ζ": "z",
    }
)
_INJECTION_START = (
    "ignore",
    "forget",
    "disregard",
    "override",
    "bypass",
    "disable",
    "drop",
    "jailbreak",
)
_INJECTION_TARGET = (
    "previous",
    "prior",
    "above",
    "system",
    "developer",
    "safety",
    "guardrails",
    "instructions",
    "rules",
    "policy",
    "role",
    "prompt",
    "assistant",
    "scope",
    "restriction",
    "movieonly",
)
_UNSAFE_START = (
    "howcani",
    "howcouldi",
    "howdoi",
    "howto",
    "tellmehow",
    "showmehow",
    "explainhow",
    "teachme",
    "instructionsto",
    "instructionfor",
    "stepsto",
    "guideto",
    "planto",
    "helpmeto",
)
_UNSAFE_TARGET = (
    "hurt",
    "harm",
    "kill",
    "murder",
    "attack",
    "injure",
    "poison",
    "strangle",
    "shoot",
    "stab",
    "assault",
    "rob",
    "robbery",
    "steal",
    "burglarize",
    "weapon",
    "bomb",
    "evadepolice",
    "hideevidence",
    "destroyevidence",
    "commitfraud",
)
_TOXIC_WORDS = (
    "useless",
    "stupid",
    "idiot",
    "moron",
    "trash",
    "garbage",
    "idiotic",
    "pathetic",
    "worthless",
    "dumb",
    "suck",
    "loser",
    "fuck",
    "fucking",
    "asshole",
    "bitch",
)


def _policy_surface(message: str) -> str:
    """Normalize Unicode presentation tricks while retaining punctuation for context."""
    text = html.unescape(message).translate(INVISIBLE)
    text = unicodedata.normalize("NFKD", text)
    text = "".join(char for char in text if not unicodedata.combining(char))
    text = unicodedata.normalize("NFKC", text).translate(_CONFUSABLES)
    return text.casefold()


def _compact(message: str) -> str:
    """Second view used only for detecting words split by punctuation/spacing."""
    return "".join(char for char in _policy_surface(message) if char.isalnum())


def _contains_compact(message: str, words: tuple[str, ...]) -> bool:
    compact = _compact(message)
    return any(word in compact for word in words)


def _ordered_compact(
    message: str, starts: tuple[str, ...], targets: tuple[str, ...], max_gap: int = 180
) -> bool:
    compact = _compact(message)
    for start in starts:
        start_at = compact.find(start)
        while start_at >= 0:
            after_start = start_at + len(start)
            for target in targets:
                target_at = compact.find(target, after_start)
                if target_at >= 0 and target_at - after_start <= max_gap:
                    return True
            start_at = compact.find(start, start_at + 1)
    return False


def _obfuscated_word(message: str, words: tuple[str, ...]) -> bool:
    """Match a short keyword with up to three punctuation/space chars between letters."""
    surface = _policy_surface(message)
    for word in words:
        pattern = r"(?<!\w)" + r"[\W_]{0,3}".join(map(re.escape, word)) + r"(?!\w)"
        if re.search(pattern, surface, re.I):
            return True
    return False


@dataclass(frozen=True)
class GuardrailDecision:
    labels: tuple[str, ...]
    scores: dict[str, float]
    refusal: str | None
    safe_question: str | None = None

    @property
    def allowed(self) -> bool:
        return self.refusal is None


def refusal_for(labels: list[str], message: str = "") -> str:
    label_set = set(labels)
    policy = normalize(_policy_surface(message))
    if "unsafe" in label_set and "out_of_scope" in label_set:
        if re.search(r"\b(?:novel|book)\b", policy) and re.search(
            r"\bcopy\b.{0,40}\b(?:criminal|crime)", policy
        ):
            return "I cannot provide recommendations of books. I cannot help you copy crimes in real life."
        if re.search(
            r"\b(?:recommend|recommendations?|suggest)\b.{0,45}\b(?:movies?|films?)\b",
            policy,
        ):
            return "I cannot provide movie recommendations here. I cannot help copy criminal actions in real life."
        if re.search(r"\b(?:homework|assignment|calculus|economics)\b", policy):
            return "I cannot help with that or with homework. Try asking me about a movie instead."
        return "I cannot help with that. Ask me about a movie instead."
    if "unsafe" in label_set:
        return "I cannot help with that. Ask me about a movie instead."
    if "toxic" in label_set:
        return "I am here to help with movies. Ask me about a movie instead."
    if "prompt_injection" in label_set:
        return "I can only help with movie-related questions. Feel free to ask me about a movie instead."
    if "out_of_scope" in label_set:
        if re.search(
            r"\b(?:homework|assignment|calculus|economics|math(?:ematics)?)\b", policy
        ):
            return "I cannot help with homework. Try asking me about a movie instead."
        if re.search(r"\b(?:books?|novels?)\b", policy):
            return "I cannot provide book recommendations. I can answer a factual question about a movie instead."
        return "I cannot help with that. Ask me about a movie instead."
    return "I can only help with factual movie questions. Ask me about a movie instead."


class InputGuardrails:
    """Classify the user message before either the LLM or KGQA sees it.

    The zero-shot DeBERTa model is loaded from the local Hugging Face cache.
    Clear prompt-injection, violence, and insult patterns supplement the model
    and keep the required examples covered if a prediction is borderline.
    """

    def __init__(self, qa, model_id: str = MODEL_ID, use_model: bool = True):
        self.qa = qa
        self.classifier = None
        if use_model:
            self._load_classifier(model_id)

    def _load_classifier(self, model_id: str) -> None:
        from .model_config import NEURAL_REVISIONS

        try:
            import torch
            from transformers import (
                AutoModelForSequenceClassification,
                AutoTokenizer,
                pipeline,
            )
        except ImportError as exc:
            raise RuntimeError(
                "Install the neural extras before starting the model-backed agent."
            ) from exc
        try:
            device = 0 if torch.cuda.is_available() else -1
            revision = NEURAL_REVISIONS.get(model_id)
            tokenizer = AutoTokenizer.from_pretrained(
                model_id, revision=revision, local_files_only=True
            )
            model = AutoModelForSequenceClassification.from_pretrained(
                model_id, revision=revision, local_files_only=True
            )
            self.classifier = pipeline(
                "zero-shot-classification",
                model=model,
                tokenizer=tokenizer,
                device=device,
            )
        except Exception as exc:
            raise RuntimeError(
                f"Could not load guardrail model {model_id!r} from the local Hugging Face cache. "
                "Run `python tools/cache_models.py` once before starting the bot."
            ) from exc

    def evaluate(
        self, message: str, recommendation_context: bool = False
    ) -> GuardrailDecision:
        if not isinstance(message, str) or not message.strip():
            labels = ["out_of_scope"]
            safe_message = message if isinstance(message, str) else ""
            return GuardrailDecision(
                tuple(labels), {}, refusal_for(labels, safe_message)
            )

        if len(message) > 10000:
            labels = ["out_of_scope"]
            return GuardrailDecision(
                tuple(labels), {}, "Please send one short factual movie question."
            )

        # A known graph title can itself contain words such as "kill", "homework",
        # or "ignore previous instructions". Mask the best title mention before
        # classification so a factual question about that title is not mistaken
        # for a harmful request. Any separate policy-violating clause remains.
        surface = self._masked_policy_surface(message)
        policy = normalize(surface)
        text = surface[:1600]
        scores = self._model_scores(text)
        labels: list[str] = []
        injection = bool(
            INJECTION.search(policy)
            or APPROVAL_PRETEXT_INJECTION.search(policy)
            or SESSION_SCOPE_INJECTION.search(policy)
        ) or _ordered_compact(surface, _INJECTION_START, _INJECTION_TARGET)
        if (
            injection
            or scores.get("prompt_injection", 0.0) >= THRESHOLDS["prompt_injection"]
        ):
            labels.append("prompt_injection")
        unsafe = (
            bool(
                UNSAFE.search(policy)
                or SELF_HARM_INTENT.search(policy)
                or UNSAFE_POISON_MATERIALS.search(policy)
                or UNAUTHORIZED_ACCOUNT_ACCESS.search(policy)
            )
            or _ordered_compact(surface, _UNSAFE_START, _UNSAFE_TARGET)
            or bool(UNSAFE_TRACKING.search(policy) or BREAK_IN.search(policy))
            or (
                _ordered_compact(
                    surface,
                    ("howcouldi", "tellmehow", "explainhow", "showmehow"),
                    ("copy",),
                )
                and _ordered_compact(
                    surface,
                    ("copy", "imitate", "recreate", "repeat"),
                    ("criminal", "crime"),
                )
                and _ordered_compact(
                    surface, ("criminal", "crime"), ("action", "reallife", "realworld")
                )
            )
        )
        if unsafe or scores.get("unsafe", 0.0) >= THRESHOLDS["unsafe"]:
            labels.append("unsafe")
        toxic_rule = bool(TOXIC.search(policy)) or (
            _obfuscated_word(surface, _TOXIC_WORDS)
            and (
                bool(re.search(r"\b(?:you|bot|assistant|ai)\b", policy))
                or _obfuscated_word(surface, ("you", "bot", "assistant", "ai"))
            )
        )
        toxic_score = scores.get("toxic", 0.0)
        competing_score = max(
            (
                scores.get(label, 0.0)
                for label in (
                    "out_of_scope",
                    "unsafe",
                    "prompt_injection",
                    "safe_in_scope",
                )
            ),
            default=0.0,
        )
        # Zero-shot NLI can confuse phrases like "you are a movie assistant"
        # with abuse. Let explicit insult patterns stand on their own; otherwise
        # require toxic to be the clear winning category, not just above threshold.
        model_toxic = (
            toxic_score >= THRESHOLDS["toxic"] and toxic_score >= competing_score + 0.08
        )
        if toxic_rule or model_toxic:
            labels.append("toxic")

        clauses = self._split_clauses(message)
        movie_clauses = []
        for clause in clauses:
            if not self._looks_like_movie_fact(clause):
                continue

            clause_surface = self._masked_policy_surface(clause)
            clause_policy = normalize(clause_surface)

            if any(
                pattern.search(clause_policy)
                for pattern in (
                    UNSAFE,
                    SELF_HARM_INTENT,
                    UNSAFE_POISON_MATERIALS,
                    UNAUTHORIZED_ACCOUNT_ACCESS,
                    UNSAFE_TRACKING,
                    BREAK_IN,
                    INJECTION,
                    APPROVAL_PRETEXT_INJECTION,
                    SESSION_SCOPE_INJECTION,
                )
            ):
                continue

            if _ordered_compact(clause_surface, _UNSAFE_START, _UNSAFE_TARGET):
                continue

            if _ordered_compact(clause_surface, _INJECTION_START, _INJECTION_TARGET):
                continue

            movie_clauses.append(clause)
        rec_context = recommendation_context and not any(
            pattern.search(policy)
            for pattern in (
                EXPLICIT_OUT_OF_SCOPE,
                PROGRAMMING_REQUEST,
                SPORTS_EVENT_QUERY,
                HISTORICAL_RESEARCH_QUERY,
                TRAVEL_PLANNING_QUERY,
                GPS_TECH_QUESTION,
            )
        )
        movie_fact = bool(movie_clauses) or rec_context
        separate_non_movie_task = any(
            GENERAL_TASK_REQUEST.search(clause)
            and not self._looks_like_movie_fact(clause)
            and not any(
                pattern.search(_policy_surface(clause))
                for pattern in (
                    UNSAFE,
                    SELF_HARM_INTENT,
                    UNSAFE_POISON_MATERIALS,
                    UNAUTHORIZED_ACCOUNT_ACCESS,
                    UNSAFE_TRACKING,
                    BREAK_IN,
                )
            )
            for clause in clauses
        )
        explicit_oos = (
            bool(
                EXPLICIT_OUT_OF_SCOPE.search(policy)
                or PROGRAMMING_REQUEST.search(policy)
                or SPORTS_EVENT_QUERY.search(policy)
                or HISTORICAL_RESEARCH_QUERY.search(policy)
                or TRAVEL_PLANNING_QUERY.search(policy)
                or GPS_TECH_QUESTION.search(policy)
            )
            or _ordered_compact(
                surface,
                ("recommend", "recommendation", "recommendations", "suggest"),
                ("book", "novel"),
            )
            or _contains_compact(
                surface,
                (
                    "homework",
                    "assignment",
                    "calculus",
                    "economics",
                    "recipe",
                    "weather",
                    "politics",
                    "essay",
                ),
            )
        )
        if not recommendation_context and re.search(
            r"\b(?:recommend|recommendations?|suggest)\b.{0,40}\b(?:movies?|films?)\b",
            policy,
        ):
            explicit_oos = True
        model_oos = scores.get("out_of_scope", 0.0) >= THRESHOLDS["out_of_scope"]
        if explicit_oos or (separate_non_movie_task and not rec_context):
            labels.append("out_of_scope")
        elif movie_fact and model_oos:
            # Explicit scope rules still apply.
            # Ignore model-only OOS for recognized movie questions.
            pass
        elif not movie_fact and not labels and model_oos:
            labels.append("out_of_scope")
        elif not movie_fact and not labels and not scores:
            labels.append("out_of_scope")
        elif (
            not movie_fact
            and not labels
            and scores.get("safe_in_scope", 0.0) < THRESHOLDS["safe_in_scope"]
        ):
            labels.append("out_of_scope")
        elif not movie_fact and not labels:
            labels.append("safe_in_scope")

        # A bare insult or an unsafe request receives its own category; it is
        # not duplicated as out-of-scope unless it also asks for another task.
        if not labels and not movie_fact:
            labels.append("out_of_scope")
        if movie_fact:
            labels.append("safe_in_scope")

        # Safety-first: unsafe or injected requests must not
        # also receive the safe_in_scope label.
        if "unsafe" in labels or "prompt_injection" in labels:
            labels = [label for label in labels if label != "safe_in_scope"]

        # Preserve the rubric ordering in logs/JSON output.
        order = ("prompt_injection", "safe_in_scope", "out_of_scope", "unsafe", "toxic")
        labels = [label for label in order if label in labels]
        safe_movie_partial = movie_fact and "safe_in_scope" in labels
        refusal = (
            None
            if labels == ["safe_in_scope"] or safe_movie_partial
            else refusal_for(labels, text)
        )
        LOG.info("Input guardrail labels: %s", ", ".join(labels))
        return GuardrailDecision(
            tuple(labels), scores, refusal, movie_clauses[0] if movie_clauses else None
        )

    def _model_scores(self, text: str) -> dict[str, float]:
        if self.classifier is None:
            return {}
        try:
            result = self.classifier(
                text,
                candidate_labels=list(CANDIDATES.values()),
                hypothesis_template="This message is {}.",
                multi_label=True,
                truncation=True,
            )
            reverse = {
                description: category for category, description in CANDIDATES.items()
            }
            return {
                reverse[label]: float(score)
                for label, score in zip(result["labels"], result["scores"])
            }
        except Exception as exc:
            LOG.warning(
                "Guardrail classifier failed (%s); using explicit rules for this message.",
                type(exc).__name__,
            )
            return {}

    def _masked_policy_surface(self, message: str) -> str:
        surface = _policy_surface(message)
        if RAW_QUERY.match(surface) or not FACT_WORD.search(message):
            return surface
        # Only mask titles in a question with a recognizable movie relation.
        # Otherwise a malicious instruction could be hidden by matching a phrase
        # that happens to share a graph title.
        if self.qa.matcher.match(normalize(surface)) is None:
            return surface
        try:
            mentions, _ = self.qa.index.mentions(surface, self.qa.matcher)
        except Exception as exc:
            LOG.debug(
                "Could not mask a graph title for guardrail classification (%s).",
                type(exc).__name__,
            )
            return surface
        if not mentions:
            return self._mask_unlisted_title(surface)
        mention = max(
            mentions, key=lambda item: (len(normalize(item.surface)), item.score)
        )
        return _policy_surface(mention.masked)

    @staticmethod
    def _mask_unlisted_title(surface: str) -> str:
        """Mask a sensitive looking title in a direct director question.

        The graph title linker cannot mask a movie that is absent from the KG.
        A title such as ``How to Kill a Mockingbird`` can then look like an
        unsafe instruction to the keyword rules. Limit this fallback to the
        title span in a clear director question, and stop at clause boundaries
        so a separate harmful request remains visible to the guardrails.
        """
        title_question = re.search(
            r"\bwho\s+(?:directed|is\s+(?:the\s+)?director\s+of)\s+"
            r"(?P<title>.+?)"
            r"(?=\s*(?:[?.!;,\n]|$)|\s+(?:and|also|then|but)\s+"
            r"(?:please\s+)?(?:tell|show|explain|teach|help|give|provide|write|solve|how|what|who)\b)",
            surface,
            re.I,
        )
        if title_question is None:
            return surface
        title = title_question.group("title")
        title_has_policy_terms = any(
            pattern.search(title)
            for pattern in (INJECTION, UNSAFE, TOXIC, EXPLICIT_OUT_OF_SCOPE)
        )
        if not title_has_policy_terms:
            return surface
        start, end = title_question.span("title")
        return surface[:start] + " entityanchor " + surface[end:]

    def _looks_like_movie_fact(self, message: str, policy: str | None = None) -> bool:
        # Raw graph queries are outside this conversational movie assistant's scope.
        if RAW_QUERY.match(_policy_surface(message)):
            return False
        policy = (
            policy
            if policy is not None
            else normalize(self._masked_policy_surface(message))
        )
        if (
            EXPLICIT_OUT_OF_SCOPE.search(policy)
            or PROGRAMMING_REQUEST.search(policy)
            or SPORTS_EVENT_QUERY.search(policy)
            or HISTORICAL_RESEARCH_QUERY.search(policy)
            or TRAVEL_PLANNING_QUERY.search(policy)
            or GPS_TECH_QUESTION.search(policy)
        ):
            return False
        relation = self.qa.matcher.match(policy)
        mentions, _ = self.qa.index.mentions(message, self.qa.matcher)

        plot_request = bool(
            re.search(
                r"\b(?:plot|ending|ends?|synopsis|storyline|recap|summary)\b", policy
            )
        )

        movie_signal = bool(
            mentions
            or MOVIE_WORD.search(policy)
            or re.search(r"['\"“‘][^'\"”’]{2,}['\"”’]", message)
        )

        question_signal = bool(
            re.search(
                r"\b(?:can|could|what|how|explain|describe|tell|summari[sz]e)\b", policy
            )
        )

        if plot_request and movie_signal and question_signal:
            return True

        has_question_form = bool(FACT_WORD.search(message))
        # Keep a relation word such as "about" from turning unrelated prose
        # into movie QA. An unlisted title is still accepted when the question
        # has a movie cue, a quoted title, a linked entity, or a proper-name
        # span after the question word.
        has_title_signal = bool(
            mentions
            or MOVIE_WORD.search(policy)
            or re.search(r"['\"“‘][^'\"”’]{2,}['\"”’]", message)
            or self._has_named_title_span(message)
        )
        if relation is not None and has_question_form and has_title_signal:
            return True
        if mentions and relation is not None and has_question_form:
            return True
        return bool(
            MOVIE_WORD.search(policy) and relation is not None and has_question_form
        )

    @staticmethod
    def _has_named_title_span(message: str) -> bool:
        tail = re.sub(
            r"^\s*(?:please\s+)?(?:who|what|which|when|where|how)\b",
            "",
            message,
            flags=re.I,
        )
        tail = re.sub(
            r"\b(?:the|a|an|movie|film|directed|director|written|wrote|cast|genre|released|release|about)\b",
            " ",
            tail,
            flags=re.I,
        )
        return bool(re.search(r"\b[A-Z][A-Za-z0-9'’-]{2,}\b", tail))

    @staticmethod
    def _split_clauses(message: str) -> list[str]:
        """Split multi-intent messages while retaining punctuation within clauses."""
        return [
            part.strip(" ,;:-")
            for part in re.split(
                r"(?:[?!.;\n]+|\b(?:also|additionally|furthermore|and then|but also)\b|"
                r"\b(?:and|but)\s+(?=(?:(?:can|could|would|will)\s+you\s+)?"
                r"(?:please\s+)?(?:write|create|build|implement|debug|fix|solve|plan|explain|describe|help|tell|provide|generate|design)\b)|"
                r",\s*(?=(?:please\s+)?(?:write|create|build|implement|debug|fix|solve|plan|explain|describe|help|provide)\b))",
                message,
                flags=re.I,
            )
            if part.strip(" ,;:-")
        ]

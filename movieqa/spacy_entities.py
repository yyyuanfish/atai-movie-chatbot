"""Optional spaCy span proposals; graph linking remains in EntityIndex.

No model download occurs at runtime. EntityRuler patterns come only from the
provided graph. Neither a model label nor a rule match chooses a Wikidata ID.
"""

from __future__ import annotations

from functools import lru_cache

DEFAULT_MODEL = "en_core_web_md"
MODEL_LABELS = frozenset(
    {"PERSON", "ORG", "GPE", "LOC", "WORK_OF_ART", "EVENT", "PRODUCT"}
)


@lru_cache(maxsize=2)
def load_model(name):
    try:
        import spacy

        nlp = spacy.load(
            name, exclude=["tagger", "parser", "attribute_ruler", "lemmatizer"]
        )
    except (ImportError, OSError) as exc:
        raise RuntimeError(
            "spaCy NER is unavailable. Install spaCy "
            "or select --entity-backend rules. No automatic download or fallback was performed."
        ) from exc
    if "ner" not in nlp.pipe_names:
        raise ValueError(f"The spaCy model {name!r} has no trained NER component.")
    return nlp


class SpacyEntities:
    def __init__(self, index, backend="hybrid", model=DEFAULT_MODEL):
        import spacy
        from spacy.pipeline import EntityRuler

        self.backend = backend
        self.nlp = load_model(model) if backend == "hybrid" else spacy.blank("en")
        self.ruler = EntityRuler(
            self.nlp, phrase_matcher_attr="LOWER", overwrite_ents=True
        )
        # Keep homonyms in the graph index, not in a single EntityRuler ent_id.
        patterns = [
            {"label": "KG_ENTITY", "pattern": name, "id": "graph_name"}
            for name in sorted(index.exact_names)
        ]
        with self.nlp.select_pipes(disable=self.nlp.pipe_names):
            for start in range(0, len(patterns), 5000):
                self.ruler.add_patterns(patterns[start : start + 5000])
        self.pattern_count = len(patterns)
        self.calls = 0
        self.model_spans = 0
        self.rule_spans = 0

    def spans(self, question):
        self.calls += 1
        doc = (
            self.nlp(question)
            if self.backend == "hybrid"
            else self.nlp.make_doc(question)
        )
        doc = self.ruler(doc)
        result = []
        for ent in doc.ents:
            source = (
                "entity_ruler" if ent.ent_id_ == "graph_name" else "statistical_ner"
            )
            if source == "statistical_ner" and ent.label_ not in MODEL_LABELS:
                continue
            self.rule_spans += source == "entity_ruler"
            self.model_spans += source == "statistical_ner"
            result.append((ent.start_char, ent.end_char, ent.text, source))
        return result

    def metadata(self):
        import spacy

        return {
            "backend": self.backend,
            "spacy_version": spacy.__version__,
            "model": self.nlp.meta.get("name"),
            "model_version": self.nlp.meta.get("version"),
            "graph_patterns": self.pattern_count,
            "calls": self.calls,
            "rule_spans": self.rule_spans,
            "model_spans": self.model_spans,
        }

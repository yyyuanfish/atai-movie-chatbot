"""Download only the optional pinned inference models into the Hugging Face cache."""

from transformers import AutoModel, AutoTokenizer, AutoModelForSequenceClassification
from movieqa.model_config import NEURAL_REVISIONS

if __name__ == "__main__":
    for name, revision in NEURAL_REVISIONS.items():
        print("Caching", name, revision)
        AutoTokenizer.from_pretrained(name, revision=revision)
        model = (
            AutoModel
            if name.startswith("BAAI/")
            else AutoModelForSequenceClassification
        )
        model.from_pretrained(name, revision=revision)

from typing import Literal

from app.profiles import ModelProfile

ConceptName = Literal["amazon", "refusal"]

CONCEPTS: dict[str, dict] = {
    "amazon": {
        "positive": "positive",
        "negative": "negative",
        "best_layer": 18,
        "description": "Amazon polarity: positive vs negative product review tone.",
    },
    "refusal": {
        "positive": "harmful",
        "negative": "harmless",
        "best_layer": 12,
        "description": "Refusal: harmful vs harmless user request.",
    },
}

ALLOWED_LAYERS = (6, 12, 18)
MAX_STRENGTH = 16.0

# CP3 cache/probe for amazon were built on this wrapped prompt, not on raw review text.
AMAZON_DETECT_PREFIX = (
    "Classify the sentiment of the sentence as positive or negative "
    "in one short sentence.\n\nSentence:\n"
)


def wrap_detect_text(concept: str, text: str) -> str:
    raw = str(text)
    if concept == "amazon" and not raw.startswith("Classify the sentiment of the sentence"):
        return AMAZON_DETECT_PREFIX + raw
    return raw


def concepts_for(profile: ModelProfile) -> dict[str, dict]:
    out = {}
    for name, meta in CONCEPTS.items():
        row = dict(meta)
        row["best_layer"] = int(profile.best_layers.get(name, meta["best_layer"]))
        out[name] = row
    return out

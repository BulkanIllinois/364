"""Model construction utilities."""

from __future__ import annotations

from pathlib import Path

from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.data import ID_TO_LABEL, LABEL_TO_ID

MODEL_NAME = "google/bert_uncased_L-2_H-256_A-4"
MAX_PARAMS = 10_000_000


def count_parameters(model) -> int:
    """Return the total parameter count for a model."""
    return sum(parameter.numel() for parameter in model.parameters())


def build_model_and_tokenizer(
    model_name: str = MODEL_NAME,
    max_params: int = MAX_PARAMS,
):
    """Load a sequence classifier and tokenizer with parameter guardrails."""
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        model_name,
        num_labels=2,
        id2label=ID_TO_LABEL,
        label2id=LABEL_TO_ID,
    )
    parameter_count = count_parameters(model)
    if parameter_count >= max_params:
        raise ValueError(
            f"Model has {parameter_count:,} parameters, which exceeds the limit of {max_params:,}."
        )
    return model, tokenizer, parameter_count


def load_checkpoint(checkpoint_dir: str | Path):
    """Load tokenizer and model from a fine-tuned checkpoint directory."""
    checkpoint_path = Path(checkpoint_dir)
    tokenizer = AutoTokenizer.from_pretrained(checkpoint_path)
    model = AutoModelForSequenceClassification.from_pretrained(checkpoint_path)
    return model, tokenizer

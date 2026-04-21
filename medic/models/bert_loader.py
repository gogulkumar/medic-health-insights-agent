from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
from typing import cast

import torch
from transformers import (
    AutoModel,
    AutoModelForSequenceClassification,
    AutoModelForTokenClassification,
    AutoTokenizer,
    Pipeline,
    pipeline,
)


@dataclass(frozen=True)
class ModelSpec:
    model_id: str
    task: str


SECTION_EMBEDDING_MODEL = ModelSpec(
    model_id="emilyalsentzer/Bio_ClinicalBERT",
    task="embedding",
)
SECTION_CLASSIFIER_MODEL = ModelSpec(
    model_id="medicalai/ClinicalBERT",
    task="embedding",
)
NER_MODEL = ModelSpec(
    model_id="samrawal/bert-base-uncased_clinical-ner",
    task="token-classification",
)
ASSERTION_MODEL = ModelSpec(
    model_id="bvanaken/clinical-assertion-negation-bert",
    task="text-classification",
)
DEDUPLICATION_MODEL = ModelSpec(
    model_id="emilyalsentzer/Bio_ClinicalBERT",
    task="embedding",
)


@lru_cache(maxsize=8)
def load_tokenizer(model_id: str) -> AutoTokenizer:
    return AutoTokenizer.from_pretrained(model_id)


@lru_cache(maxsize=8)
def load_encoder(model_id: str) -> AutoModel:
    return AutoModel.from_pretrained(model_id)


@lru_cache(maxsize=4)
def load_sequence_classifier(model_id: str) -> AutoModelForSequenceClassification:
    return AutoModelForSequenceClassification.from_pretrained(model_id)


@lru_cache(maxsize=4)
def load_token_classifier(model_id: str) -> AutoModelForTokenClassification:
    return AutoModelForTokenClassification.from_pretrained(model_id)


@lru_cache(maxsize=8)
def load_pipeline(task: str, model_id: str, aggregation_strategy: str | None = None) -> Pipeline:
    if task == "token-classification":
        model = load_token_classifier(model_id)
        tokenizer = load_tokenizer(model_id)
        kwargs = {"aggregation_strategy": aggregation_strategy or "simple"}
        return cast(Pipeline, pipeline(task, model=model, tokenizer=tokenizer, **kwargs))
    if task == "text-classification":
        model = load_sequence_classifier(model_id)
        tokenizer = load_tokenizer(model_id)
        return cast(Pipeline, pipeline(task, model=model, tokenizer=tokenizer))
    raise ValueError(f"Unsupported pipeline task: {task}")


def embed_texts(texts: list[str], model_id: str = SECTION_EMBEDDING_MODEL.model_id) -> torch.Tensor:
    if not texts:
        return torch.empty((0, 0))

    tokenizer = load_tokenizer(model_id)
    model = load_encoder(model_id)
    encoded = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=256,
        return_tensors="pt",
    )
    with torch.no_grad():
        outputs = model(**encoded)
    hidden_state = outputs.last_hidden_state
    attention_mask = encoded["attention_mask"].unsqueeze(-1)
    masked_hidden = hidden_state * attention_mask
    token_counts = attention_mask.sum(dim=1).clamp(min=1)
    return masked_hidden.sum(dim=1) / token_counts

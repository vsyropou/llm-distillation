from pathlib import Path
from typing import Any

import numpy as np
from transformers import Pipeline

from app.schemas import Document, Metrics, ModelRequest, ModelResponse, Score

PWD = Path(__file__).parent


def evaluate(verdicts: list[bool], labels: list[int]) -> Metrics:
    """Score verdicts against labels (1 = true, 0 = false)."""
    tp = sum(1 for v, l in zip(verdicts, labels, strict=True) if v and l == 1)
    fp = sum(1 for v, l in zip(verdicts, labels, strict=True) if v and l == 0)
    fn = sum(1 for v, l in zip(verdicts, labels, strict=True) if not v and l == 1)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    accuracy = sum(1 for v, l in zip(verdicts, labels, strict=True) if v == (l == 1)) / len(labels)
    return Metrics(accuracy=accuracy, precision=precision, recall=recall, f1_score=f1)


def confidence(logprobs: list[dict[str, Any]], pos: int = 4) -> float:

    is_true = logprobs[pos]["token"].lower().strip == "true"
    truthy = np.sum([t["logprob"] for t in logprobs[pos]["top_logprobs"] if t["token"].lower().strip() == "true"])
    falsy = np.sum([t["logprob"] for t in logprobs[pos]["top_logprobs"] if t["token"].lower().strip() == "false"])

    if is_true:
        numerator = np.exp(truthy)
    else:
        numerator = np.exp(falsy)
    denominator = np.exp(truthy) + np.exp(falsy)
    return numerator / denominator if denominator > 0 else 0.0


def score(requests: list[ModelRequest], pipeline: Pipeline) -> list[Score]:
    # TODO: enable batching / pagination as a parameter

    docs = [Document(source=req.statement, metadata=req.features.model_dump()) for req in requests]

    rsps = pipeline.process(docs)
    meta = [r.metadata for r in rsps]

    return [Score(is_true=m["is_true"], confidence=confidence(m["logprobs"][0])) for m in meta]


def predict(requests: list[ModelRequest], pipeline: Pipeline) -> ModelResponse:
    """Compose the predict function"""

    scores = score(requests=requests, pipeline=pipeline)

    # Optional: evaluation
    labels = [r.label for r in requests if r.label is not None]

    metrics = None
    meta = None

    if len(labels) == 0:
        pass
    # TODO: More safety for when the model does not respond correctly
    elif len(labels) != len(requests):
        meta["error"] = "Not every data point has a true label. Skipping evaluation."
    else:
        verdicts = [s.is_true for s in scores]

        metrics = evaluate(verdicts=verdicts, labels=labels)

    return ModelResponse(scores=scores, metrics=metrics, meta=meta)

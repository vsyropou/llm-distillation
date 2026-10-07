import json
import logging
from collections.abc import Generator
from pathlib import Path
from typing import Any

import numpy as np

from app.pipeline.base import Pipeline
from app.schemas import Document, Explanation, FeatureImportance, Features, Metrics, ModelRequest, ModelResponse, Score
from app.types import QUANTIZED_LABELS, Labels

PWD = Path(__file__).parent

log = logging.getLogger(__file__)


def _quantize_labels(labels: list[Labels]) -> list[bool]:

    return [QUANTIZED_LABELS[lb] is True for lb in labels]


def evaluate(verdicts: list[bool], labels: list[bool]) -> Metrics:
    """Score verdicts against labels (1 = true, 0 = false)."""

    tp = sum(1 for v, y in zip(verdicts, labels, strict=True) if v and y)
    fp = sum(1 for v, y in zip(verdicts, labels, strict=True) if v and not y)
    fn = sum(1 for v, y in zip(verdicts, labels, strict=True) if not v and y)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    accuracy = sum(1 for v, y in zip(verdicts, labels, strict=True) if v == (y is True)) / len(labels)

    return Metrics(accuracy=accuracy, precision=precision, recall=recall, f1_score=f1)


def evaluate_file(path: Path) -> Metrics:
    # IMPORTANT: Here are are applying logic: Discard 'half-true' from the eval set

    scored = [json.loads(row) for row in open(path).readlines()]

    # eval = [(QUANTIZED_LABELS[s["metadata"]["Label"]], s["metadata"]["is_true"] == "true") for s in scored]

    _eval = [(s["metadata"]["Label"], s["metadata"]["is_true"]) for s in scored if s["metadata"]["Label"] is not None]

    labels = [QUANTIZED_LABELS[x[0]] for x in _eval]
    verdicts = [x[1] == "true" for x in _eval]

    return evaluate(verdicts=verdicts, labels=labels)


def confidence(
    logprobs: list[dict[str, Any]], pos: int = 0, TRUE: list[str] | None = None, FALSE: list[str] | None = None
) -> dict[str, float]:
    """This assumes that the model always outputs exactly one token"""

    # TODO: This should be configurable somewhere else
    TRUE = TRUE or ["true", "correct", "yes", "positive", "1"]
    FALSE = FALSE or ["false", "incorrect", "no", "negative", "0"]

    odds = np.exp(logprobs[pos]["logprob"])
    is_true = logprobs[pos]["token"].lower().strip() in TRUE
    truthy = np.mean([t["logprob"] for t in logprobs[pos]["top_logprobs"] if t["token"].lower().strip() in TRUE])
    falsy = np.mean([t["logprob"] for t in logprobs[pos]["top_logprobs"] if t["token"].lower().strip() in FALSE])

    if is_true:
        numerator = np.exp(truthy)
    else:
        numerator = np.exp(falsy)
    denominator = np.exp(truthy) + np.exp(falsy)

    softmax = numerator / denominator if denominator > 0 else 0.0

    return {"odds": odds, "softmax": softmax}


def score(requests: list[ModelRequest], pipeline: Pipeline) -> list[Score]:
    """Run requests through the pipeline and build scores from verdict-token logprobs."""
    # TODO: enable batching / pagination as a parameter

    docs = [Document(source=req.statement, metadata=req.features.model_dump()) for req in requests]

    rsps = pipeline.process(docs)

    return [Score(is_true=m["is_true"], **confidence(m["logprobs"][0])) for m in (r.metadata for r in rsps)]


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
        meta = {"error": "Not every data point has a true label. Skipping evaluation."}
    else:
        verdicts = [s.is_true for s in scores]

        metrics = evaluate(verdicts=verdicts, labels=_quantize_labels(labels))

    return ModelResponse(scores=scores, metrics=metrics, meta=meta)


def _swap(features: Features, swap_value: str = "unknown") -> Generator[tuple[str, Features]]:
    """Yield each non-empty feature replaced with swap_value, for feature-swap explanation."""

    for name, value in features:
        if value is None or value.lower().strip() == "":
            continue
        swapped = features.model_dump()
        swapped[name] = swap_value

        yield (name, Features(**swapped))


def explain(requests: list[ModelRequest], pipeline: Pipeline) -> list[Explanation]:
    """Compute per-request scores plus feature-swap importances against the pipeline."""

    responses = predict(requests=requests, pipeline=pipeline)

    explanations = []
    for i, req in enumerate(requests):
        original = ModelResponse(scores=[responses.scores[i]], metrics=responses.metrics, meta=responses.meta)
        common = {"statement": req.statement, "label": req.label, "meta": req.meta}

        importance = []
        for swapped_name, features in _swap(req.features):
            swapped_request = ModelRequest(**common, features=features)
            score_ = predict([swapped_request], pipeline=pipeline).scores[0]

            importance += [FeatureImportance(name=swapped_name, score=score_)]
        explanations += [Explanation(original=original, feature_importance=importance)]

    return explanations

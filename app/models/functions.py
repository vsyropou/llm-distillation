from collections.abc import Generator
from pathlib import Path
from typing import Any

import numpy as np

from app.pipeline.base import Pipeline
from app.schemas import Document, Explanation, FeatureImportance, Features, Metrics, ModelRequest, ModelResponse, Score

PWD = Path(__file__).parent

TRUE = ["true", "correct", "yes", "positive", "1"]
FALSE = ["false", "incorrect", "no", "negative", "0"]


def evaluate(verdicts: list[bool | None], labels: list[int]) -> Metrics:
    """Score verdicts against labels (1 = true, 0 = false)."""
    tp = sum(1 for v, y in zip(verdicts, labels, strict=True) if v and y == 1)
    fp = sum(1 for v, y in zip(verdicts, labels, strict=True) if v and y == 0)
    fn = sum(1 for v, y in zip(verdicts, labels, strict=True) if not v and y == 1)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    accuracy = sum(1 for v, y in zip(verdicts, labels, strict=True) if v == (y == 1)) / len(labels)
    return Metrics(accuracy=accuracy, precision=precision, recall=recall, f1_score=f1)


def confidence(logprobs: list[dict[str, Any]], pos: int = 0) -> dict[str, float]:
    """This assumes that the model always outputs exactly one token"""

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

        metrics = evaluate(verdicts=verdicts, labels=labels)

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

    model_response = predict(requests=requests, pipeline=pipeline)

    original_requests = []
    feature_importances = []
    for req in requests:
        original_requests += [req]
        common = {"statement": req.statement, "label": req.label, "meta": req.meta}

        importance = []
        for swapped_name, features in _swap(req.features):
            swapped_request = ModelRequest(**common, features=features)
            rsp = predict([swapped_request], pipeline=pipeline)

            importance += [FeatureImportance(name=swapped_name, score=rsp.scores[0])]
        feature_importances += [importance]
    explanations = [
        Explanation(original=r, feature_importance=f)
        for r, f in zip(model_response.scores, feature_importances, strict=True)
    ]
    return explanations

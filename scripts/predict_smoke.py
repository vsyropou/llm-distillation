"""Smoke-test the `predict` function against the base model pipeline."""

from app.models.dependencies import get_explain_base, get_predict_base
from app.schemas import Features, ModelRequest

requests = [
    ModelRequest(
        statement="The sky is blue.",
        features=Features(subject="science", speaker_name="me"),
        label=1,
    ),
    ModelRequest(
        statement="The earth is flat.",
        features=Features(subject="science", speaker_name=""),
        label=0,
    ),
]

predict = get_predict_base()
explain = get_explain_base()
resp = predict(requests)
expl = explain(requests)

print(expl.model_dump())

for req, score in zip(requests, resp.scores):
    print(f"{score.is_true!s:>5} score: ({score})   <-  {req.statement}")

if resp.metrics:
    print(resp.metrics)
else:
    print("no metrics:", resp.meta)

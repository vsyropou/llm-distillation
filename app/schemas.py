"""
Common abstractions shared across packages
"""

from datetime import datetime
from typing import Any
from zoneinfo import ZoneInfo

from pydantic import BaseModel, ConfigDict, Field

from app.types import Labels


def datetime_to_gmt_str(dt: datetime) -> str:
    """Format as ISO timestamp in GMT; naive datetimes are assumed UTC."""
    if not dt.tzinfo:
        dt = dt.replace(tzinfo=ZoneInfo("UTC"))

    return dt.strftime("%Y-%m-%dT%H:%M:%S%z")


class CustomModel(BaseModel):
    """Base model with GMT datetime encoding."""

    model_config = ConfigDict(
        json_encoders={datetime: datetime_to_gmt_str},
        populate_by_name=True,
    )


class MetadataField(CustomModel):
    """A metadata field name with its default value (for filter-metadata transformer)."""

    field: str
    default_value: Any


class Document(CustomModel):
    """A source text with arbitrary metadata, optional chat messages, and a split tag."""

    source: str = Field(description="The original document.")
    metadata: dict[str, Any] = Field(default_factory=dict, description="Additional metadata to attach to the data.")
    messages: list[dict[str, Any]] | None = Field(default=None, description="Chat-format messages for tuning.")
    split: str | None = Field(None, description="The data split, e.g. train, validation, test")


class Features(CustomModel):
    """Typed metadata carried through the pipeline; extra fields are preserved."""

    model_config = ConfigDict(extra="ignore")

    speaker_name: str | None = Field(default=None, description="The name of the speaker.")
    subjects: str | None = Field(default=None, description="The subject areas of the statement.")
    speaker_job: str | None = Field(default=None, description="The job of the speaker.")
    speaker_state: str | None = Field(default=None, description="The state of the speaker.")
    speaker_affiliation: str | None = Field(default=None, description="The affiliation of the speaker.")
    statement_context: str | None = Field(default=None, description="The context of the statement.")


class ModelRequest(CustomModel):
    """A statement plus its features; if every request carries a label, metrics are computed."""

    statement: str = Field(description="The statement to be classified.")
    features: Features = Field(description="The data point (features).")
    label: Labels | None = Field(
        None,
        description="Optional label corresponding to the document. If provided, evaluation metrics will be returned.",
    )
    meta: dict[str, Any] | None = Field(None, description="Request metadata")


class Score(CustomModel):
    """Verdict and confidence values extracted from the first verdict token's logprobs."""

    # Verdict fields written by the `llm` transformer.
    is_true: bool = Field(description="Whether the statement is factually true.")
    odds: float | None = Field(default=None, description="The exp of the verdict token, from 0.0 to 1.0.")
    softmax: float | None = Field(
        default=None, description="The softmax of the verdict versus all true and false tokens, from 0.0 to 1.0."
    )


class Metrics(CustomModel):
    """Evaluation metrics computed when labels accompany every request."""

    accuracy: float = Field(description="The overall accuracy of the evaluation.", ge=0, le=1)
    precision: float = Field(description="The precision of the evaluation.", ge=0, le=1)
    recall: float = Field(description="The recall of the evaluation.", ge=0, le=1)
    f1_score: float = Field(description="The F1 score of the evaluation.", ge=0, le=1)
    tp: int = Field(description="True positives", ge=0)
    tn: int = Field(description="True negatives", ge=0)
    fp: int = Field(description="False positives", ge=0)
    fn: int = Field(description="False negatives", ge=0)


class ModelResponse(CustomModel):
    """Scores for each request, plus optional evaluation metrics and metadata."""

    scores: list[Score] = Field(description="The actual model responses")
    metrics: Metrics | None = Field(None, description="Optional evaluation metrics if labels were provided.")
    meta: dict[str, Any] | None = Field(None, description="Response metadata")


class FeatureImportance(CustomModel):
    """Score obtained when a single feature is swapped out, per feature name."""

    name: str = Field(description="The name of the impacting features")
    score: Score = Field(description="The score of the impacting feature")


class Explanation(CustomModel):
    """Original score alongside the feature-swap importance scores for one request."""

    original: ModelResponse = Field(description="The original model score")
    feature_importance: list[FeatureImportance] = Field(description="The list of feature importances")

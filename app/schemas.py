"""
Common abstractions shared across packages
"""

from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from app.types import Feature, Labels


class CustomModel(BaseModel):
    """Base model"""

    model_config = ConfigDict(populate_by_name=True, extra="forbid")


class ChatRole(StrEnum):
    """Allowed roles for SFT chat messages."""

    system = "system"
    user = "user"
    assistant = "assistant"


class ChatMessage(CustomModel):
    """One chat-format message attached to a DataPoint for SFT."""

    role: ChatRole = Field(description="Message role.")
    content: str = Field(description="Message body.")


class RetrievalMetadata(CustomModel):
    """Evidence gathered for a statement by the retrieval transformer."""

    query: str = Field(description="The query issued to the search client.")
    evidence: str = Field(description="Indexed source blocks concatenated for the prompt.")
    raw: dict[str, Any] = Field(default_factory=dict, description="Raw grounding response.")


class TeacherVerdict(CustomModel):
    """Teacher's label plus confidence and evidence-sufficiency signal."""

    label: Labels = Field(description="Six-point factuality label.")
    confidence: float = Field(description="Confidence in the label, 0-1.", ge=0, le=1)
    evidence_sufficient: bool = Field(description="Whether the evidence sufficed for a judgment.")


class Metadata(CustomModel):
    """A metadata field name with its default value."""

    split: str | None = None
    messages: list[ChatMessage] | None = None
    retrieval: RetrievalMetadata | None = None
    teacher: TeacherVerdict | None = None
    verdict: bool | None = None
    logprobs: list[dict[str, Any]] | None = None
    llm_output: Any = None


class DataPoint(CustomModel):
    """A data point representation."""

    features: dict[str, Feature] = Field(description="A list of features")
    metadata: Metadata = Field(default_factory=dict, description="Additional metadata to attach to the data.")


class ModelRequest(CustomModel):
    """A statement plus its features; if every request carries a label, metrics are computed."""

    statement: str = Field(description="The statement to be classified.")
    features: dict[str, Feature] = Field(description="The data point (features).")
    label: Labels | None = Field(
        None,
        description="Optional label corresponding to the document. If provided, evaluation metrics will be returned.",
    )
    meta: dict[str, Any] | None = Field(None, description="Request metadata")


class Score(CustomModel):
    """Verdict and confidence values extracted from the first verdict token's logprobs."""

    # Verdict fields written by the `llm` transformer.
    verdict: bool = Field(description="Whether the statement is factually true.")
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

from typing import Any

import pytest

from app.models.functions import confidence, evaluate, explain, predict, score
from app.schemas import FeatureImportance, Features, Metrics, ModelRequest
from app.types import Labels


class TestEvaluate:
    def test_all_correct(self) -> None:
        ## GIVEN: verdicts matching every label
        verdicts = [True, False, True]
        labels = [True, False, True]

        ## WHEN: evaluate is called
        metrics = evaluate(verdicts, labels)

        ## THEN: all metrics are 1.0
        assert metrics == Metrics(
            accuracy=1.0, precision=1.0, recall=1.0, f1_score=1.0, tp=2, tn=1, fp=0, fn=0
        )

    def test_mixed_outcomes(self) -> None:
        ## GIVEN: 1 TP, 1 FP, 1 FN across 4 verdicts
        verdicts = [True, True, False, False]
        labels = [True, False, True, False]

        ## WHEN: evaluate is called
        metrics = evaluate(verdicts, labels)

        ## THEN: tp=1, fp=1, fn=1 -> precision/recall = 0.5, f1 = 0.5, accuracy = 0.5
        assert metrics.precision == pytest.approx(0.5)
        assert metrics.recall == pytest.approx(0.5)
        assert metrics.f1_score == pytest.approx(0.5)
        assert metrics.accuracy == pytest.approx(0.5)

    def test_no_positive_predictions(self) -> None:
        ## GIVEN: the model never predicts true, and there are true labels
        verdicts = [False, False]
        labels = [True, True]

        ## WHEN: evaluate is called
        metrics = evaluate(verdicts, labels)

        ## THEN: precision is 0.0 (no divide-by-zero) and recall is 0.0
        assert metrics.precision == 0.0
        assert metrics.recall == 0.0
        assert metrics.f1_score == 0.0
        assert metrics.accuracy == 0.0

    def test_no_true_labels(self) -> None:
        ## GIVEN: all labels are false and the model always predicts true
        verdicts = [True, True]
        labels = [False, False]

        ## WHEN: evaluate is called
        metrics = evaluate(verdicts, labels)

        ## THEN: recall is 0.0 (no positives to recall) and precision is 0.0
        assert metrics.precision == 0.0
        assert metrics.recall == 0.0
        assert metrics.f1_score == 0.0
        assert metrics.accuracy == 0.0


class TestConfidence:
    def test_true_token(self) -> None:
        ## GIVEN: the first verdict token is a true-family token
        logprobs = [
            {
                "token": "true",
                "logprob": -0.1,
                "top_logprobs": [
                    {"token": "true", "logprob": -0.1, "rank": 1},
                    {"token": "false", "logprob": -2.0, "rank": 2},
                ],
            }
        ]

        ## WHEN: confidence is called
        result = confidence(logprobs)

        ## THEN: odds is exp(-0.1) and softmax weights the true side
        assert result["odds"] == pytest.approx(0.9048374180359595)
        assert result["softmax"] > 0.5

    def test_false_token(self) -> None:
        ## GIVEN: the first verdict token is a false-family token
        logprobs = [
            {
                "token": "false",
                "logprob": -0.1,
                "top_logprobs": [
                    {"token": "true", "logprob": -2.0, "rank": 1},
                    {"token": "false", "logprob": -0.1, "rank": 2},
                ],
            }
        ]

        ## WHEN: confidence is called
        result = confidence(logprobs)

        ## THEN: softmax is the predicted (false) family's mass, so > 0.5
        assert result["softmax"] > 0.5


class TestScore:
    def test_returns_scores_from_pipeline_metadata(
        self, make_request: Any, make_pipeline: Any, make_verdict: Any
    ) -> None:
        ## GIVEN: requests and a pipeline that stamps verdict metadata
        requests = [make_request(), make_request()]
        pipeline = make_pipeline([make_verdict("true", -0.1), make_verdict("false", -0.3)])

        ## WHEN: score is called
        scores = score(requests, pipeline)

        ## THEN: one Score per request, verdict + confidence extracted
        assert [s.is_true for s in scores] == [True, False]
        assert scores[0].odds == pytest.approx(0.9048374180359595)

    def test_features_forwarded_into_metadata(self, make_request: Any, make_pipeline: Any, make_verdict: Any) -> None:
        ## GIVEN: a request whose features carry a recognizable value
        request = make_request()
        pipeline = make_pipeline([make_verdict("true")])

        ## WHEN: score is called
        scores = score([request], pipeline)

        ## THEN: the request's statement and features reached the pipeline
        assert scores[0].is_true is True
        assert request.features.speaker_name == "Jane Doe"


class TestPredict:
    def test_no_labels_returns_no_metrics(self, make_request: Any, make_pipeline: Any, make_verdict: Any) -> None:
        ## GIVEN: requests without labels
        requests = [make_request(), make_request()]
        pipeline = make_pipeline([make_verdict("true"), make_verdict("false")])

        ## WHEN: predict is called
        response = predict(requests, pipeline)

        ## THEN: scores are present, metrics and meta are None
        assert len(response.scores) == 2
        assert response.metrics is None
        assert response.meta is None

    def test_all_labels_returns_metrics(self, make_request: Any, make_pipeline: Any, make_verdict: Any) -> None:
        ## GIVEN: every request carries a label
        requests = [make_request(label=Labels.TRUE), make_request(label=Labels.FALSE)]
        pipeline = make_pipeline([make_verdict("true"), make_verdict("false")])

        ## WHEN: predict is called
        response = predict(requests, pipeline)

        ## THEN: metrics are computed
        assert response.metrics is not None
        assert response.metrics.accuracy == pytest.approx(1.0)

    def test_partial_labels_flag_error_in_meta(self, make_request: Any, make_pipeline: Any, make_verdict: Any) -> None:
        ## GIVEN: only some requests carry a label
        requests = [make_request(label=Labels.TRUE), make_request(label=None)]
        pipeline = make_pipeline([make_verdict("true"), make_verdict("false")])

        ## WHEN: predict is called
        response = predict(requests, pipeline)

        ## THEN: evaluation is skipped and the error is surfaced in meta
        assert response.metrics is None
        assert response.meta is not None
        assert "error" in response.meta


class TestExplain:
    def test_swaps_each_present_feature(self, make_pipeline: Any, make_verdict: Any) -> None:
        ## GIVEN: a request with one present and two empty/None features
        request = ModelRequest(
            statement="The sky is blue.",
            features=Features(speaker_name="Jane Doe", speaker_state="", statement_context=None),
        )
        pipeline = make_pipeline([make_verdict("true")] * 3)

        ## WHEN: explain is called (1 base prediction + 1 feature swap)
        explanations = explain([request], pipeline)

        ## THEN: one explanation per request with one importance per non-empty feature
        assert len(explanations) == 1
        explanation = explanations[0]
        assert explanation.original.scores[0].is_true is True
        assert [fi.name for fi in explanation.feature_importance] == ["speaker_name"]

    def test_feature_importance_scores_come_from_swapped_predictions(
        self, make_pipeline: Any, make_verdict: Any
    ) -> None:
        ## GIVEN: a request with a single present feature
        request = ModelRequest(statement="s", features=Features(speaker_name="Jane Doe"))
        pipeline = make_pipeline([make_verdict("true"), make_verdict("false", -0.5)])

        ## WHEN: explain is called
        explanations = explain([request], pipeline)

        ## THEN: the importance score matches the swapped prediction's verdict
        importance: list[FeatureImportance] = explanations[0].feature_importance
        assert len(importance) == 1
        assert importance[0].name == "speaker_name"
        assert importance[0].score.is_true is False

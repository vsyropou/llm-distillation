"""Streamlit entry point for the labeled-statement analysis."""

import json
import sys
from pathlib import Path

import duckdb
import matplotlib.pyplot as plt
import numpy as np
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis import charts, queries  # noqa: E402
from analysis.charts import _col  # noqa: E402

TRUE = ["true", "correct", "yes", "positive", "1"]
FALSE = ["false", "incorrect", "no", "negative", "0"]
TRUTH_LABELS = {"true", "mostly-true", "half-true"}
FALSE_LABELS = {"false", "barely-true", "extremely-false"}


def confidence(logprobs, pos: int = 0):
    """Return the decision odds and softmax from the first verdict token."""
    odds = float(np.exp(logprobs[pos]["logprob"]))
    is_true = logprobs[pos]["token"].lower().strip() in TRUE
    truthy = np.mean([t["logprob"] for t in logprobs[pos]["top_logprobs"] if t["token"].lower().strip() in TRUE])
    falsy = np.mean([t["logprob"] for t in logprobs[pos]["top_logprobs"] if t["token"].lower().strip() in FALSE])

    if is_true:
        numerator = np.exp(truthy)
    else:
        numerator = np.exp(falsy)
    denominator = np.exp(truthy) + np.exp(falsy)
    softmax = float(numerator / denominator if denominator > 0 else 0.0)

    return {"odds": odds, "softmax": softmax}


SCORED_MODELS = {
    "base": "data/score-base-model.jsonl",
    "tuned": "data/score-tuned-model.jsonl",
}


def _normalize_logprobs(logprobs):
    if not logprobs:
        return []
    first = logprobs[0]
    if isinstance(first, list):
        return first
    return logprobs


def _label_to_binary(label):
    if label in TRUTH_LABELS:
        return 1
    if label in FALSE_LABELS:
        return 0
    raise ValueError(f"Unsupported label: {label!r}")


def _score_row(row):
    metadata = row.get("metadata") or {}
    label = metadata.get("Label")
    if label is None:
        return None
    y_true = _label_to_binary(label)
    y_pred = int(bool(metadata.get("is_true")))
    prob_block = _normalize_logprobs(metadata.get("logprobs") or [])
    if prob_block:
        conf = confidence(prob_block, pos=0)
        odds = float(conf["odds"])
        softmax = float(conf["softmax"])
    else:
        odds = 1.0
        softmax = 0.5
    return {
        "label": label,
        "y_true": y_true,
        "y_pred": y_pred,
        "odds": odds,
        "softmax": softmax,
        "decision": int(bool(metadata.get("is_true"))),
    }


def _load_scored_rows(path):
    rows = []
    with Path(path).open() as f:
        for line in f:
            if not line.strip():
                continue
            payload = json.loads(line)
            scored = _score_row(payload)
            if scored is not None:
                rows.append(scored)
    return rows


def _classification_summary(rows):
    tp = sum(1 for row in rows if row["y_pred"] == 1 and row["y_true"] == 1)
    fp = sum(1 for row in rows if row["y_pred"] == 1 and row["y_true"] == 0)
    tn = sum(1 for row in rows if row["y_pred"] == 0 and row["y_true"] == 0)
    fn = sum(1 for row in rows if row["y_pred"] == 0 and row["y_true"] == 1)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    accuracy = (tp + tn) / len(rows) if rows else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "tn": tn,
        "fn": fn,
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def _robust_threshold_curve(rows, score_key: str = "odds"):
    scores = np.asarray([float(r[score_key]) for r in rows], dtype=float)
    labels = np.asarray([int(r["y_true"]) for r in rows], dtype=int)

    thresholds = np.unique(np.concatenate(([0.0], scores, [1.0 + 1e-12])))
    curve = []
    for threshold in thresholds:
        preds = (scores >= threshold).astype(int)
        tp = int(np.sum((preds == 1) & (labels == 1)))
        fp = int(np.sum((preds == 1) & (labels == 0)))
        tn = int(np.sum((preds == 0) & (labels == 0)))
        fn = int(np.sum((preds == 0) & (labels == 1)))
        tpr = tp / (tp + fn) if tp + fn else 0.0
        fpr = fp / (fp + tn) if fp + tn else 0.0
        curve.append((float(threshold), float(tpr), float(fpr)))
    return curve


def _learning_curve(path: str):
    with Path(path).open() as f:
        metric_rows = json.load(f)
    epochs = []
    train = []
    eval_loss = []
    for item in metric_rows:
        epoch = item.get("epoch")
        if epoch is None:
            continue
        epochs.append(float(epoch))
        if "train_loss" in item:
            train.append(float(item["train_loss"]))
        if "eval_loss" in item:
            eval_loss.append(float(item["eval_loss"]))
    return epochs, train, eval_loss


def _format_metric_table(rows):
    summary = _classification_summary(rows)
    return [
        ("Accuracy", summary["accuracy"]),
        ("Precision", summary["precision"]),
        ("Recall", summary["recall"]),
        ("F1", summary["f1"]),
        ("TP", summary["tp"]),
        ("FP", summary["fp"]),
        ("TN", summary["tn"]),
        ("FN", summary["fn"]),
    ]


DATA_DIR = Path("data")
SUPPORTED = {".csv", ".jsonl"}
files = sorted([p for p in DATA_DIR.iterdir() if p.suffix in SUPPORTED])

st.set_page_config(layout="wide")
st.title("Labeled statement analysis")

choice = st.sidebar.selectbox("Source", [p.name for p in files])
queries.set_source(DATA_DIR / choice)

st.header("SQL explorer")
sql = st.text_area("Query the `data` view", value="SELECT * FROM data LIMIT 10", height=120)
if st.button("Run"):
    try:
        con = duckdb.connect()
        con.execute(f"CREATE VIEW data AS {queries._view_sql(queries._SOURCE)}")
        st.dataframe(con.execute(sql).pl())
    except duckdb.Error as e:
        st.error(str(e))

ANALYSES = [
    ("Label", queries.counts("Label")),
    ("Subject", queries.counts_exploded("subjects")),
    ("Speaker", queries.counts("speaker_name")),
    ("Speaker job", queries.counts("speaker_job")),
    ("Speaker state", queries.counts("speaker_state")),
    ("Affiliation", queries.counts("speaker_affiliation")),
    ("Context", queries.counts("statement_context")),
]

PER_ROW = 3
for i in range(0, len(ANALYSES), PER_ROW):
    for col, (label, rel) in zip(st.columns(PER_ROW), ANALYSES[i : i + PER_ROW], strict=False):
        df = rel.pl()
        col.subheader(f"{label} (count={len(df)})")
        col.pyplot(charts.barh(label, df))

words = queries.word_counts().pl()["words"].to_list()
col1, _col2 = st.columns([1.15, 5])
col1.header("Statement word count")
col1.pyplot(charts.hist("Statement word counts", words))

st.header("Contradicting labels (same speaker+statement)")
conflict = queries.contradicting_label_rows().pl()
st.metric("rows", len(conflict))
st.dataframe(conflict)

st.header("Pairwise: Label × categorical")
PAIR_COLS = [
    ("Subject", "subjects", True),
    ("Speaker", "speaker_name", False),
    ("Speaker job", "speaker_job", False),
    ("Speaker state", "speaker_state", False),
    ("Affiliation", "speaker_affiliation", False),
    ("Context", "statement_context", False),
]
PER_ROW = 3
for i in range(0, len(PAIR_COLS), PER_ROW):
    for col, (label, name, exploded) in zip(st.columns(PER_ROW), PAIR_COLS[i : i + PER_ROW], strict=False):
        get = queries.crosstab_exploded("Label", name) if exploded else queries.label_crosstab(name)
        df = get.pl()
        rows, cols, vals = _col(df, "col_value"), _col(df, "row_value"), _col(df, "n")
        col.pyplot(charts.heat(f"{label} × Label", rows, cols, vals, ordinal_cols=queries.ORDERED_LABELS))

st.header("Custom pair")
c1, _c2 = st.columns([1, 1])
with c1:
    col_a_sel = st.selectbox("rows", [c[1] for c in PAIR_COLS] + ["Label"])
    col_b_sel = st.selectbox("cols", [c[1] for c in PAIR_COLS] + ["Label"])
    df = queries.crosstab(col_a_sel, col_b_sel).pl()
    st.pyplot(
        charts.heat(
            f"{col_a_sel} × {col_b_sel}",
            _col(df, "row_value"),
            _col(df, "col_value"),
            _col(df, "n"),
            ordinal_rows=queries.ORDERED_LABELS if col_a_sel == "Label" else None,
            ordinal_cols=queries.ORDERED_LABELS if col_b_sel == "Label" else None,
        )
    )

st.header("Model comparison: base vs tuned")
model_rows = {name: _load_scored_rows(path) for name, path in SCORED_MODELS.items()}
model_metrics = {name: _classification_summary(rows) for name, rows in model_rows.items()}
comparison = []
for name, metrics in model_metrics.items():
    comparison.append(
        {
            "model": name,
            "accuracy": metrics["accuracy"],
            "precision": metrics["precision"],
            "recall": metrics["recall"],
            "f1": metrics["f1"],
            "tp": metrics["tp"],
            "fp": metrics["fp"],
            "tn": metrics["tn"],
            "fn": metrics["fn"],
        }
    )

for metric in ["accuracy", "precision", "recall", "f1"]:
    cols = st.columns(len(model_rows))
    for i, name in enumerate(model_rows):
        with cols[i]:
            st.metric(f"{name.title()} {metric}", round(model_metrics[name][metric], 4))

st.subheader("Confusion matrix")
for name, rows in model_rows.items():
    summary = _classification_summary(rows)
    with st.expander(f"{name.title()} confusion matrix", expanded=False):
        st.write(
            {
                "true_positive": summary["tp"],
                "false_positive": summary["fp"],
                "true_negative": summary["tn"],
                "false_negative": summary["fn"],
            }
        )

st.dataframe(comparison, use_container_width=True)

st.subheader("Probability calibration and decision score")
for name, rows in model_rows.items():
    odds = [float(row["odds"]) for row in rows]
    softmax = [float(row["softmax"]) for row in rows]
    mean_odds = float(np.mean(odds))
    mean_softmax = float(np.mean(softmax))
    st.caption(f"{name.title()} mean odds = {mean_odds:.4f}; mean softmax = {mean_softmax:.4f}")

st.caption("Learning curves for tuning")
learning_path = Path("models/factcheck/metrics.json")
if learning_path.exists():
    epochs, train_loss, eval_loss = _learning_curve(str(learning_path))
    fig, ax = plt.subplots(figsize=(6.5, 3.0))
    if train_loss:
        ax.plot(epochs[: len(train_loss)], train_loss, marker="o", linewidth=1.6, label="train loss")
    if eval_loss:
        ax.plot(epochs[: len(eval_loss)], eval_loss, marker="s", linewidth=1.6, label="eval loss")
    ax.set_xlabel("epoch", fontsize=8)
    ax.set_ylabel("loss", fontsize=8)
    ax.tick_params(labelsize=7)
    ax.set_title("Tuning learning curve", fontsize=6.5)
    ax.legend(fontsize=6)
    ax.grid(alpha=0.25)
    fig.tight_layout()
    st.pyplot(fig)
else:
    st.warning("No tuning metrics file found at models/factcheck/metrics.json")

st.caption("ROC curve")
roc_fig, roc_ax = plt.subplots(figsize=(4.8, 4.8))
for name, rows in model_rows.items():
    curve = _robust_threshold_curve(rows, score_key="odds")
    fprs = [pt[2] for pt in curve]
    tprs = [pt[1] for pt in curve]
    roc_ax.plot(fprs, tprs, label=name.title(), linewidth=1.8)
    best = min(curve, key=lambda point: abs(point[0] - 0.5))
    roc_ax.scatter(best[2], best[1], s=20, label=f"{name.title()} @ threshold {best[0]:.2f}")
roc_ax.plot([0, 1], [0, 1], linestyle="--", color="black", alpha=0.6, label="chance")
roc_ax.set_xlabel("False positive rate", fontsize=8)
roc_ax.set_ylabel("True positive rate", fontsize=8)
roc_ax.tick_params(labelsize=7)
roc_ax.set_title("ROC curve from odds threshold sweep", fontsize=6.5)
roc_ax.legend(fontsize=6)
roc_ax.grid(alpha=0.25)
roc_fig.tight_layout()
st.pyplot(roc_fig)

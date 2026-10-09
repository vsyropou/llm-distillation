"""Streamlit entry point for the labeled-statement analysis."""

import json
import re
import sys
from functools import cache
from pathlib import Path

import duckdb
import polars as pl
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis import charts, queries  # noqa: E402
from analysis.charts import _col  # noqa: E402

EXPERIMENTS_DIR = ROOT / "experiments"
TS_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?$")

# Single (label, column, explode) table driving both the categorical bars and the pairwise heatmap.
COLUMNS = [
    ("Label", "Label", False),
    ("Subject", "subjects", True),
    ("Speaker", "speaker_name", False),
    ("Speaker job", "speaker_job", False),
    ("Speaker state", "speaker_state", False),
    ("Affiliation", "speaker_affiliation", False),
    ("Context", "statement_context", False),
]
PER_ROW = 3


@cache
def _experiment_rows():
    """One row per scored run under experiments/<vendor>/<model>/<ts>/score-{base|tuned}-model-meta.json."""
    rows = []
    for meta_file in EXPERIMENTS_DIR.glob("*/*/*/score-*-model-meta.json"):
        vendor, model, ts, fname = meta_file.relative_to(EXPERIMENTS_DIR).parts
        if not TS_PATTERN.match(ts):
            continue
        meta = json.loads(meta_file.read_text())
        row = {
            "model": meta.get("slug", f"{vendor}/{model}").split("/")[-1],
            "kind": fname.split("-")[1],  # base|tuned
            "run_at": ts.split(".")[0],
            "half_true": {True: "true", False: "false", None: "skip"}[meta.get("half-true")],
            "quantization": meta.get("quantization"),
            "threshold": meta.get("threshold"),
        }
        for k in ("accuracy", "precision", "recall", "f1_score", "threshold"):
            v = meta.get(k)
            row[k] = round(v, 4) if v is not None else None
        rows.append(row)
    rows.sort(key=lambda r: r.get("f1_score") or -1, reverse=True)
    return rows


DATA_FILE = ROOT / "data" / "data.csv"

st.set_page_config(layout="wide")
st.title("Labeled statement analysis")

st.header("SQL explorer")
sql = st.text_area("Query the `data` view", value="SELECT * FROM data LIMIT 10", height=120)
if st.button("Run"):
    con = duckdb.connect()
    try:
        con.execute(f"CREATE VIEW data AS {queries._view_sql(DATA_FILE)}")
        st.dataframe(con.execute(sql).pl())
    except duckdb.Error as e:
        st.error(str(e))

for i in range(0, len(COLUMNS), PER_ROW):
    for col, (label, name, explode) in zip(st.columns(PER_ROW), COLUMNS[i : i + PER_ROW], strict=False):
        rel = queries.counts_exploded(name) if explode else queries.counts(name)
        df = rel.pl()
        col.subheader(f"{label} (count={len(df)})")
        col.pyplot(charts.barh(label, df))

words = queries.word_counts().pl()["words"].to_list()
col1, _ = st.columns([1.15, 5])
col1.header("Statement word count")
col1.pyplot(charts.hist("Statement word counts", words))

st.header("Contradicting labels (same speaker+statement)")
conflict = queries.contradicting_label_rows().pl()
st.metric("rows", len(conflict))
st.dataframe(conflict)

st.header("Pairwise: Label × categorical")
pair_cols = [c for c in COLUMNS if c[1] != "Label"]
for i in range(0, len(pair_cols), PER_ROW):
    for col, (label, name, explode) in zip(st.columns(PER_ROW), pair_cols[i : i + PER_ROW], strict=False):
        get = queries.crosstab_exploded("Label", name) if explode else queries.crosstab("Label", name)
        df = get.pl()
        col.pyplot(
            charts.heat(
                f"{label} × Label",
                _col(df, "col_value"),
                _col(df, "row_value"),
                _col(df, "n"),
                ordinal_cols=queries.ORDERED_LABELS,
            )
        )

st.header("Custom pair")
c1, _ = st.columns([1, 1])
with c1:
    choices = [c[1] for c in COLUMNS]
    col_a_sel = st.selectbox("rows", choices)
    col_b_sel = st.selectbox("cols", choices)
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

st.header("Experiment runs")
rows = _experiment_rows()
if rows:
    df = pl.DataFrame(rows).to_pandas()
    styled = df.style.format("{:.4f}", subset=["accuracy", "precision", "recall", "f1_score", "threshold"])
    st.dataframe(styled, width="stretch")

    thresholds = [r for r in rows if r.get("threshold") is not None]
    st.header("AUCPR")
    points = [
        (r["recall"], r["precision"], f"thr={r['threshold']}")
        for r in thresholds
        if r.get("recall") is not None and r.get("precision") is not None
    ]
    if points:
        st.pyplot(charts.pr_scatter(thresholds[0]["model"], points), width="content")
    else:
        st.caption("No scored runs with a threshold found under experiments/")
else:
    st.caption("No scored runs found under experiments/")

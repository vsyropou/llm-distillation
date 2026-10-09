"""Streamlit entry point for the labeled-statement analysis."""

import json
import re
import sys
from pathlib import Path

import duckdb
import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analysis import charts, queries  # noqa: E402
from analysis.charts import _col  # noqa: E402

EXPERIMENTS_DIR = ROOT / "experiments"
TS_PATTERN = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}(\.\d+)?$")


def _experiment_rows():
    """Score runs under experiments/<vendor>/<model>/<ts>/ as one row per (run, kind)."""
    rows = []
    for vendor_dir in EXPERIMENTS_DIR.glob("*"):
        if not vendor_dir.is_dir():
            continue
        for model_dir in vendor_dir.glob("*"):
            if not model_dir.is_dir():
                continue
            for run_dir in model_dir.glob("*"):
                if not run_dir.is_dir() or not TS_PATTERN.match(run_dir.name):
                    continue
                for kind in ("base", "tuned"):
                    meta_file = run_dir / f"score-{kind}-model-meta.json"
                    if not meta_file.exists():
                        continue
                    meta = json.loads(meta_file.read_text())
                    slug = meta.get("slug", f"{vendor_dir.name}/{model_dir.name}")
                    model = slug.split("/")[-1]
                    run_at = run_dir.name.split(".")[0]
                    rows.append(
                        {
                            "model": model,
                            "kind": kind,
                            "run_at": run_at,
                            "accuracy": round(meta["accuracy"], 4) if meta.get("accuracy") is not None else None,
                            "precision": round(meta["precision"], 4) if meta.get("precision") is not None else None,
                            "recall": round(meta["recall"], 4) if meta.get("recall") is not None else None,
                            "f1_score": round(meta["f1_score"], 4) if meta.get("f1_score") is not None else None,
                            "half_true": {True: "true", False: "false", None: "skip"}[meta.get("half-true")],
                            "quantization": meta.get("quantization"),
                            "threshold": meta.get("threshold"),
                        }
                    )
    rows.sort(key=lambda r: r.get("f1_score") or -1, reverse=True)
    return rows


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

st.header("Experiment runs")
rows = _experiment_rows()
if rows:
    import polars as pl

    df = pl.DataFrame(rows)
    sorted_rows = sorted(rows, key=lambda r: r.get("f1_score") or -1, reverse=True)
    top3 = {id(r) for r in sorted_rows[:3]}
    best = id(sorted_rows[0]) if sorted_rows else None

    def highlight(row):
        if id(row) == best:
            return ["background-color: #ffd5d5; font-weight: bold"] * len(row)
        if id(row) in top3:
            return ["background-color: #ffd5d5"] * len(row)
        return [""] * len(row)

    def emphasize_f1(col):
        return ["font-weight: bold"] * len(col)

    styled = (
        df.to_pandas()
        .style.apply(highlight, axis=1)
        .apply(emphasize_f1, subset=["f1_score"], axis=0)
        .format("{:.4f}", subset=["accuracy", "precision", "recall", "f1_score"])
    )
    st.dataframe(styled, width="stretch")
else:
    st.caption("No scored runs found under experiments/")

st.header("AUCPR")
points = [
    (r["recall"], r["precision"], f"thr={r['threshold']}")
    for r in _experiment_rows()
    if r.get("threshold") is not None and r.get("recall") is not None and r.get("precision") is not None
]
if points:
    slugs = {r["model"] for r in _experiment_rows() if r.get("threshold") is not None}
    st.pyplot(charts.pr_scatter(next(iter(slugs), "AUCPR"), points), width="content")
else:
    st.caption("No scored runs with a threshold found under experiments/")

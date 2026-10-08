# Streamlit insights

Launch the interactive dashboard to inspect the dataset (labels, features, base vs tuned scores, ROC, learning curves).

```bash
uv run streamlit run analysis/app.py
```

Open the browser at the printed local URL (default `http://localhost:8501`).
Pick a source from the sidebar (`data/*.csv` or `data/score-*.jsonl`) and inspect.

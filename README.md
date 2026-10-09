<p align="center">
  <img src="docs/images/Steampunk Veritas_ Justice in Bronze.png" alt="Veritas">
</p>

# Veritas

An LLM-based fact-checker: Base and LoRA-fine-tuned variant are served via llama.cpp served via FastAPI.

## Install & configure

Prerequisites:

- Python ≥ 3.13
- [uv](https://docs.astral.sh/uv/) — package/dependency manager (`curl -LsSf https://astral.sh/uv/install.sh | sh`)
- [Docker](https://www.docker.com/get-started) + the compose plugin
- (Optional) [Node.js](https://nodejs.org/en/download) for the presentation material.

Setup:

1. `uv sync` — install dependencies into `.venv/`.
2. `cp .env.example .env` and fill in values. Notable keys:
   - `API_TOKEN` — leave empty to disable bearer auth on `/api/v1/*`.
   - `KAFKA_BROKERS` — leave empty to disable audit logging.
   - `OTEL_ENDPOINT` — defaults are correct for host-run; compose overrides.
   - `MODEL_MODEL` / `MODEL_TUNED_MODEL` — paths used by the pipeline YAMLs via `{{ model }}` / `{{ tuned_model }}` templating (defaults cover `make start`).

## Run

All Python goes through `uv run app ...`.

### Offline data & tuning

| Task                        | Command                                                                                                                                   | Output                                                                  |
|-----------------------------|--------------------------------------------------------------------------------------------------------------------------------------------|-------------------------------------------------------------------------|
| Cleaning                    | `uv run app pipeline run` [`pipelines/data-preparation.yaml`](pipelines/data-preparation.yaml)                                            | `data/data-preparation.jsonl`                                           |
| Tuning prep    | `uv run app pipeline run` [`pipelines/prepare-sft.yaml`](pipelines/prepare-sft.yaml)                                                      | `data/prepare-sft.jsonl` |
| Fetch base GGUFs            | `make model-download` (→ [`scripts/model-download.sh`](scripts/model-download.sh))                                                        | `models/base/<hf-id>/`                                                  |
| Tune             | `uv run app model tune Qwen/Qwen2.5-0.5B-Instruct --data data/prepare-sft.jsonl` (→ [`app/cli/model.py`](app/cli/model.py))                 | `models/tuned/<vendor>/<slug>/<ts>/adapter*` + `metrics.json`           |
| Convert                     | `make model-convert` (→ [`Makefile`](Makefile))                                                                                         | `models/live/{base,tuned}/adapter.gguf`                                 |
| Stage                       | `make model-stage MODEL=…` (→ [`Makefile`](Makefile))                                                                                   | `models/live/{base,tuned}/` + llama services restarted                  |
| Score base                  | `uv run app model score` [`pipelines/score-base-model.yaml`](pipelines/score-base-model.yaml) `--model Qwen/Qwen2.5-0.5B-Instruct`          | `data/score-base-model/<model>/<ts>/score-base-model.jsonl`             |
| Score tuned                 | `uv run app model score` [`pipelines/score-tuned-model.yaml`](pipelines/score-tuned-model.yaml) `--model Qwen/Qwen2.5-0.5B-Instruct --q 4`        | `data/score-tuned-model/<model>/<ts>/score-tuned-model.jsonl`          |
| Visualisation               | `uv run streamlit run` [`analysis/app.py`](analysis/app.py)                                                                               |                                           |

Teacher-distillation variant (uses `{{ teacher_* }}` templating, env `MODEL_TEACHER_*`):

| Task                        | Command                                                                                                                              | Output                                       |
|-----------------------------|--------------------------------------------------------------------------------------------------------------------------------------|----------------------------------------------|
| Retrieval                   | `uv run app pipeline run` [`pipelines/evidence-retrieval.yaml`](pipelines/evidence-retrieval.yaml)                                   | `data/evidence-retrieval.jsonl`              |
| Teacher labels              | `uv run app pipeline run` [`pipelines/teacher-verdict.yaml`](pipelines/teacher-verdict.yaml)                                         | `data/teacher-verdict.jsonl` (6-point rubric + confidence + `evidence_sufficient`) |
| Teacher SFT prep            | `uv run app pipeline run` [`pipelines/prepare-teacher-sft.yaml`](pipelines/prepare-teacher-sft.yaml)                                 | `data/prepare-teacher-sft.jsonl` (binary, gated by `evidence_sufficient` + confidence threshold) |

Tuning params in [`hyperparameters/base.yaml`](hyperparameters/base.yaml).

### API

```bash
make start          # detached, dependencies + app (logs via docker compose logs)
make start-develop  # attached, rebuilds on code changes
```

App on `localhost:3000`. Swagger UI: <http://localhost:3000/app/docs> · ReDoc: <http://localhost:3000/app/redoc>.

`llama.cpp` backends: base on port `11434`, tuned on host `8081`.

Endpoints:
- `POST /api/v1/base/predict` — score with base model
- `POST /api/v1/tuned/predict` — score with tuned model
- `POST /api/v1/base/explain` — feature-importance
- `POST /api/v1/tuned/explain` — feature-importance

- `GET /healthz` · `/readyz` — k8s probes (Kafka + llama.cpp)
- `GET /metrics` — Prometheus exporter

Bearer auth on `/api/v1/*` when `API_TOKEN` is set. Full HTTP surface documented in [`app/api/factories.py`](app/api/factories.py).

### Tests & CI

```bash
make python-test      # pytest + coverage → htmlcov/
make python-lint      # ruff + ruff format + mypy (strict)
```

GitHub Actions: [`.github/workflows/test.yml`](.github/workflows/test.yml), [`.github/workflows/build.yml`](.github/workflows/build.yml). K8s Deployment + Service: [`k8s/deployment.yaml`](k8s/deployment.yaml).

### Observability

Compose brings up the local stack:

- **Prometheus** — http://localhost:9090 (scrapes the app's `/metrics`)
- **Jaeger** — http://localhost:16686 (OTel traces from `app/tracing.py`)
- **Kafka UI** — http://localhost:8080 (audit request/response topics written by `KafkaMiddleware`)
- **OTel collector** — OTLP HTTP on http://localhost:4318

See [`docker/docker-compose.yml`](docker/docker-compose.yml).

## Package structure

```
app/            FastAPI surface + CLI + pipeline + LLM wrappers
├── api/            factories.py (app_factory, middlewares), main.py (bootstrap)
├── models/         router.py (base/tuned /predict /explain), dependencies.py (DI), functions.py (score/predict/explain), tune.py (LoRA SFT)
├── pipeline/       base.py, runner.py, config.py (registries), transformers/
├── llms/           factory.py + OpenAI-compatible clients ({{ model }} templating)
├── cli/            typer: pipeline + model subcommands
├── config.py       AppConfig (env-driven), Sentry/Otel/Mlflow/Model sub-configs
├── checks/         /healthz /readyz
├── tracing.py      OTel setup
├── schemas.py      Document/Score/ModelResponse/Explanation/Features
├── templates.py    prompts
analysis/       Streamlit (queries.py, charts.py, app.py)
data/           raw csv + prepared jsonl + score jsonl
models/         base/<hf-id>/, tuned/<vendor>/<slug>/<ts>/, live/{base,tuned}/
pipelines/      YAML specs (data-prep, prepare-sft, score-{base,tuned})
hyperparameters/ LoRA + SFT params
docker/         compose files
docs/           slides, api/model notes
scripts/        model-download/convert/stage sh + smoke predict
k8s/            deployment.yaml
```

## Configuration

All runtime config resolves in [`app/config.py`](app/config.py) via [pydantic-settings](https://docs.pydantic.dev/latest/concepts/pydantic_settings/).

### Local (minimum)

Defaults cover everything; a single line is enough:

```bash
echo "ENVIRONMENT=local" > .env
```

`local`/`test` → `LocalConfig`.

### Production

`ENVIRONMENT=live` → `LiveConfig`. 

| Key | Example |
|---|---|
| `ENVIRONMENT` | `live` |
| `KAFKA_BROKERS` / `KAFKA_SASL_USERNAME` / `KAFKA_SASL_PASSWORD` | `broker:9092` / SASL creds |
| `SENTRY_DSN` | `https://…@sentry.io/…` |
| `OTEL_ENDPOINT` | `http://otel-collector:4318/v1/traces` |
| `MODEL_MODEL` / `MODEL_TUNED_MODEL` / `MODEL_BASE_URL` / `MODEL_TUNED_BASE_URL` | GGUF paths + serving endpoints |

## Architecture

The serving surface reuses the same `Pipeline` mechanism as offline prep — one pipeline for both.


```
                    ┌──────────────────────────┐
                    │  data/data.csv           │
                    └─────────────┬────────────┘
                                  │
        pipelines/*.yaml  ◄─────┐ │
     (YAML-driven: source →     │ │
      adapter → transformers →  │ │
      sampler → destination)    │ │
                                ▼ ▼
                  ┌─────────────────────────┐
     CSV ───────► │  pipelines/prepare-sft  │ ─► data/prepare-sft.jsonl
                  └─────────────┬───────────┘
                                │
                                ▼
                  ┌─────────────────────────┐
                  │  app/cli/model.py:tune  │ ─► models/tuned/<vendor>/<slug>/<ts>/
                  │  (trl.SFTTrainer +      │    + metrics.json
                  │   peft.LoRA)            │
                  └─────────────┬───────────┘
                                │
            make model-convert + make model-stage (llama.cpp)
                                │
                                ▼
                models/live/{base,tuned}/adapter.gguf
                                │
        ┌───────────────────────┴────────────────────────────┐
        │                                                    │
        ▼                                                    ▼
  llama-base  (host 11434)                            llama-tuned (host 8081)
  OpenAI-compatible                                   OpenAI-compatible
        │                                                    │
        └────────────────┬───────────────────────────────────┘
                         │
                         ▼
                ┌─────────────────┐           ┌────────────────────┐
   HTTP ──────► │ FastAPI app     │ /predict  │  app/models/       │
                │ app/api/        │ ─────────►│  router.py +       │
                │ factories.py    │           │  functions.py      │
                │                 │           │  predict() →       │
                │                 │           │  pipeline.process  │
                └─────┬───────────┘           └────────────────────┘
                      │
                      ▼  side effects
                Kafka audit · Prometheus /metrics · OTel traces · Sentry
```

## Analysis

Data preparation and experimentation visuals can be found in
[`analysis/app.py`](analysis/app.py) as a [Streamlit](https://streamlit.io/) app. This code is mainly claude generated. To host the stramlit app do:

```bash
uv run streamlit run analysis/app.py
```

You will find basic feature plots, pairwise feature comparisons and an interactive sql prompt. Also the experimentation results are visualized there.

## Training visualization

LoRA training runs log to TensorBoard (wired via `report_to: [tensorboard]` in [`hyperparameters/base.yaml`](hyperparameters/base.yaml)), events land under `docs/runs/<model>/<run>/`, e.g. `models/tuned/Qwen/Qwen2.5-1.5B-Instruct/2026-10-09T05:09:24.980960/runs`:

```bash
uv run tensorboard --logdir docs/runs
```

Tensoroboard is hosted at `http://localhost:6006`.



## Presentation

The slides in [`docs/slides.md`](docs/slides.md) are rendered with [Marp](https://marp.app/) (Markdown → presentation framework, runs on Node).

```bash
# Live preview (serves + reloads on save — omit --watch for one-shot HTML output)
npx @marp-team/marp-cli --watch docs/slides.md

# Export to PDF (--allow-local-files bundles local images under docs/)
npx @marp-team/marp-cli docs/slides.md --pdf --allow-local-files -o docs/slides.pdf
```

The committed [`docs/slides.html`](docs/slides.html) also opens directly in a browser.

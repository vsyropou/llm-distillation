---
marp: true
theme: default
paginate: true
style: |
  :root {
    --satalia-bg: #130d26;
    --satalia-purple: #9B4CFF;
    --satalia-purple-deep: #6B15D5;
    --satalia-green: #00ffa6;
    --satalia-cyan: #00E5FF;
  }
  section {
    background-color: var(--satalia-bg);
    color: #fff;
    font-family: "wpp", "Helvetica Neue", "Inter", Arial, sans-serif;
    justify-content: flex-start;
  }
  h1, h2 { margin-top: 0.2em; }
  h1, h2 {
    color: var(--satalia-purple);
    font-weight: 500;
    letter-spacing: 0.01em;
  }
  h1 {
    font-size: 2.4em;
    border-bottom: 2px solid rgba(155, 76, 255, 0.35);
    padding-bottom: 0.2em;
  }
  h2 {
    font-size: 1.6em;
  }
  strong { color: var(--satalia-green); font-weight: 600; }
  code, pre {
    background: rgba(155, 76, 255, 0.14);
    color: var(--satalia-cyan);
    border-radius: 4px;
  }
  a { color: var(--satalia-cyan); }
  table {
    background: rgba(155, 76, 255, 0.08) !important;
  }
  th, td {
    background: transparent !important;
    color: #fff !important;
    border-color: rgba(155, 76, 255, 0.25) !important;
    text-align: center !important;
  }
  thead th {
    background: rgba(155, 76, 255, 0.2) !important;
    color: var(--satalia-purple) !important;
  }
  tbody tr {
    background: transparent !important;
  }
  tbody tr:nth-child(even) {
    background: rgba(155, 76, 255, 0.04) !important;
  }
  section::after {
    color: var(--satalia-green);
  }
  .small { font-size: 0.6em; }
  table { font-size: 0.75em; }
  th, td { padding: 2px 8px !important; }
  .grid2x2 { display: grid; grid-template-columns: 1fr 1fr; gap: 14px 2px; width: 70%; margin: 0 auto; }
  .grid2x2 figure { display: flex; flex-direction: column; align-items: flex-start; margin: 0; }
  .grid2x2 figcaption {
    font-size: 0.5em;
    color: var(--satalia-cyan);
    padding: 0 0 2px 0;
  }
  .grid2x2 img { width: 80%; height: auto; margin: 0; background: #fff; padding: 2px; border-radius: 3px; }
  .cols2 { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
---

# Fact-Checking with LLMs
subtitle TBD
@vasilis syropoulos

---

## Framing

Given: A labeled dataset of (political) statements.

Build: An **LLM** based fact checker.

Deliverables:
 1.  Metadata and label treatment.
 1.  Prompt design.
 4.  Cost of wrong decision.
 3.  Explainability.
 5.  Improves over base model.

--- 

## Outline
 1. Data exploration and preparation
 2. Model choice and tuning 
 3. Experimentation
 4. Reflection
 5. Architecture
 6. Shipment
 7. Closure

 

---

## 1 · Data exploration and preparation
Total data points: 9627
Num features: 7
Label cardinality: 6
Class imbalance: manageable ~17% per class except for `extremely-false` (~8%)
Avg statement token count: ~20
Conflicting labels: 4

---

## 1 · Data exploration and preparation
Label quantization: 
- TRUTHY: `true / mostly-true`
- FALSE: `false / barely-true / extremely-false`
- Experiment with `half_true` (drop record or set to `false`)

Standard pre processing for llms, see [../pipelines/data-preparation.yaml](../pipelines/data-preparation.yaml)

Launch [streamlit](streamlit.md) for distributions


---

## 2 · Model Choice / Tunning @ 1w, 18GB ra, no GPU
```
ROUND 0 — Zero-shot base models
┌─ 5 model configurations × {half-true → None | False} × quant {Q4 | Q8}
└─→ winner → ROUND 1 (3 epochs each)
    ├─ 1) LoRA
    ├─ 2) Teacher filtering  (drop human×teacher disagreements)
    └─ 3) Teacher threshold  (relabel ambiguities over threshold)
      → winner → FINAL (10+ epochs)
      → if (3) wins → threshold sweep → ROC
```

###### Models considered
	Qwen2.5-0.5B-Instruct Qwen2.5-1.5B-Instruct, SmolLM2-1.7B-Instruct, OLMo-2-0425-1B-Instruct, SmolLM2-135M-Instruct,SmolLM2-360M-Instruct

 - No cv hp tunning, common set here [hyperparameters/base.yaml](../hyperparameters/base.yaml)
 - Train / validation / test split: [80, 10, 10].


---

## 3 · Prompts: [app/templates.py](../app/templates.py)
Student (user):
 - Input: [statement, subjects, context]
 - Output: ["true", "false"]

Teacher (user):
- Inputs: [statement, speaker_name, context, evidence]
- Output: [label, confidence, sufficient_evidence]


Retrieval: [app/pipeline/transformers/retrieve.py](../app/pipeline/transformers/retrieve.py):
 - Used brave `lll_context` [api](https://api-dashboard.search.brave.com/documentation/services/llm-context)
 - Expcuded sources: ["politifact.com", "snopes.com", "factcheck.org"]
 - Data in the repo: [data/evidence-retrieval.jsonl.tar.gz](../data/evidence-retrieval.jsonl.tar.gz) 


---

## 3 · Metrics: [app/models/functions.py:evaluate()](../app/models/functions.py.py)

Consequences of misinformation may not manifest immediately


| speaker | verdict | error | cost | KEY METRIC | scale | is_important
|---|---|---|---|---|---|---|
| 😈 | ❌ | FP (type I) | lier gets free | **precision** | capital punishment| ✅ |
| 😇 | ❌ | FN (type II)| honest gets blamed | **recall** | cancer detection | ✅ |


Need either balanced accuracy or f1score

---

## 4 · Experimentation Results

### ROUND 0

| model | half_true | q | f1 | prec | rec |
|---|---|---|---|---|---|
| Qwen2.5-1.5B-Instruct | skip | Q4 | .474 | .423 | **.540** |
| SmolLM2-1.7B-Instruct | skip | Q4 | .468 | .400 | .563 |
| SmolLM2-1.7B-Instruct | false | Q4 | .464 | .402 | .549 |
| OLMo-2-0425-1B-Instruct | false | Q4 | .465 | .383 | .590 |
| OLMo-2-0425-1B-Instruct | skip | Q4 | .463 | .391 | .569 |

### ROUND 1

| model | strategy |f1 | prec | rec | acc |
|---|---|---|---|---|---|
| Qwen2.5-1.5B-Instruct | lora |.527 | .592 | .475 | .623 |
| Qwen2.5-1.5B-Instruct | filtering |.527 | .592 | .475 | .623 |
| Qwen2.5-1.5B-Instruct | threshold |.527 | .592 | .475 | .623 |

---


### ROUND1 — learning curves (Qwen2.5-1.5B, lora)

<div class="grid2x2">
  <figure>
    <img src="images/learning-curves/Qwen2.5-1.5B-Instruct/lora/train_loss.svg">
    <figcaption>train_loss</figcaption>
  </figure>
  <figure>
    <img src="images/learning-curves/Qwen2.5-1.5B-Instruct/lora/eval_loss.svg">
    <figcaption>eval_loss</figcaption>
  </figure>
  <figure>
    <img src="images/learning-curves/Qwen2.5-1.5B-Instruct/lora/train_learning_rate.svg">
    <figcaption>train_learning_rate</figcaption>
  </figure>
  <figure>
    <img src="images/learning-curves/Qwen2.5-1.5B-Instruct/lora/train_mean_token_accuracy.svg">
    <figcaption>train_mean_token_accuracy</figcaption>
  </figure>
</div>

Achieved learning, see [tensorboard](tensorboard.md)

---

## 4 · Experimentation Results

### FINAL

--


---

## 4 · Explainability

Choices:
 - Nudge or alter tokens (subjective)
 - Omit features from the context (subjective) ✅
 - Ask the same llm (subjective)
 - Rag another llm (objective)

Needed to manipulate logits :grimacing: : [app/models/functions.py](../app/models/functions.py:confidence())


---

## 5 · Endpoints: [api docs](api-docs.md)

[`ModelRequest`](../app/schemas.py) → [`ModelResponse`](../app/schemas.py)


  ### /predict

  ```json
  Request:
  [{
    "statement": "The stimulus created 25 million jobs.",
    "features": { "speaker_name": "B. Obama" },
    "label": "half-true"
  }]

  Response:
  {
    "scores": [{ "is_true": false, "odds": 0.31, "softmax": 0.27 }],
    "metrics": { "accuracy": 0.578, "precision": 0.519, "recall": 0.640, "f1_score": 0.573 },
    "meta": {}
  }
```

---

## 5 · Endpoints: [api docs](api-docs.md)

###   /explain
```json
  Request:
  [{
    "statement": "Unemployment is at a 40-year low.",
    "features": { "speaker_name": "D. Trump", "subjects": "economy,jobs" }
  }]

  Response (original + per-feature deltas):
  [{
    "original": { "scores": [{ "is_true": true, "odds": 0.82, "softmax": 0.91 }] },
    "feature_importance": [
      { "name": "speaker_name", "score": { "is_true": false, "odds": 0.21, "softmax": 0.33 } },
      { "name": "subjects",     "score": { "is_true": true,  "odds": 0.65, "softmax": 0.74 } }
    ]
  }]
```
---


## 7 · Summary (Ship it ?)

<div class="cols2">
<div>

### Deliverables
1. Metadata and label treatment ✅
2. Prompt design ✅
3. Cost of wrong decision ✅
4. Explainability ✅
5. Improves over base model ✅

</div>
<div>

### `redyz`
- Containerized: [Dockerfile](../docker/Dockerfile) ✅
- Observability: [tracing](../app/tracing.py) ✅
- Monitoring: [prometheus](../app/api/middlewares/metrics.py) ✅
- Audit: [events](../app/api/middlewares/events.py) ✅
- Artifact tracking: mlflow 🪓
- DAG scheduling: argo/kubeflow 🪓
- RAG indexing: qdrant/chroma 🪓
- Deploy: ray? 🎅

</div>
</div>

---


## 43 - Appendix

Keep test set human-only; everything else fixed.
here ar ehte papers are browserred through

| exp | rule |
|---|---|
| E0 | baseline |
| E1 | drop `half-true` |
| E2 | keep only teacher-agrees + conf ≥ .80/.90 |
| E4 | relabel binary disagreements when teacher conf ≥ .95 |
| E5 | rescue `half-true` via high-conf teacher |
| — | weight instead of discard (later) |

Precedents: Confident Learning (prune), Co-teaching (select),
Noisy Student (pseudo-label). Never teacher-touch the held-out test.

---


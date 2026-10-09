---
marp: true
theme: default
paginate: true
style: |
  :root {
    --bg: #130d26;
    --purple: #9B4CFF;
    --purple-deep: #6B15D5;
    --green: #00ffa6;
    --cyan: #00E5FF;
  }
  section {
    background-color: var(--bg);
    color: #fff;
    font-family: "wpp", "Helvetica Neue", "Inter", Arial, sans-serif;
    justify-content: flex-start;
  }
  h1, h2 { margin-top: 0.2em; }
  h1, h2 {
    color: var(--purple);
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
  strong { color: var(--green); font-weight: 600; }
  code, pre {
    background: rgba(155, 76, 255, 0.14);
    color: var(--cyan);
    border-radius: 4px;
  }
  a { color: var(--cyan); }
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
    color: var(--purple) !important;
  }
  tbody tr {
    background: transparent !important;
  }
  tbody tr:nth-child(even) {
    background: rgba(155, 76, 255, 0.04) !important;
  }
  section::after {
    color: var(--green);
  }
  .small { font-size: 0.6em; }
  table { font-size: 0.75em; }
  th, td { padding: 2px 8px !important; }
  .grid2x2 { display: grid; grid-template-columns: 1fr 1fr; gap: 14px 2px; width: 70%; margin: 0 auto; }
  .grid2x2 figure { display: flex; flex-direction: column; align-items: flex-start; margin: 0; }
  .grid2x2 figcaption {
    font-size: 0.5em;
    color: var(--cyan);
    padding: 0 0 2px 0;
  }
  .grid2x2 img { width: 80%; height: auto; margin: 0; background: #fff; padding: 2px; border-radius: 3px; }
  .grid2x2 img.shrink { width: 55%; margin: 0 auto; display: block; }
  .cols2 { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; }
  .byline {
    position: absolute;
    bottom: 1em;
    right: 1.5em;
    font-size: 0.6em;
    color: var(--cyan);
  }
---

# Veritas
a Fact-Checking system
<span class="byline">@vasilis-syropoulos</span>
<!-- paginate: false -->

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
 1. Data Preparation
 2. Model Selection 
 3. Prompts
 4. Metrics
 3. Experimentation
 6. Explainability
 7. Summary

 

---

## 1 · Data Preparation
Total data points: `9627`
Num features: `7`
Label cardinality: `6`
Class imbalance: manageable `~17%` per class except for `extremely-false ~8%`
Avg statement token count: `~20`
Conflicting labels: `4`

---

## 1 · Data preparation
Label quantization: 
- TRUTHY: `true / mostly-true`
- FALSY: `false / barely-true / extremely-false`
- Experiment with `half_true` (drop record or set to `false`)

Standard pre processing for llms, see [../pipelines/data-preparation.yaml](../pipelines/data-preparation.yaml)

Launch [streamlit](streamlit.md) for distributions


---

## 2 · Model Selection @ 1w, 18GB ram, no GPU
```
ROUND 0 — Zero-shot base models
┌─ 5 model configurations × {half-true → None | False} × quant {Q4 | Q8}
└─→ winner → ROUND 1 (3 epochs each)
    ├─ 1) LoRA
    ├─ 2) Teacher threshold (drop ambiguous points over threshold)
    └─ 3) Teacher editing (relabel ambiguities)
      → winner → FINAL
      → if (2) wins → threshold sweep → aucpr
```

###### Models considered
	Qwen2.5-0.5B-Instruct Qwen2.5-1.5B-Instruct, SmolLM2-1.7B-Instruct, OLMo-2-0425-1B-Instruct, SmolLM2-135M-Instruct,SmolLM2-360M-Instruct

 - No cv hp tunning, forzenset: [hyperparameters/base.yaml](../hyperparameters/base.yaml)
 - Train / validation / test split: 80 / 10 / 10.


---

## 3 · Prompts: [app/templates.py](../app/templates.py)
Student (user):
 - Input: [statement, subjects, context]
 - Output: ["true", "false"]

Teacher (user):
- Inputs: [statement, speaker name, context, evidence]
- Output: [label, confidence $k$, sufficient evidence]


Retrieval: [app/pipeline/transformers/retrieve.py](../app/pipeline/transformers/retrieve.py):
 - Used brave `lll_context` [api](https://api-dashboard.search.brave.com/documentation/services/llm-context)
 - Expcuded sources: ["politifact.com", "snopes.com", "factcheck.org"]
 - Data in the repo: [data/evidence-retrieval.jsonl.tar.gz](../data/evidence-retrieval.jsonl.tar.gz) 


---

## 4 · Metrics: [app/models/functions.py:evaluate()](../app/models/functions.py)

Consequences of misinformation may not manifest immediately


| speaker | verdict | error | cost | KEY METRIC | scale | is_important
|---|---|---|---|---|---|---|
| 😈 | ❌ | FP (type I) | lier gets free | **precision** | capital punishment| ✅ |
| 😇 | ❌ | FN (type II)| honest gets blamed | **recall** | cancer detection | ✅ |


Need either balanced accuracy or f1score

---

## 5 · Experimentation



| ROUND 0 - model | half_true | q | f1 | prec | rec |
|---|---|---|---|---|---|
| Qwen2.5-1.5B-Instruct | skip | Q4 | **.474** | **.423** | **.540** |
| SmolLM2-1.7B-Instruct | skip | Q4 | .468 | .400 | .563 |
| SmolLM2-1.7B-Instruct | false | Q4 | .464 | .402 | .549 |
| OLMo-2-0425-1B-Instruct | false | Q4 | .465 | .383 | .590 |
| OLMo-2-0425-1B-Instruct | skip | Q4 | .463 | .391 | .569 |

##### Teacher Confidence: $k [0,1]$

| ROUND 1 - model | $k$ |f1 | prec | rec | acc |
|---|---|---|---|---|---|
| Qwen2.5-1.5B-Instruct | 0.7 |**.700** | **.724** | **.519** | **.605** |
| Qwen2.5-1.5B-Instruct | 0.8 |.636 | .609 | .496 | .546 |
| Qwen2.5-1.5B-Instruct | 0.9 |.608 | .580 | .419 | .486 |
| Qwen2.5-1.5B-Instruct | 0.95 |.597 | .557 | .434 | .488 |

---


### ROUND 1 — Learning Curves Qwen2.5-1.5B: lora @ 3 epochs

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


### FINAL — Learning Curves: Qwen2.5-1.5B @ 6 epochs
#### Teacher Confidence Threshold: $k=0.7$
<div class="grid2x2">
  <figure>
    <img src="images/learning-curves/Qwen2.5-1.5B-Instruct/assisted/train_loss.svg">
    <figcaption>train_loss</figcaption>
  </figure>
  <figure>
    <img src="images/learning-curves/Qwen2.5-1.5B-Instruct/assisted/eval_loss.svg">
    <figcaption>eval_loss</figcaption>
  </figure>
  <figure>
    <img src="images/learning-curves/Qwen2.5-1.5B-Instruct/assisted/train_learning_rate.svg">
    <figcaption>train_learning_rate</figcaption>
  </figure>
  <figure>
    <img class="shrink" src="images/learning-curves/Qwen2.5-1.5B-Instruct/4c1a1a542af4a005a35aeade071d106d.png">
    <figcaption>aucpr</figcaption>
  </figure>
</div>

```Note the loss slope change at step 200 when lr changes ```

---

## 6 · Explainability

Choices:
 - Nudge or alter tokens (subjective)
 - Omit features from the context (subjective) ✅
 - Ask the same llm (subjective)
 - Rag another llm (objective)

Needed to manipulate logits :grimacing: : [app/models/functions.py:confidence()](../app/models/functions.py)

---

## 7 · Endpoints: [api docs](api-docs.md)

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

## 7 · Endpoints: [api docs](api-docs.md)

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


## 8 · Summary.... ship it ?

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

### `/redyz`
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


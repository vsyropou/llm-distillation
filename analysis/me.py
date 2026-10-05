import json
from pathlib import Path

ROOT = Path("/Users/vsyropou/Documents/appl/ass/satalia/app/experiments/Qwen/Qwen2.5-1.5B-Instruct")


def evaluate(verdicts: list[bool], labels: list[int]):
    """Score verdicts against labels (1 = true, 0 = false)."""
    tp = sum(1 for v, y in zip(verdicts, labels, strict=True) if v and y is True)
    fp = sum(1 for v, y in zip(verdicts, labels, strict=True) if v and y is False)
    fn = sum(1 for v, y in zip(verdicts, labels, strict=True) if not v and y is True)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    accuracy = sum(1 for v, y in zip(verdicts, labels, strict=True) if v == (y == 1)) / len(labels)
    return {"accuracy": accuracy, "precision": precision, "recall": recall, "f1_score": f1}


vmap = {
    "half-true": True,
    "extremely-false": False,
    "mostly-true": True,
    "true": True,
    "false": False,
    "barely-true": False,
}

# confusion

for p in [
    "2026-10-05 19:01:02.706272+00:00/score-base-model.jsonl",
    "2026-10-05 19:06:48.407462+00:00/score-tuned-model.jsonl",
]:
    file = open(ROOT / p)
    print()
    print(p)

    data = [json.loads(y) for y in file.readlines()]

    verdicts = [d["metadata"]["is_true"] for d in data]
    labels = [vmap[d["metadata"]["Label"]] for d in data]

    print(evaluate(verdicts=verdicts, labels=labels))


# # learning
# data = json.load(open(ROOT / "models" / "factcheck" / "metrics.json"))

# train = [d["loss"] for d in data[:-1] if d.get("loss", None)]
# eval = [d["eval_loss"] for d in data[:-1] if d.get("eval_loss", None)]

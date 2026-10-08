# TensorBoard

Visualize training runs (loss, learning rate, token accuracy).

```bash
uv run tensorboard --logdir docs/runs
```

Open the printed local URL (default `http://localhost:6006`). Pick a run from the left sidebar (e.g. `Qwen2.5-1.5B-Instruct/lora`).

Run file lives at `docs/runs/Qwen2.5-1.5B-Instruct/lora/events.out.tfevents.*`; logging is wired via `report_to: [tensorboard]` in `hyperparameters/base.yaml`.

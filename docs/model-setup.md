# Model setup

Fetch base GGUFs and stage (base + tuned) into `models/live/` before starting the app.

```bash
make model-download                                                    # fetch base GGUFs
make model-stage MODEL=Qwen/Qwen2.5-1.5B-Instruct                      # hardlink into models/live, bounce llama services
```

After staging, `make start` boots the app with `llama-base` on host `11434` and `llama-tuned` on host `8081`. Full details: [`../Makefile`](../Makefile).

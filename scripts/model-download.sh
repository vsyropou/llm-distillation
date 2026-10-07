#!/usr/bin/env zsh
# Fetch base models (GGUF) into models/. Run from repo root.
set -euo pipefail

MODELS_DIR="${MODELS_DIR:-models}"

typeset -A MODELS=(


    # --- Qwen 2.5 ---
    "Qwen/Qwen2.5-0.5B-Instruct" \
    "https://huggingface.co/bartowski/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/Qwen2.5-0.5B-Instruct-Q8_0.gguf"

    "Qwen/Qwen2.5-1.5B-Instruct" \
    "https://huggingface.co/bartowski/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/Qwen2.5-1.5B-Instruct-Q8_0.gguf"

    "Qwen/Qwen2.5-3B-Instruct" \
    "https://huggingface.co/bartowski/Qwen2.5-3B-Instruct-GGUF/resolve/main/Qwen2.5-3B-Instruct-Q8_0.gguf"


    # --- Qwen 3 ---
    "Qwen/Qwen3-0.6B" \
    "https://huggingface.co/ggml-org/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B-Q8_0.gguf"

    "Qwen/Qwen3-1.7B" \
    "https://huggingface.co/Qwen/Qwen3-1.7B-GGUF/resolve/main/Qwen3-1.7B-Q8_0.gguf"


    # --- SmolLM2 ---
    "HuggingFaceTB/SmolLM2-135M-Instruct" \
    "https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/main/SmolLM2-135M-Instruct-Q8_0.gguf"

    "HuggingFaceTB/SmolLM2-360M-Instruct" \
    "https://huggingface.co/bartowski/SmolLM2-360M-Instruct-GGUF/resolve/main/SmolLM2-360M-Instruct-Q8_0.gguf"

    "HuggingFaceTB/SmolLM2-1.7B-Instruct" \
    "https://huggingface.co/bartowski/SmolLM2-1.7B-Instruct-GGUF/resolve/main/SmolLM2-1.7B-Instruct-Q8_0.gguf"


    # --- TinyLlama ---
    "TinyLlama/TinyLlama-1.1B-Chat-v1.0" \
    "https://huggingface.co/tensorblock/TinyLlama-1.1B-Chat-v1.0-GGUF/resolve/main/TinyLlama-1.1B-Chat-v1.0-Q8_0.gguf"


)

for name in "${(k)MODELS[@]}"; do
    dest="${MODELS_DIR}/base/${name}/adapter.gguf"
    mkdir -p "$(dirname "${dest}")"
    echo "Downloading ${name}..."
    curl -fL --retry 3 -o "${dest}" "${MODELS[$name]}"
done

echo "Downloaded ${#MODELS[@]} base models to ${MODELS_DIR}/"
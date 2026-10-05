#!/usr/bin/env zsh
# Fetch base models (GGUF) into models/. Run from repo root.
set -euo pipefail

MODELS_DIR="${MODELS_DIR:-models}"

typeset -A MODELS=(
    "Qwen/Qwen2.5-0.5B-Instruct" "https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/qwen2.5-0.5b-instruct-q4_k_m.gguf"
    "Qwen/Qwen2.5-1.5B-Instruct" "https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/qwen2.5-1.5b-instruct-q4_k_m.gguf"
    "Qwen/Qwen2.5-3B-Instruct" "https://huggingface.co/Qwen/Qwen2.5-3B-Instruct-GGUF/resolve/main/qwen2.5-3b-instruct-q4_k_m.gguf"
    "Qwen/Qwen3-1.7B" "https://huggingface.co/Qwen/Qwen3-1.7B-GGUF/resolve/main/Qwen3-1.7B-Q8_0.gguf"
)

for name in "${(k)MODELS[@]}"; do
    dest="${MODELS_DIR}/base/${name}/adapter.gguf"
    mkdir -p "$(dirname "${dest}")"
    echo "Downloading ${name}..."
    curl -fL --retry 3 -o "${dest}" "${MODELS[$name]}"
done

echo "Downloaded ${#MODELS[@]} base models to ${MODELS_DIR}/"
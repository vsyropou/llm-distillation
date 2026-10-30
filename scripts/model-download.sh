#!/usr/bin/env zsh
# Fetch base models (GGUF) into models/. Run from repo root.
set -euo pipefail

MODELS_DIR="${MODELS_DIR:-models}"

typeset -A MODELS=(

    # --- Qwen 2.5 ---

    "Qwen/Qwen2.5-0.5B-Instruct" \
    "https://huggingface.co/bartowski/Qwen2.5-0.5B-Instruct-GGUF/resolve/main/Qwen2.5-0.5B-Instruct-Q4_K_M.gguf"

    "Qwen/Qwen2.5-1.5B-Instruct" \
    "https://huggingface.co/bartowski/Qwen2.5-1.5B-Instruct-GGUF/resolve/main/Qwen2.5-1.5B-Instruct-Q4_K_M.gguf"


#     # --- Qwen 3 ---
#
#     "Qwen/Qwen3-0.6B" \
#     "https://huggingface.co/QuantFactory/Qwen3-0.6B-GGUF/resolve/main/Qwen3-0.6B.Q4_K_M.gguf"
#
#
#     # --- SmolLM2 ---
#
#     "HuggingFaceTB/SmolLM2-135M-Instruct" \
#     "https://huggingface.co/bartowski/SmolLM2-135M-Instruct-GGUF/resolve/main/SmolLM2-135M-Instruct-Q4_K_M.gguf"
#
#     "HuggingFaceTB/SmolLM2-360M-Instruct" \
#     "https://huggingface.co/bartowski/SmolLM2-360M-Instruct-GGUF/resolve/main/SmolLM2-360M-Instruct-Q4_K_M.gguf"
#
#     "HuggingFaceTB/SmolLM2-1.7B-Instruct" \
#     "https://huggingface.co/bartowski/SmolLM2-1.7B-Instruct-GGUF/resolve/main/SmolLM2-1.7B-Instruct-Q4_K_M.gguf"
#
#
#     # --- TinyLlama ---
#     "TinyLlama/TinyLlama-1.1B-Chat-v1.0" \
#     "https://huggingface.co/TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF/resolve/main/tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf"
#
#     # --- Llama 3.2 ---
#     "meta-llama/Llama-3.2-1B-Instruct" \
#     "https://huggingface.co/bartowski/Llama-3.2-1B-Instruct-GGUF/resolve/main/Llama-3.2-1B-Instruct-Q4_K_M.gguf"
#
#     # --- Gemma 3 ---
#     "google/gemma-3-1b-it" \
#     "https://huggingface.co/bartowski/google_gemma-3-1b-it-GGUF/resolve/main/google_gemma-3-1b-it-Q4_K_M.gguf"
#
#     # --- OLMo 2 ---
#     "allenai/OLMo-2-0425-1B-Instruct" \
#     "https://huggingface.co/allenai/OLMo-2-0425-1B-Instruct-GGUF/resolve/main/OLMo-2-0425-1B-Instruct-Q4_K_M.gguf"
#
#     # --- StableLM 2 ---
#     "stabilityai/stablelm-2-1_6b-chat" \
#     "https://huggingface.co/RichardErkhov/stabilityai_-_stablelm-2-1_6b-chat-gguf/resolve/main/stablelm-2-1_6b-chat.Q4_K_M.gguf"
)

downloaded=0
skipped=0

for name in "${(k)MODELS[@]}"; do
    dest="${MODELS_DIR}/base/${name}/adapter.gguf"

    if [[ -s "$dest" ]]; then
        echo "[SKIP] ${name} — file already exists: ${dest}"
        (( ++skipped ))
        continue
    fi

    mkdir -p "$(dirname "$dest")"

    echo "[DOWNLOAD] ${name}..."

    # Download to a temporary file so failures don't leave
    # an incomplete adapter.gguf that gets skipped next time.
    tmp="${dest}.part"

    curl -fL --retry 3 -C - -o "$tmp" "${MODELS[$name]}"
    mv "$tmp" "$dest"

    echo "[OK] ${name}"
    (( ++downloaded ))
done

echo ""
echo "Finished: ${downloaded} downloaded, ${skipped} skipped."

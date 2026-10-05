#!/usr/bin/env bash
# Convert LoRA weights in models/tuned/<model>/ to adapter.gguf via llama.cpp.
# Continues past failed conversions; exits non-zero if any failed. Run from repo root.
set -uo pipefail

MODELS_DIR="${MODELS_DIR:-models}"
TUNED_DIR="${MODELS_DIR}/tuned"
LLAMACPP_DIR="${LLAMACPP_DIR:-.llama.cpp}"

if [ ! -d "${TUNED_DIR}" ]; then
    echo "No tuned models found at ${TUNED_DIR}. Nothing to convert."
    exit 0
fi

if [ ! -d "${LLAMACPP_DIR}" ]; then
    echo "Cloning llama.cpp to ${LLAMACPP_DIR}..."
    git clone --depth 1 https://github.com/ggml-org/llama.cpp "${LLAMACPP_DIR}"
fi

rc=0
converted=0
failed=()
for dir in "${TUNED_DIR}"/*/; do
    model="$(basename "${dir%/}")"
    echo "Converting ${model} -> ${dir}adapter.gguf"
    if uv run python "${LLAMACPP_DIR}/convert_lora_to_gguf.py" "${dir}" --outfile "${dir}adapter.gguf"; then
        converted=$((converted + 1))
    else
        echo "WARNING: conversion failed for ${model}, continuing." >&2
        failed+=("${model}")
        rc=1
    fi
done

echo "Converted ${converted} model(s)."
if [ "${#failed[@]}" -gt 0 ]; then
    echo "Failed: ${failed[*]}" >&2
fi
exit "${rc}"

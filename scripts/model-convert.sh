#!/usr/bin/env bash
# Convert LoRA adapters under models/tuned/<vendor>/<slug>/<timestamp>/ to GGUF via llama.cpp.
# Picks the newest timestamp per slug; writes <timestamp>/adapter.gguf next to the source.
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

# newest-first list of leaf dirs; filter to those containing adapter_config.json
# subshell body (parenthesised): `return` inside guards against multi-iteration,
# but ALSO has to handle paths-with-spaces (timestamps contain ":" / "+00:00" but no spaces;
# still, use null-delimited read to stay safe).
newest_adapter_leaf() (
    ls -td "$1"/*/ 2>/dev/null | while IFS= read -r d; do
        if [ -f "${d}adapter_config.json" ]; then
            echo "${d}"
            exit 0
        fi
    done
)

rc=0
converted=0
failed=()
# iterate <vendor>/<slug>/ two levels deep; output lands next to the tuned leaf
for slug_dir in "${TUNED_DIR}"/*/*/; do
    slug="$(basename "${slug_dir%/}")"
    leaf=$(newest_adapter_leaf "${slug_dir}")
    if [ -z "${leaf}" ]; then
        echo "Nothing to convert under ${slug_dir}" >&2
        continue
    fi
    echo "Converting ${slug} -> ${leaf}adapter.gguf"
    if uv run python "${LLAMACPP_DIR}/convert_lora_to_gguf.py" "${leaf}" --outfile "${leaf}adapter.gguf"; then
        converted=$((converted + 1))
    else
        echo "WARNING: conversion failed for ${slug}, continuing." >&2
        failed+=("${slug}")
        rc=1
    fi
done

echo "Converted ${converted} model(s)."
if [ "${#failed[@]}" -gt 0 ]; then
    echo "Failed: ${failed[*]}" >&2
fi
exit "${rc}"

#!/usr/bin/env bash
# Stage base (+optional tuned) into the standard live dir consumed by the llama.cpp compose services.
# Run from repo root; `make model-stage MODEL=...` is the usual entry point.
#
#   scripts/model-stage.sh <base-model> [<tuned-slug>]
#   e.g. Qwen/Qwen2.5-0.5B-Instruct
#
# Inputs:
#   BASE  (required) HuggingFace id; file expected at models/base/<id>/adapter.gguf
#   TUNED (optional) directory under models/tuned/; if omitted we auto-discover by matching
#   either the slug (`${BASE##*/}`) or vendor prefix (`${BASE%%/*}`) of BASE against that dir.
#
# Cleanup rule: only replace what we restage. live/base is always rebuilt; live/tuned is
# wiped only when we just staged a new adapter, so a prior tuned keeps getting served
# on pure base-only runs.

set -euo pipefail

MODELS_DIR="${MODELS_DIR:-models}"

usage() {
    echo "usage: model-stage.sh <base-model> [<tuned-model>]" >&2
    # list what model-download.sh has actually fetched, so a typo gives useful feedback
    if [ -d "${MODELS_DIR}/base" ]; then
        echo "available base models:" >&2
        find "${MODELS_DIR}/base" -mindepth 2 -maxdepth 2 -name adapter.gguf 2>/dev/null \
            | sed "s|${MODELS_DIR}/base/||; s|/adapter.gguf||" | sed 's/^/  /' >&2
    else
        echo "no base models yet — run scripts/model-download.sh" >&2
    fi
    exit 1
}
BASE="${1:-}"
[ -z "${BASE}" ] && usage
TUNED="${2:-}"

# ---------- stage base (required; missing => hard fail)
BASE_SRC="${MODELS_DIR}/base/${BASE}/adapter.gguf"
if [ ! -f "${BASE_SRC}" ]; then
    echo "Base model '${BASE}' not found at ${BASE_SRC}. Run scripts/model-download.sh first." >&2
    exit 1
fi
rm -rf "${MODELS_DIR}/live/base"
mkdir -p "${MODELS_DIR}/live/base"
# hardlink, not copy: GGUF files are big & immutable; linking is atomic and instant
ln -f "${BASE_SRC}" "${MODELS_DIR}/live/base/adapter.gguf"
# MODEL marker so compose --alias / consumers can see which base is staged
printf '%s\n' "${BASE}" > "${MODELS_DIR}/live/base/MODEL"
echo "Staged base: ${MODELS_DIR}/base/${BASE}"

# ---------- stage tuned (optional; missing sources are soft-fail unless caller asked explicitly)
TUNED_OK=false
# skip discovery entirely when models/tuned/ doesn't exist yet — nothing to find
if [ -n "${TUNED}" ] || [ -d "${MODELS_DIR}/tuned" ]; then
    SRC="${MODELS_DIR}/tuned/${TUNED}"
    # auto-discover: newest converted GGUF four levels in (<vendor>/<slug>/<ts>/adapter.gguf)
    if [ -z "${TUNED}" ]; then
        match=$(find "${MODELS_DIR}/tuned" -mindepth 4 -maxdepth 4 -name adapter.gguf 2>/dev/null \
            | grep -F "${BASE##*/}" | sort -r | head -1 || true)
        [ -n "${match}" ] && SRC="$(dirname "${match}")"
    fi
    # only wipe live/tuned when we actually have a replacement ready
    if [ -f "${SRC}/adapter.gguf" ]; then
        rm -rf "${MODELS_DIR}/live/tuned"
        mkdir -p "${MODELS_DIR}/live/tuned"
        ln -f "${SRC}/adapter.gguf" "${MODELS_DIR}/live/tuned/adapter.gguf"
        # marker is just vendor/slug; timestamp stripped per user request
        printf '%s\n' "${SRC#"${MODELS_DIR}/tuned/"}" | cut -d/ -f1,2 > "${MODELS_DIR}/live/tuned/MODEL"
        echo "Staged tuned: $(cut -d/ -f1,2 <<< "${SRC#"${MODELS_DIR}/tuned/"}")"
        TUNED_OK=true
    fi
fi

# ---------- final verdict: explicit tuned request with no match => hard fail;
# auto-discovery missing => base-only run, leave whatever was in live/tuned alone.
if [ "${TUNED_OK}" = "false" ]; then
    if [ -n "${TUNED}" ]; then
        echo "ERROR: tuned adapter '${TUNED}' not found." >&2
        exit 1
    fi
    echo "No tuned adapter found; base staged. Existing live/tuned untouched." >&2
fi

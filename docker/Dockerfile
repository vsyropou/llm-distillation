# Build stage: resolve deps with uv into a clean venv
ARG UV_IMAGE=astral/uv:0.12.19-python3.13-trixie-slim@sha256:aba5f865793af9275ceaa06d30935dfc6db8b81969c9fb099b0ebca6396b189e
ARG PYTHON_IMAGE=python:3.13-slim-trixie@sha256:bf44cdfcb76cd3b41e879bc058fc37ec5872002ccfde7fcb765e218cde0cd79c

FROM ${UV_IMAGE} AS builder
ARG APP_NAME
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=0 \
    UV_PYTHON=python3.13

WORKDIR /${APP_NAME}
COPY pyproject.toml uv.lock ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-install-project --no-dev --no-cache

COPY ./${APP_NAME} /${APP_NAME}/${APP_NAME}
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --frozen --no-dev --no-cache

# Runtime stage: slim Python + venv only (no uv binary needed once deps are resolved)
FROM ${PYTHON_IMAGE} AS base
ARG APP_NAME
ENV APP_NAME=${APP_NAME}

RUN apt-get update \
    && apt-get install --no-install-recommends -y ca-certificates \
    && rm -rf /var/lib/apt/lists/*

COPY --from=builder /${APP_NAME} /${APP_NAME}
COPY ./scripts/start.sh /start.sh

# Drop caches/bytecode that uv might have emitted anyway
RUN find /${APP_NAME} -type d -name __pycache__ -exec rm -rf {} + 2>/dev/null || true \
    && find /${APP_NAME} -type f -name "*.pyc" -delete \
    && useradd appuser -m -s /bin/bash \
    && chown -R appuser:appuser /${APP_NAME} /start.sh \
    && chmod +x /start.sh

ENV PATH="/${APP_NAME}/.venv/bin:$PATH" \
    PYTHONPATH=/${APP_NAME}

WORKDIR /${APP_NAME}
USER appuser

EXPOSE 8080

FROM base AS local
ENV ENVIRONMENT=local
CMD ["/start.sh", "--reload", "conf/logging.json"]

FROM base AS live
ENV ENVIRONMENT=live
CMD ["/start.sh", "conf/logging.prod.json"]

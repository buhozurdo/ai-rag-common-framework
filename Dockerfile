# syntax=docker/dockerfile:1.7
# ==============================================================
# AI RAG Common Framework - imagen de producción (multi-stage)
#
# Build:  docker build -t ai-rag-service .
# Run:    docker run --rm -p 8000:8000 --env-file .env ai-rag-service
#
# Para servir tu propia aplicación, define APP_FACTORY con la
# ruta de tu factory, por ejemplo: my_service.main:create_app
# ==============================================================

ARG PYTHON_VERSION=3.12

# ---------- Stage 1: build de dependencias y wheel ----------
FROM python:${PYTHON_VERSION}-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /build

COPY pyproject.toml README.md LICENSE ./
COPY src ./src

RUN python -m venv /opt/venv \
 && /opt/venv/bin/pip install --upgrade pip \
 && /opt/venv/bin/pip install ".[api,rag,mcp]"

# ---------- Stage 2: runtime mínimo y no-root ----------
FROM python:${PYTHON_VERSION}-slim AS runtime

ARG APP_UID=10001
ARG APP_GID=10001

ENV PATH="/opt/venv/bin:$PATH" \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    FRAMEWORK_ENV=production \
    APP_FACTORY=common_framework.api.app:create_app \
    HOST=0.0.0.0 \
    PORT=8000

RUN groupadd --system --gid ${APP_GID} app \
 && useradd --system --uid ${APP_UID} --gid app --home-dir /home/app --shell /usr/sbin/nologin app \
 && mkdir -p /home/app /data \
 && chown -R app:app /home/app /data

COPY --from=builder --chown=root:root /opt/venv /opt/venv

WORKDIR /home/app
USER app:app

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=3s --start-period=10s --retries=3 \
  CMD python -c "import os,urllib.request,sys; urllib.request.urlopen('http://127.0.0.1:%s/healthz' % os.environ.get('PORT','8000'), timeout=2); sys.exit(0)" || exit 1

# Shell form solo para expandir variables; uvicorn recibe el proceso como PID 1 vía exec.
CMD ["sh", "-c", "exec uvicorn --factory \"$APP_FACTORY\" --host \"$HOST\" --port \"$PORT\" --proxy-headers --forwarded-allow-ips \"${FORWARDED_ALLOW_IPS:-127.0.0.1}\""]

# syntax=docker/dockerfile:1

FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PORT=7860

COPY requirements-docker.txt requirements-monitoring.txt ./

RUN --mount=type=cache,target=/root/.cache/pip \
    pip install --timeout 120 --retries 5 \
        -r requirements-docker.txt -r requirements-monitoring.txt \
    && useradd --create-home --uid 10001 appuser

COPY app/ ./app/
COPY interfacegradio/ ./interfacegradio/
COPY models/ ./models/
COPY monitoring/ ./monitoring/

USER appuser

EXPOSE 7860

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:' + os.environ.get('PORT', '7860') + '/api/v1/health')" || exit 1

CMD ["sh", "-c", "exec uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-7860}"]

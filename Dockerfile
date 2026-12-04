# syntax=docker/dockerfile:1
# Reproducible runtime: pinned base image + hash-locked dependencies (pip --require-hashes).
FROM python:3.11.9-slim-bookworm

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONHASHSEED=0 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONPATH=/app/src

WORKDIR /app

# 1) dependencies first (cached layer); every wheel is verified against its sha256
COPY requirements.lock ./
RUN pip install --require-hashes --no-deps -r requirements.lock

# 2) source, tests and sample data
COPY pyproject.toml README.md SUBMISSION.md ./
COPY src ./src
COPY tests ./tests
COPY data/sample ./data/sample

# non-root runtime user
RUN useradd --uid 10001 --create-home ivp && mkdir -p /app/reports && chown -R ivp:ivp /app
USER ivp

EXPOSE 8000
ENTRYPOINT ["python", "-m", "ivp.cli"]
CMD ["run", "--data", "data/sample", "--out", "reports"]

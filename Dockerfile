# Energy Asset Digital Twin - Streamlit dashboard
#
# Python 3.12, not 3.14. The project targets 3.14 locally, but Prophet and
# several scientific wheels are still patchy on 3.14 inside slim Debian images,
# and 3.12 resolves the pinned set cleanly. Nothing in src/ depends on a
# 3.13+ feature.
#
# Build:  docker build -t volve-twin .
# Run:    docker run --rm -p 8502:8502 -v "$(pwd)/data:/app/data:ro" volve-twin
#
# The image deliberately does NOT contain the dataset. Volve is ~416 MB and
# non-commercial licensed; it is mounted at run time, never baked in and never
# redistributed. See README "Getting the data".

FROM python:3.12-slim-bookworm AS base

# libgomp1 is required by XGBoost and LightGBM-style wheels; curl is used by
# the container healthcheck below.
RUN apt-get update \
    && apt-get install --no-install-recommends -y \
        libgomp1 \
        curl \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    KERAS_BACKEND=torch \
    STREAMLIT_SERVER_PORT=8502 \
    STREAMLIT_SERVER_HEADLESS=true \
    STREAMLIT_BROWSER_GATHER_USAGE_STATS=false

WORKDIR /app

# Dependencies first, so a source edit does not invalidate the wheel layer.
COPY requirements.txt ./
RUN pip install --requirement requirements.txt

COPY src/ ./src/
COPY app/ ./app/
COPY config.toml pyproject.toml ./

# data/ and models/ are mounted, not copied. An empty data/ still has to exist
# because config.toml resolves paths against the repo root.
RUN mkdir -p data/raw data/interim data/processed models

# Run as an unprivileged user; the mounted data is read-only anyway.
RUN useradd --create-home --uid 10001 volve \
    && chown -R volve:volve /app
USER volve

EXPOSE 8502

HEALTHCHECK --interval=30s --timeout=5s --start-period=90s --retries=3 \
    CMD curl --fail --silent http://localhost:8502/_stcore/health || exit 1

CMD ["streamlit", "run", "app/main.py", \
     "--server.port=8502", \
     "--server.address=0.0.0.0", \
     "--server.headless=true", \
     "--browser.gatherUsageStats=false"]

# TACTICA.SIM S.r.l. — Production-Ready FastAPI Quantitative Inference Microservice
FROM python:3.12-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    TACTICA_PORT=8000

WORKDIR /app

# Install runtime dependencies first for optimal layer caching
COPY requirements.txt .
RUN pip install --upgrade pip && pip install -r requirements.txt

# Copy engines, Clean-Room datasets, calibrated JSON artifacts, and API server
COPY tactica_bayes_dc_engine.py tactica_xt_engine.py api_server.py ./
COPY europe_big5_cleanroom_2023_2026.csv serie_a_cleanroom_2023_2026.csv ./
COPY calibrated_europe_params.json calibrated_serie_a_params.json xt_markov_grid.json ./

# Run as non-root user for container security hygiene
RUN useradd --create-home --shell /usr/sbin/nologin tactica && \
    chown -R tactica:tactica /app
USER tactica

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=5s --start-period=15s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)" || exit 1

CMD ["uvicorn", "api_server:app", "--host", "0.0.0.0", "--port", "8000"]

# =========================================================
# GEOREASON PRODUCTION DOCKER IMAGE
# =========================================================

FROM python:3.12-slim-bookworm

# ---------------------------------------------------------
# PYTHON AND RUNTIME CONFIGURATION
# ---------------------------------------------------------

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    FLASK_DEBUG=false \
    HOST=0.0.0.0 \
    PORT=10000 \
    MPLBACKEND=Agg \
    OMP_NUM_THREADS=1 \
    OPENBLAS_NUM_THREADS=1 \
    MKL_NUM_THREADS=1 \
    NUMEXPR_NUM_THREADS=1

# ---------------------------------------------------------
# APPLICATION DIRECTORY
# ---------------------------------------------------------

WORKDIR /app

# ---------------------------------------------------------
# SYSTEM DEPENDENCIES
# ---------------------------------------------------------

RUN apt-get update && \
    apt-get install -y --no-install-recommends \
        libgomp1 \
        libglib2.0-0 \
        fonts-dejavu-core \
        ca-certificates && \
    rm -rf /var/lib/apt/lists/*

# ---------------------------------------------------------
# PYTHON DEPENDENCIES
# ---------------------------------------------------------

COPY requirements-production.txt .

RUN python -m pip install --upgrade pip && \
    python -m pip install -r requirements-production.txt && \
    python -m pip check

# ---------------------------------------------------------
# APPLICATION FILES
# ---------------------------------------------------------

COPY app.py .
COPY config.py .
COPY gunicorn.conf.py .

COPY core/ ./core/
COPY services/ ./services/
COPY routes/ ./routes/
COPY utils/ ./utils/
COPY templates/ ./templates/
COPY static/ ./static/
COPY models/model_config.json ./models/
COPY models/random_forest.joblib ./models/

# ---------------------------------------------------------
# CREATE NON-ROOT APPLICATION USER
# ---------------------------------------------------------

RUN useradd --create-home --uid 10001 georeason && \
    mkdir -p /app/uploads \
             /app/outputs \
             /app/data/raw \
             /app/data/processed \
             /app/data/samples && \
    chown -R georeason:georeason \
        /app/uploads \
        /app/outputs \
        /app/data

USER georeason

# ---------------------------------------------------------
# APPLICATION PORT
# ---------------------------------------------------------

EXPOSE 10000

# ---------------------------------------------------------
# CONTAINER HEALTH CHECK
# ---------------------------------------------------------

HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD python -c "import os, urllib.request, json; data=json.load(urllib.request.urlopen('http://127.0.0.1:' + os.getenv('PORT', '10000') + '/health', timeout=5)); assert data.get('status') == 'healthy'"

# ---------------------------------------------------------
# START PRODUCTION SERVER
# ---------------------------------------------------------

CMD ["gunicorn", "--config", "gunicorn.conf.py", "app:app"]
